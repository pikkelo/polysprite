/* ==== STEP-MODEL: the 3D screen's step cards from the app's step model (GET /api/lite/pipeline) ====
   The steps, their order and which methods they offer come from the app layer, where core, areas and
   plugins declare them. The core cards keep their own HTML and formatted status lines (pipeline_ui.js); this
   puts every card in the model's order, numbers them, and makes a card for a step an area or plugin
   declared: the same frame, number, status line and main button as the others. A step with more than
   one method gets a method choice under its status line. */

const psPipe = {
  model: null, // the last GET /pipeline answer (for uiState.kind), or null
  timer: null,
  inflight: false,
  again: false,
  origOrder: null, // the card ids as written in index.html
  orderSig: "",
  manifest: null, // GET /ui/manifest: action routes and titles
};

function psSidebar3d() {
  return document.querySelector("#panel-3d > .sidebar");
}

function psPipelineRefreshSoon(ms = 60) {
  clearTimeout(psPipe.timer);
  psPipe.timer = setTimeout(psPipelineRefresh, ms);
}

async function psPipelineRefresh() {
  if (psPipe.inflight) {
    psPipe.again = true;
    return psPipe.inflight;
  }
  // Snapshot application can await this promise. Requests arriving during a refresh join it,
  // and its final pass reads the latest outfit and source choices before resolving.
  const pending = (async () => {
    do {
      psPipe.again = false;
      try {
        const choices = { mesh_source: $("mesh-source").value, paint_source: paintSourceChoice };
        const [model, methods] = await Promise.all([
          ps.call("character.editor_pipeline", choices), ps.steps.methods().catch(() => ({})),
        ]);
        if (psPipe.again) continue;
        const registered = methods.steps || [];
        const steps = model.steps.map(step => ({ ...registered.find(row => row.id === step.id), ...step }));
        psPipe.model = { ...model, steps };
      } catch (_) {
        // the model stays as it was; the next change asks again
      }
      psPipelineApply();
      if (typeof renderOutfitSelectors === "function") renderOutfitSelectors();
      if (typeof syncPipelineState === "function") syncPipelineState();
      if (typeof liveSyncEmit === "function") liveSyncEmit("pipeline", psPipe.model);
    } while (psPipe.again);
  })();
  psPipe.inflight = pending;
  try {
    await pending;
  } finally {
    psPipe.inflight = false;
  }
}

// The model's steps for the kind of project on screen (null: no model, keep index.html's cards).
function psPipelineSteps() {
  const m = psPipe.model;
  if (!m || !Array.isArray(m.steps) || (m.kind || "character") !== (uiState.kind || "character")) return null;
  if (m.context?.variant !== (uiState.activeOutfit || "default")) return null;
  return m.steps;
}

function psPipelineStep(id) {
  return (psPipelineSteps() || []).find((s) => s.id === id) || null;
}

function psStepVerb(s) {
  const asked = extensionStepButtons.get(s.id)?.label;
  if (asked) return asked;
  const a = s.main_action && psPipe.manifest && psPipe.manifest.actions ? psPipe.manifest.actions[s.main_action] : null;
  const title = (a && a.title) || "";
  const w = title.split(/\s+/)[0] || s.main_action?.split(".").at(-1)?.split("_")[0] || "Run";
  return w.charAt(0).toUpperCase() + w.slice(1);
}

function psCardShownForKind(card) {
  if (!card || card.hidden) return false;
  const prop = uiState.kind === "prop";
  return !(prop ? card.classList.contains("char-only") : card.classList.contains("prop-only"));
}

// A card for a step that has none in index.html.
function psMakeStepCard(s) {
  const card = document.createElement("section");
  card.className = "stage-card";
  card.id = `card-step-${s.id}`;
  card.dataset.step = s.id;
  card.dataset.declared = s.owner || "";
  const head = document.createElement("div");
  head.className = "stage-head";
  const h = document.createElement("h2");
  h.className = "stage-title";
  const num = document.createElement("span");
  num.className = "step-num";
  h.append(num, document.createTextNode(` ${s.card}`));
  const btn = document.createElement("button");
  btn.type = "button";
  btn.id = `btn-step-${s.id}`;
  btn.className = "stage-action";
  btn.dataset.lockBusy = "";
  btn.textContent = psStepVerb(s);
  btn.onclick = () => psRunStep(s.id);
  head.append(h, btn);
  const status = document.createElement("div");
  status.id = `step-status-${s.id}`;
  status.className = "step-status";
  status.setAttribute("aria-live", "polite");
  const body = document.createElement("div");
  body.className = "ps-step-body";
  card.append(head, status, body);
  if (uiState.busy) btn.disabled = true;
  if (typeof bindCollapsibleStageCard === "function") bindCollapsibleStageCard(head);
  return card;
}

function psPipelineApply() {
  const bar = psSidebar3d();
  if (!bar) return;
  const cards = () => Array.from(bar.querySelectorAll(":scope > .stage-card"));
  if (!psPipe.origOrder) psPipe.origOrder = cards().map((c) => c.id);
  const steps = psPipelineSteps();
  const declared = Array.from(bar.querySelectorAll(":scope > .stage-card[data-declared]"));
  if (!steps) {
    declared.forEach((c) => (c.hidden = true));
    psNumberCards();
    return;
  }
  const inModel = new Set(steps.map((s) => s.id));
  // cards for steps declared outside index.html
  for (const s of steps) {
    let card = $(`card-step-${s.id}`);
    if (!card) {
      card = psMakeStepCard(s);
      bar.appendChild(card);
      STEP_MAIN_BUTTON[s.id] = `btn-step-${s.id}`;
    }
    if (card.dataset.declared !== undefined) {
      card.hidden = false;
      card.querySelector(".stage-title").lastChild.textContent = ` ${s.card}`;
      const b = $(`btn-step-${s.id}`);
      if (b) b.textContent = psStepVerb(s);
    }
  }
  declared.forEach((c) => {
    if (!inModel.has(c.dataset.step)) c.hidden = true; // a step for the other kind of project
  });
  // the order: the model's, with index.html's other cards (Parts & Motion) after the card they followed
  const byStep = (id) => $(`card-step-${id}`);
  const modelCards = steps.map((s) => byStep(s.id)).filter(Boolean);
  const modelIds = new Set(modelCards.map((c) => c.id));
  const anchorOf = {};
  psPipe.origOrder.forEach((id, i) => {
    if (modelIds.has(id)) return;
    let j = i - 1;
    while (j >= 0 && !modelIds.has(psPipe.origOrder[j])) j--;
    anchorOf[id] = j >= 0 ? psPipe.origOrder[j] : "";
  });
  const order = [];
  const pushLoose = (anchor) =>
    psPipe.origOrder.filter((id) => anchorOf[id] === anchor).forEach((id) => $(id) && order.push($(id)));
  pushLoose("");
  modelCards.forEach((c) => {
    order.push(c);
    pushLoose(c.id);
  });
  cards().forEach((c) => !order.includes(c) && order.push(c)); // hidden declared cards last
  const sig = order.map((c) => c.id).join(",");
  if (sig !== cards().map((c) => c.id).join(",")) psReorderCards(bar, cards(), order);
  psPipe.orderSig = sig;
  mountExtensionStepBodies();
  steps.forEach(psSyncMethodChoice);
  psNumberCards();
}

// Put the cards in `order`, moving as few as possible. Moving an element that holds an iframe reloads the
// frame (a plugin page in a card would start over), so the cards that stay are the longest run already in
// order, cards holding a frame counting most; moveBefore (Chromium 133+) moves the rest without reloading.
function psReorderCards(bar, current, order) {
  const pos = new Map(current.map((c, i) => [c, i]));
  const weight = (c) => 1 + (c.querySelector("iframe") ? 1000 : 0);
  // the heaviest chain of cards whose current positions already rise along `order`
  const best = order.map(() => 0);
  const prev = order.map(() => -1);
  order.forEach((c, i) => {
    best[i] = pos.has(c) ? weight(c) : 0;
    if (!pos.has(c)) return;
    for (let j = 0; j < i; j++) {
      if (pos.has(order[j]) && pos.get(order[j]) < pos.get(c) && best[j] + weight(c) > best[i]) {
        best[i] = best[j] + weight(c);
        prev[i] = j;
      }
    }
  });
  const keep = new Set();
  let i = best.indexOf(Math.max(0, ...best));
  while (i >= 0 && best[i] > 0) {
    keep.add(order[i]);
    i = prev[i];
  }
  const move = (c, before) => {
    if (typeof bar.moveBefore === "function") {
      try {
        bar.moveBefore(c, before);
        return;
      } catch (_) {}
    }
    bar.insertBefore(c, before);
  };
  // from the end: each card that moves goes just before the one that follows it
  let next = current.length ? current[current.length - 1].nextSibling : null;
  for (let k = order.length - 1; k >= 0; k--) {
    const c = order[k];
    if (!keep.has(c) && c.nextSibling !== next) move(c, next);
    next = c;
  }
}

// Number the cards on screen 1, 2, 3 … in their order.
function psNumberCards() {
  const bar = psSidebar3d();
  if (!bar) return;
  let n = 0;
  bar.querySelectorAll(":scope > .stage-card").forEach((c) => {
    const num = c.querySelector(".stage-head .step-num");
    if (!num) return;
    if (psCardShownForKind(c)) num.textContent = String(++n);
  });
}

// A step's card number as shown ("2"), for status lines that point at another step.
function stepNo(key, dflt = "") {
  const id = key === "parts" ? "card-parts" : `card-step-${key}`;
  const t = $(id)?.querySelector(".stage-head .step-num")?.textContent || "";
  return t.trim() || (dflt !== "" && dflt !== null && dflt !== undefined ? String(dflt) : "");
}

// ---- methods: another way to do a step

function psSyncMethodChoice(s) {
  const card = $(`card-step-${s.id}`);
  if (!card) return;
  let field = card.querySelector(":scope > .ps-method-field");
  const methods = Array.isArray(s.methods) ? s.methods : [];
  if (methods.length < 2) {
    if (field) field.hidden = true;
    return;
  }
  if (!field) {
    field = document.createElement("label");
    field.className = "field ps-method-field";
    field.append(document.createTextNode("Method"));
    const sel = document.createElement("select");
    sel.dataset.lockBusy = "";
    sel.onchange = () => psChooseMethod(s.id, sel.value);
    field.appendChild(sel);
    const status = $(`step-status-${s.id}`);
    if (status) status.after(field);
    else card.querySelector(".stage-head").after(field);
  }
  field.hidden = false;
  const sel = field.querySelector("select");
  const sig = methods.map((m) => `${m.id}:${m.label}`).join("|");
  if (sel.dataset.sig !== sig) {
    sel.innerHTML = "";
    methods.forEach((m) => {
      const o = document.createElement("option");
      o.value = m.id;
      o.textContent = m.label;
      sel.appendChild(o);
    });
    sel.dataset.sig = sig;
  }
  if (document.activeElement !== sel) sel.value = s.method || (methods.find((m) => m.default) || methods[0]).id;
}

async function psChooseMethod(stepId, methodId) {
  try {
    await ps.steps.choose(stepId, methodId);
    await psPipelineRefresh();
  } catch (err) {
    toast(err.message, true);
  }
  psPipelineApply();
  syncPipelineState();
  psPipelineRefreshSoon(0);
}

// The core cards' main buttons run the app's own code for the built-in method; any other method
// (and every step declared outside index.html) runs through the step model.
function psStepRunsThroughModel(id) {
  const s = psPipelineStep(id);
  if (!s) return false;
  const card = $(`card-step-${id}`);
  if (card && card.dataset.declared !== undefined) return true;
  return !!s.method && s.method !== "builtin";
}

function psBindCoreMainButtons() {
  Object.entries(STEP_MAIN_BUTTON).forEach(([id, btnId]) => {
    const card = $(`card-step-${id}`);
    if (!card || card.dataset.declared !== undefined || card.dataset.psRunBound) return;
    card.dataset.psRunBound = "1";
    card.addEventListener(
      "click",
      (e) => {
        const btn = $(btnId);
        if (!btn || !(e.target === btn || btn.contains(e.target)) || !psStepRunsThroughModel(id)) return;
        e.preventDefault();
        e.stopPropagation();
        psRunStep(id);
      },
      true,
    );
  });
}

// The run's arguments come from the card's page script (ps.mount("step.card", el, { step, args, job })):
// args() null / false = not now (the script says why). With `job` the run is a background job the
// header's Stop cancels, instead of one request that holds until the step ends.
async function psRunStep(id) {
  const s = psPipelineStep(id);
  if (!s || uiState.busy) return;
  const card = $(`card-step-${id}`);
  if (card && card.classList.contains("is-collapsed") && typeof setStageCardCollapsed === "function") {
    setStageCardCollapsed(card, false);
  }
  const direct = typeof getDirectStepRunner === "function" ? getDirectStepRunner(id) : null;
  let page;
  if (direct) {
    const rawArgs = direct.args ? await direct.args() : {};
    page = { page: true, job: !!direct.job, plugin: direct.plugin, args: rawArgs === false ? null : rawArgs };
  } else {
    page = await ps.steps.pageArgs(id).catch(() => ({ page: false }));
  }
  let args = {};
  if (page.page) {
    args = page.args; // null: the page says not now (it tells why)
    if (args === null) return;
    if (typeof args !== "object" || Array.isArray(args)) args = {};
  }
  const a = s.main_action && psPipe.manifest ? (psPipe.manifest.actions || {})[s.main_action] : null;
  const label = (a && a.title) || s.card;
  setBusy(true, label.endsWith("…") ? label : `${label}…`);
  try {
    await withSuppressedStateSnapshot(async () => {
      if (page.page && page.job) {
        if (!(await ps.steps.pageJob(id, args, uiState.busyLabel, page.plugin || null))) notifyStopped();
      } else {
        await ps.steps.run(id, args, uiState.busyLabel);
      }
      const st = await editorState();
      await applySessionSnapshot(st, true);
    });
  } catch (err) {
    if (isAbortError(err)) notifyStopped();
    else toast(err.message, true);
  } finally {
    setBusy(false);
    psPipelineRefreshSoon(0);
  }
}

window.addEventListener("DOMContentLoaded", () => {
  psBindCoreMainButtons();
  for (const id of ["mesh-source", "paint-source", "paint-backend"]) {
    $(id)?.addEventListener("change", () => psPipelineRefreshSoon(0));
  }
});
/* ==== /STEP-MODEL ==== */
