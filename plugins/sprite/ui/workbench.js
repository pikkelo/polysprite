/* 2D Sprites Workbench (`plugins/sprite/ui/workbench.js`, kit = "core", page API 1.0).
   Groups (Sprites, Portraits, Outfits / Layers, Scenes) around one picked result. The edit bar, tool
   rail, options row, results strip, keys, zoom, tools and Compare are shared-2d's; this page says what each picture is
   made of, how it is saved and what Undo takes. */

// What the shared 2D tools read from the page that loads them.
const $ = (id) => document.getElementById(id);
const toast = (message, isError) => ps.toast(message, isError);
const isAbortError = (err) => err?.code === "cancelled";
const notifyStopped = () => toast("Stopped.");
const uiState = { activeMode: "sprites", busy: false, project: null };
const PALETTE_ACTIONS = { choices: "sprite.palette_choices", resolve: "sprite.palette_resolve", mine: "sprite.palette_mine_" };
const STYLE_SLIDERS_ACTION = "sprite.style_sliders";
const paletteHost = () => document.querySelector(".xs-view");

(function () {
  "use strict";
  if (window.ps?.version?.split(".")[0] !== "1") return;

  const ui = ps.ui;
  const MODE_LABELS = {
    sprites: "Sprites",
    portraits: "Portraits",
    layers: "Outfits",
    scenes: "Scenes",
  };
  // What a group makes, and what it holds.
  const KIND_NAMES = {
    sprites: "Sprite",
    portraits: "Portraits",
    layers: "Piece",
    scenes: "Scene",
  };
  const RESULT_NAMES = { ...MODE_LABELS, layers: "Pieces" };
  const GROUP_NAMES = { ...MODE_LABELS, layers: "Outfit" };
  const TOOLS = [PAINT_TOOL, CUT_TOOL, INPAINT_TOOL, STYLE_TOOL, PALETTE_TOOL, OUTLINE_TOOL];
  const DRAW_TOOLS = ["paint", "cut"]; // the ones that draw on the picture itself
  const LOOK_TOOLS = ["style", "palette", "outline"];
  const SOURCE_NAMES = { concept: "Concepts", layers: MODE_LABELS.layers, sprites: MODE_LABELS.sprites, portraits: MODE_LABELS.portraits, scenes: MODE_LABELS.scenes, upload: "Uploads" };

  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  }

  function sizeFromAspectMp(aspect, mp) {
    const [rw, rh] = aspect.split(":").map(Number);
    const align = rw === rh ? 64 : 32;
    const area = Math.max(0.25, Math.min(2.0, Number(mp) || 0.5)) * 1000000;
    const w0 = Math.sqrt(area * (rw / rh));
    const h0 = w0 / (rw / rh);
    return {
      width: Math.max(64, Math.min(2048, Math.round(w0 / align) * align)),
      height: Math.max(64, Math.min(2048, Math.round(h0 / align) * align)),
    };
  }

  function fileToBase64(file) {
    return new Promise((resolve, reject) => {
      const fr = new FileReader();
      fr.onload = () => {
        const s = String(fr.result || "");
        resolve(s.includes(",") ? s.split(",")[1] : s);
      };
      fr.onerror = () => reject(fr.error || new Error("Could not read file."));
      fr.readAsDataURL(file);
    });
  }

  // ---- Application State ----
  let data = null;
  let kind = "sprites"; // the open tab of the Groups card, one of MODE_LABELS
  let openGroups = {}; // kind -> the id of the group that is open there
  let activeGroupId = null; // the group on the screen
  let selectedItemId = null;
  let checkerOn = true;
  let paletteBtn = null;
  let paletteFitRow = null;
  let paletteFitSeg = null;
  // The id of the one of TOOLS that is on. Inpaint is none: the left card's brush is in hand while no other tool is on.
  let activeTool = null;
  let namingGroup = null; // the id of the group whose name is being typed
  let moreOpen = false; // the generating card's More
  let addedTags = {}; // the tags the settings add, as last read
  let sourcePanel = null; // the open panel of what a group can be made from

  // ---- DOM / Component Handles ----
  let zoomMode = "fit"; // the view button that made the zoom, null once the wheel moved it
  let zoom = { scale: 1 }; // the frame's own
  let zoomScale = 1; // what the view button left it at
  let editBar = null;
  let btnSaveCopy = null;
  let btnUpload = null;
  let btnDownloadAll = null;
  let sidebarEl = null;
  let makeCard = null; // the card that generates
  let basePromptBox = null; // and its Base prompt, while it has one
  let stageHostEl = null;
  let frameEl = null;
  let imgEl = null; // the picked result, an outfit as it is worn
  let paintHostEl = null;
  let cutHostEl = null;
  let inpaintHostEl = null;
  let styleHostEl = null;
  let paletteHostEl = null;
  let outlineHostEl = null;
  let emptyStageEl = null;
  let toolRail = null;
  let optionsRow = null;
  let strip = null;
  let results = { name: "Sprites", items: [] }; // what the strip shows
  let fileSourceInp = null;
  let fileExtraRefInp = null;
  let fileAddResultInp = null;
  const forms = new Map(); // group id -> what its card holds

  const groupsOf = (mode) => (data?.groups || []).filter((g) => g.mode === mode);

  function activeGroup() {
    const groups = groupsOf(kind);
    return groups.find((g) => g.id === openGroups[kind]) || groups[0] || null;
  }

  function selectedItem() {
    const g = activeGroup();
    if (!g || !selectedItemId) return null;
    return g.items.find((it) => it.id === selectedItemId) || null;
  }

  const formOf = (s) => ({
    prompt: s.prompt || "", negative: s.negative,
    megapixels: s.megapixels, aspect: s.aspect, framing: s.framing,
    transparentMode: s.transparent_mode, removeBg: s.remove_bg,
    denoise: s.denoise, steps: s.steps,
    loraName: s.lora_name, loraStrength: s.lora_strength, usePixelLora: s.use_pixel_lora,
    autoTags: s.auto_tags ?? null, autoAvoid: s.auto_negative ?? null, // null: the ones the settings add
  });

  // What the open group's card holds: its settings, and the words typed since.
  function form() {
    const { id, mode, settings, use_pixel_lora } = activeGroup();
    if (!forms.has(id)) {
      forms.set(id, {
        ...formOf(settings),
        redraw: mode === "layers" ? "area" : "whole",
        seed: Number.isInteger(settings.seed) && settings.seed >= 0 ? settings.seed : xsRandomSeed(),
        expressions: new Set(["neutral", "happy", "angry", "sad"]),
        sceneRef: null, // { b64, name }
      });
    }
    const f = forms.get(id);
    if (!f.pixelChosen) f.usePixelLora = use_pixel_lora;
    return f;
  }

  const pictureKey = (itemId) => `sprite:${itemId}`;

  // The picture the painted area is on: the picked result, or in an outfit with none picked, a piece it adds.
  function inpaintKey() {
    const g = activeGroup();
    if (selectedItem()) return pictureKey(selectedItemId);
    return g?.mode === "layers" ? pictureKey(`new.${g.id}`) : null;
  }

  // Generate redraws the painted area, else it makes a new picture.
  const painting = () => !!inpaintKey() && form().redraw === "area";

  // What a group is made from, one of data.made_from.
  const sourceOf = (g) => data.made_from.find((s) => s.id === g.source_id) || null;

  // An outfit needs the picture it is drawn on.
  const hasPicture = (g) => g.mode !== "layers" || !!sourceOf(g);

  const outfitKey = (g) => `outfit:${g.id}`;

  const steps = xsSteps(moveProject); // this screen's changes since the last Apply

  const redrawPictures = () => {
    spriteStyle.sync();
    if (looks.paletteTool.active()) looks.paletteTool.render();
    syncEditBar();
    renderStage();
    renderStrip();
  };

  // What Inpaint and Style share: the shown picture, the job that draws it again and what a try keeps of it.
  const pictureTool = {
    frame: () => frameEl,
    picture: () => imgEl,
    view: () => stageHostEl,
    redraw: redrawPictures,
    addStep: (key, what, go) => {
      lastRun.delete(form());
      syncMake();
      steps.push({ what, keys: [`inpaint:${key}`], undo: () => go(-1), redo: () => go(1) });
      syncEditBar();
    },
    entry: ({ group_id, item_id, draft_id, from_seed, negative, cutout_b64, layer_b64, erase_b64 }) => ({
      group_id, item_id, draft_id, from_seed, negative, cutout_b64, layer_b64, erase_b64,
      ...(layer_b64 ? { url: inpaintPng(layer_b64), eraseUrl: inpaintPng(erase_b64) } : {}),
    }),
  };

  function redrawPicture(label, action, args, { drawn, kept }) {
    const g = activeGroup();
    const b64 = (url) => url.split(",")[1];
    const from = drawn || kept?.url;
    const layers = () => {
      const mask = pictureMaskB64(inpaintKey());
      return { base_layer_b64: b64(from), base_erase_b64: mask === undefined ? kept?.erase_b64 : mask };
    };
    const picture = () => ({ base_image_b64: b64(from) });
    return ps.runJob(label, action, {
      group_id: g.id, item_id: selectedItemId, palette: kept?.palette, ...args, ...(args.use_img2img !== false && from && (g.mode === "layers" ? layers() : picture())),
    }, { toast: false, rethrow: true, syncState: false });
  }

  // What is said about the character or prop: the group's own words, else its source's. A picture that is painted on has
  // words of its own; an outfit's pieces are all drawn on the group's.
  const groupWords = () => form().basePrompt ?? activeGroup().settings.base_prompt ?? sourceOf(activeGroup())?.base_prompt ?? "";
  const paintsOwnWords = () => painting() && activeGroup().mode !== "layers";
  const basePromptOf = () => (paintsOwnWords() && String(selectedItem().prompt || "").trim()) || groupWords();

  // The automatic tags that were typed over.
  const ownAutoTags = () => ({
    ...(form().autoTags != null && { auto_tags: form().autoTags }),
    ...(form().autoAvoid != null && { auto_negative: form().autoAvoid }),
  });

  // null: the source's words again. They stay in the form until they are saved: a refresh that started before has the
  // saved ones.
  async function saveGroupWords(words) {
    const g = activeGroup();
    const f = form();
    const own = sourceOf(g)?.base_prompt;
    const base_prompt = words === own ? null : words;
    const shown = words ?? own;
    f.basePrompt = shown;
    syncMake();
    if (base_prompt !== g.settings.base_prompt) {
      try {
        await ps.call("sprite.group_settings", { group_id: g.id, settings: { base_prompt } });
        await refreshState(true);
      } catch (err) {
        toast(err.message, true);
      }
    }
    if (f.basePrompt === shown) delete f.basePrompt;
    syncMake();
  }

  const spriteInpaint = pictureInpaint({
    ...pictureTool,
    screen: "sprites",
    save: () => ({
      action: "sprite.inpaint_apply",
      args: (_target, id, { group_id, item_id, draft_id, from_seed, prompt, label, negative, seed, pixel_lora_file, palette, imageB64, cutout_b64, layer_b64, erase_b64 }, pendingKey) => {
        // Save as Copy runs alone, without the stroke actions that follow Apply.
        if (layer_b64 && !pendingKey) {
          layer_b64 = pictureEditUrl("sprite", id)?.split(",")[1] || layer_b64;
          const mask = pictureMaskB64(pictureKey(id));
          if (mask !== undefined) erase_b64 = mask;
        }
        return {
          group_id, item_id, from_seed, prompt, negative, seed, pixel_lora_file, palette,
          ...(layer_b64 ? { layer_b64, erase_b64, label, draft_id } : { image_b64: imageB64, cutout_b64 }),
        };
      },
    }),
    host: () => inpaintHostEl,
    words: form,
    key: () => (painting() && hasPicture(activeGroup()) ? inpaintKey() : null),
    changed: () => syncMake(),
    basePrompt: basePromptOf,
    run: (_key, args, base) => redrawPicture("Inpainting picture…", "sprite.inpaint_preview", {
      steps: form().steps,
      seed: form().seed,
      use_pixel_lora: form().usePixelLora,
      lora_name: form().loraName,
      lora_strength: form().loraStrength,
      ...ownAutoTags(),
      ...args,
      ...(activeGroup().mode !== "layers" && (base.drawn || base.kept) && { base_cutout_b64: base.drawn ? base.drawn.split(",")[1] : base.kept.cutout_b64 }),
    }, base),
    copied: async (out, keys) => {
      const draft = `new.${out.group_id}`;
      if (keys.includes(`inpaint:${pictureKey(draft)}`)) {
        const strokes = ps.pending.keys("sprites", draft);
        await ps.pending.drop(strokes);
        pictureDocs.delete(pictureKey(draft));
        keys.push(...strokes);
      }
      steps.project(keys);
      selectedItemId = out.item.id;
      await refreshState(true);
    },
  });
  const spriteTries = spriteInpaint.tries;

  // Each edit of a picture saves it with all of them, so whichever is saved last, none is lost. An outfit's outline is a
  // setting of it: its pieces stay clean.
  const savePicture = (of) => (of === "outfit" ? {
    action: "sprite.group_update",
    args: (_target, id, cfg) => ({ group_id: id, outline: cfg?.outline === "none" ? null : cfg }),
  } : {
    action: "sprite.apply_edits",
    args: async (target, id) => {
      const key = `${target}:${id}`;
      const erase_b64 = pictureMaskB64(key);
      const paint = !erase_b64 || pictureStrokes(pictureDocs.get(key)).some((stroke) => !stroke.underneath);
      return {
        item_id: spriteTries.entry(key)?.draft_id || id,
        paint_b64: paint ? await pictureB64(looks.strokesUrl(key)) : null,
        erase_b64,
        outline: looks.outline.cfg(key),
      };
    },
  });

  const savedUrls = new Map(); // picture -> its saved picture, as last shown

  const looks = pictureLooks({
    screen: "sprites",
    save: savePicture,
    savedOutline: (target, id) => (target === "outfit" && data.groups.find((g) => g.id === id)?.settings.outline) || null,
    redraw: redrawPictures,
    outlineHost: () => outlineHostEl,
    paletteHost: () => paletteHostEl,
    item: () => selectedItem() && {
      target: "sprite", id: selectedItemId, key: pictureKey(selectedItemId),
      palette: selectedItem().palette, made_with: selectedItem().made_with,
    },
    savedUrl: (key) => savedUrls.get(key),
    tries: () => spriteTries,
    style: () => spriteStyle,
    title: () => `Palette · ${selectedItem().label}`,
    toolOff: () => {
      if (activeTool === "palette") setTool("palette");
    },
  });

  // The concept the picked picture is restyled like.
  function pictureConcept() {
    const g = activeGroup();
    const from = (g.mode !== "layers" && selectedItem()?.source_concept_id) || g.source_id;
    return sourceConcept(from) || data.concepts.items.find((c) => c.id === data.concepts.main_id);
  }

  function sourceConcept(from) {
    const id = data.groups.find((x) => outfitKey(x) === from)?.source_id || from;
    return data.concepts.items.find((c) => c.id === id);
  }

  const spriteStyle = pictureRestyle({
    ...pictureTool,
    tries: spriteTries,
    host: () => styleHostEl,
    item: selectedItem,
    paletteActive: () => looks.paletteTool.active(),
    paletteChanged: () => looks.paletteChanged(),
    pixel: () => selectedItem()?.can_redraw ? selectedItem().post_cfg.enabled : styleIsPixel(pictureConcept()),
    key: () => pictureKey(selectedItemId),
    run: (_key, args, base) => redrawPicture("Updating style…", "sprite.restyle_preview", args, base),
    takeStep: (key, go, edits) => {
      const put = (side) => Promise.all(edits.map((e) => ps.pending.restore(e.key, e[side])));
      steps.push({
        what: "Style", keys: [`inpaint:${key}`, ...edits.map((e) => e.key)],
        undo: () => { go(-1); return put("before"); },
        redo: () => { go(1); return put("after"); },
      });
      syncEditBar();
      return put("after");
    },
  });

  function editablePicture() {
    const it = selectedItem();
    if (it) return it;
    const draft = spriteTries.entry(inpaintKey());
    return draft && { ...draft, id: `new.${draft.group_id}` };
  }

  const hasPendingForItem = (itemId) => ps.pending.keys("sprites", itemId).length > 0;

  // The edits that wait for Apply on what is shown: the picked picture's, and its outfit's.
  const changedKeys = () => [editablePicture(), activeGroup()?.mode === "layers" && activeGroup()].flatMap((x) => (x ? ps.pending.keys("sprites", x.id) : []));

  // The picture with what waits for Apply.
  async function shownUrl(it) {
    const key = pictureKey(it.id);
    savedUrls.set(key, await ps.assets.url(it.url).catch(() => ""));
    return looks.shownUrl(key);
  }

  // The palette of what a group is drawn from.
  function sourcePalette(g) {
    const own = sourceOf(g)?.palette;
    return ppalIsLimited(own) ? own : data?.palettes?.active?.palette || { source: "none" };
  }

  // What new pictures of a group are made in.
  const groupPalette = (g) => g?.settings?.palette || { ...(g && sourcePalette(g)), inherited: true };

  const paletteScope = (g) => ({
    id: `sprite-${g.id}`,
    title: `${KIND_NAMES[g.mode]} Palette`,
    inherited: () => sourcePalette(activeGroup()),
    get: () => groupPalette(activeGroup()),
    onPick: (pal) => {
      const palette = pal.inherited ? null : pal;
      activeGroup().settings = { ...activeGroup().settings, palette }; // the next edit starts from it
      updateGroup({ settings: { palette } }, "Could not change the palette.");
    },
  });

  // What a group opens on: its last result. An outfit opens on a new piece.
  const firstPick = (g) => (g && g.mode !== "layers" && g.items.at(-1)?.id) || null;

  // ---- Backend Sync ----

  async function refreshState(keepSelection = true) {
    try {
      data = await ps.call("sprite.state");
      if (uiState.project?.path !== data?.project?.path) {
        // another project's pictures can have the same ids
        spriteInpaint.clear();
        spriteStyle.forget([...savedUrls.keys()]);
        looks.clear();
        savedUrls.clear();
        pictureDocs.clear();
        forms.clear();
        steps.clear();
        openGroups = {};
        keepSelection = false;
      }
      uiState.project = data?.project;
      uiState.styleSliders = data?.style_sliders;
      const g = activeGroup();
      if ((g ? g.id : null) !== activeGroupId) {
        activeGroupId = g ? g.id : null;
        keepSelection = false;
      }
      // Nothing picked takes the group's last result, also when the tab changed while the answer was on its way.
      if (!keepSelection || !selectedItemId || !selectedItem()) selectedItemId = firstPick(g);
      renderAll();
      spriteStyle.sync();
      ppalNoteSnapshot();
    } catch (err) {
      ps.toast((err && err.message) || "Could not load Sprites.", true);
    }
  }

  // ---- Top Edit Bar ----

  function applyZoom(mode) {
    zoomMode = mode;
    delete frameEl.dataset.xsZoom;
    xsSizeImg(frameEl, imgEl, mode);
    zoomScale = zoom.scale;
    syncEditBar();
  }

  function onZoom(st) {
    zoom = st;
    if (st.scale !== zoomScale) {
      zoomMode = st.scale === 1 ? "fit" : null;
      zoomScale = st.scale;
    }
    syncEditBar();
  }

  function setView(id, value) {
    if (id === "zoom") applyZoom(value);
    else {
      checkerOn = value;
      syncEditBar();
    }
  }

  async function moveProject(dir) {
    await ps.history[dir]();
    await refreshState(true);
  }

  function syncEditBar() {
    editBar.sync({
      busy: uiState.busy, view: { zoom: zoomMode, checker: checkerOn }, off: imgEl.hidden,
      undo: steps.next("undo"), redo: steps.next("redo"), count: ps.pending.keys("sprites").length,
    });
    frameEl.classList.toggle("checkerboard", checkerOn);
    btnSaveCopy.hidden = !spriteTries.entry(inpaintKey());
    btnSaveCopy.disabled = uiState.busy;
  }

  // ---- Left Sidebar ----

  async function changeGroup(action, args) {
    const result = await ps.call(action, args);
    // Group changes and pending strokes share the same Undo button.
    steps.project();
    return result;
  }

  async function updateGroup(patch, failText) {
    const g = activeGroup();
    if (!g) return;
    try {
      if (patch.settings) await ps.call("sprite.group_settings", { group_id: g.id, ...patch });
      else await changeGroup("sprite.group_update", { group_id: g.id, ...patch });
      await refreshState(true);
    } catch (err) {
      ps.toast(err.message || failText, true);
    }
  }

  // Another group, or another tab with the group that was open there.
  function openGroup(mode, id = openGroups[mode]) {
    kind = mode;
    openGroups[mode] = id;
    const next = activeGroup()?.id || null;
    if (next && next === activeGroupId) return;
    activeTool = null;
    ppalClose();
    closeSources();
    activeGroupId = next;
    selectedItemId = firstPick(activeGroup());
    renderAll();
  }

  function freeName(base, n) {
    while (data.groups.some((g) => g.name === `${base} ${n}`)) n += 1;
    return `${base} ${n}`;
  }

  // Makes a group of the open tab's kind, with its name ready to type.
  async function createGroup(name, from = {}) {
    try {
      const { group } = await changeGroup("sprite.group_create", { name, mode: kind, ...from });
      openGroups[kind] = namingGroup = group.id;
      await refreshState(false);
    } catch (err) {
      ps.toast(err.message || "Could not make the group.", true);
    }
  }

  // Undo brings a deleted group back, so deleting asks nothing.
  const deleteGroup = (g) => xsDeleteItem({
    screen: "sprites",
    items: groupsOf(g.mode).map(({ id, name }) => ({ id, label: name })),
    item: { id: g.id, label: g.name },
    remove: async () => {
      await changeGroup("sprite.group_delete", { group_id: g.id });
      const ids = [`new.${g.id}`, ...g.items.map((it) => it.id)];
      await ps.pending.drop([g.id, ...ids].flatMap((id) => ps.pending.keys("sprites", id)));
      forgetPictures([outfitKey(g), ...ids.map(pictureKey)]);
      forms.delete(g.id);
    },
    pick: (id) => {
      openGroups[g.mode] = id;
      return refreshState(true);
    },
  });

  const groupMenu = (g) => [
    { label: "Rename", run: () => { namingGroup = g.id; renderSidebar(); } },
    { label: "Duplicate", busy: true, run: () => createGroup(freeName(g.name.replace(/ \d+$/, ""), 2), { copy_from: g.id }) },
    {
      label: "Download", off: !g.items.length,
      run: () => ps.assets.download(`/api/plugins/sprite/export-zip?group_id=${encodeURIComponent(g.id)}`, `${g.name}.zip`).catch((e) => toast(e.message, true)),
    },
    { label: "Delete", busy: true, off: data.groups.length < 2, run: () => deleteGroup(g) },
  ];

  // A choice of a list, for the mouse and the keyboard.
  function asOption(row, name, on, onPick) {
    row.tabIndex = 0;
    row.title = name;
    row.setAttribute("role", "option");
    row.setAttribute("aria-selected", String(on));
    row.onclick = onPick;
    row.onkeydown = (e) => {
      if (e.target !== row || !["Enter", " "].includes(e.key)) return;
      e.preventDefault();
      onPick();
    };
  }

  function picture(url) {
    const box = el("span", "xs-pk-im");
    const img = box.appendChild(xsThumb());
    img.hidden = true;
    if (url) ps.assets.url(url).then((src) => Object.assign(img, { src, hidden: false })).catch(() => {});
    return box;
  }

  // A group's picture, as saved: an outfit as it is worn, else the one in use.
  const groupUrl = (g) => (g.mode === "layers" ? data.made_from.find((s) => s.id === outfitKey(g)) : g.items.find((it) => it.crowned) || g.items[0])?.url;

  function groupRow(g) {
    const on = g.id === activeGroupId;
    const row = el("div", `btn-like ppal-btn sp-group${on ? " sel active" : ""}`);
    row.dataset.group = g.id;
    const url = groupUrl(g);
    if (url) row.append(picture(url));
    if (namingGroup === g.id) {
      row.append(xsNameInput(g.name, (name) => {
        namingGroup = null;
        if (name) updateGroup({ name }, "Could not rename the group.");
        else renderSidebar();
      }));
      return row;
    }
    row.append(el("span", "ppal-nm", g.name), el("span", "sp-count ppal-n", String(g.items.length)));
    asOption(row, g.name, on, () => openGroup(g.mode, g.id));
    if (on) row.append(xsMenuButton({ id: g.id, label: g.name }, () => groupMenu(g)));
    return row;
  }

  function groupCard() {
    const g = activeGroup();
    const tabs = texSeg("Kind", Object.entries(MODE_LABELS), kind, (mode) => openGroup(mode));
    tabs.classList.add("sp-tabs");
    [...tabs.children].forEach((tab, i) => tab.append(el("span", "sp-count", String(groupsOf(Object.keys(MODE_LABELS)[i]).length))));
    const list = el("div", "sp-groups");
    list.setAttribute("role", "listbox");
    list.setAttribute("aria-label", "Groups");
    list.append(...groupsOf(kind).map(groupRow));
    const kids = [tabs, list];
    if (g) kids.push(sourceRow(g));
    return ui.card("Groups", {
      stepNum: 1,
      action: { label: "New", primary: !g, title: `Make a new group of ${MODE_LABELS[kind].toLowerCase()}`, onClick: () => createGroup(freeName(GROUP_NAMES[kind], 1)) },
    }, ...kids);
  }

  // ---- What a group is made from ----

  function sourceRow(g) {
    const from = sourceOf(g);
    const btn = el("button", `ppal-btn sp-from${sourcePanel ? " active" : ""}`);
    btn.type = "button";
    btn.setAttribute("aria-haspopup", "dialog");
    btn.append(picture(from?.url), el("span", "ppal-nm", from?.label || "None"), el("span", "ppal-v", "▸"));
    btn.onclick = () => (sourcePanel ? closeSources() : openSources());
    return texRow(g.mode === "layers" ? "Base" : "From", btn);
  }

  function openSources() {
    ppalClose();
    sourcePanel = el("div", "ppal");
    stageHostEl.append(sourcePanel);
    stageHostEl.classList.add("ppal-open");
    renderSources();
    renderSidebar();
  }

  function closeSources() {
    if (!sourcePanel) return false;
    sourcePanel.remove();
    sourcePanel = null;
    if (!ppalScopeId()) stageHostEl.classList.remove("ppal-open");
    renderSidebar();
    return true;
  }

  function renderSources() {
    const g = activeGroup();
    if (!g) return closeSources();
    const scrolled = sourcePanel.querySelector(".ppal-body")?.scrollTop;
    const head = el("div", "ppal-head");
    const title = el("div", "ppal-scope");
    const cur = el("div", "ppal-scope-cur");
    cur.append(el("span", "ppal-nm", sourceOf(g)?.label || "None"));
    title.append(el("span", "ppal-scope-kicker", g.mode === "layers" ? "Base" : "From"), cur);
    const close = xsHud("✕", closeSources);
    close.classList.add("ppal-ib");
    close.setAttribute("aria-label", "Close");
    head.append(title, close);
    const body = el("div", "ppal-body");
    Object.entries(SOURCE_NAMES).forEach(([of, name]) => {
      const rows = data.made_from.filter((s) => s.kind === of);
      if (!rows.length || (of === "layers" && g.mode === "layers")) return; // an outfit isn't drawn on another
      const grid = el("div", "sp-sources");
      grid.setAttribute("role", "listbox");
      grid.setAttribute("aria-label", name);
      rows.forEach((s) => {
        const on = s.id === g.source_id;
        const tile = el("div", `xs-pk${on ? " sel" : ""}`);
        tile.append(picture(s.url), el("span", "xs-pk-lb", s.label));
        asOption(tile, s.label, on, () => updateGroup({
          source_concept_id: s.id, ...(g.mode === "layers" && { base_source: { id: s.id } }),
        }, "Could not change the picture."));
        grid.append(tile);
      });
      body.append(el("div", "ppal-lg", name), grid);
    });
    const foot = el("div", "ppal-foot");
    foot.append(xsHud("Upload", () => fileSourceInp.click()));
    sourcePanel.replaceChildren(head, body, foot);
    body.scrollTop = scrolled || 0;
  }

  function texRow(label, control) {
    const row = el("div", "tex-row");
    row.append(el("span", "tex-row-label", label), control);
    return row;
  }

  // `off` are the choices that can't be picked now.
  function texSeg(label, options, value, onPick, off = []) {
    const seg = el("span", "tex-seg");
    seg.setAttribute("role", "group");
    seg.setAttribute("aria-label", label);
    options.forEach(([id, text]) => {
      const b = el("button", id === value ? "active" : "", text);
      b.type = "button";
      b.setAttribute("aria-pressed", String(id === value));
      b.disabled = off.includes(id);
      b.onclick = () => onPick(id);
      seg.appendChild(b);
    });
    return seg;
  }

  function textField(label, value, placeholder, rows, onInput) {
    const ta = ui.textarea({ rows, value, placeholder, onInput });
    ta.dataset.field = label;
    return ui.field(label, ta);
  }

  // What is said about the character or prop.
  function basePromptField() {
    const own = paintsOwnWords();
    basePromptBox = ui.textarea({ rows: 2, placeholder: "None", onInput: own ? spriteInpaint.setBasePrompt : (words) => { form().basePrompt = words; syncMake(); } });
    if (!own) basePromptBox.addEventListener("change", (e) => saveGroupWords(e.target.value.trim()));
    basePromptBox.dataset.field = "Base prompt";
    const reset = ui.hudButton("Reset", {
      title: `Back to the words of ${own ? "this picture" : "what it is made from"}`,
      onClick: () => (own ? spriteInpaint.setBasePrompt(null) : saveGroupWords(null)),
    });
    reset.dataset.action = "reset-base-prompt";
    basePromptBox.reset = reset;
    const head = el("span", "row-between", "Base prompt");
    head.append(reset);
    const field = el("div", "field");
    field.append(head, basePromptBox);
    basePromptBox.setAttribute("aria-label", "Base prompt");
    return field;
  }

  function generationArgs() {
    const f = form();
    const args = {
      group_id: activeGroupId,
      megapixels: f.megapixels,
      aspect: f.aspect,
      steps: f.steps,
      seed: f.seed,
      use_pixel_lora: f.usePixelLora,
      lora_name: f.loraName,
      lora_strength: f.loraStrength,
      negative: f.negative,
      base_prompt: groupWords(),
      ...ownAutoTags(),
    };
    if (kind === "portraits") {
      args.framing = f.framing;
      args.transparent_mode = f.transparentMode;
      args.expressions = Array.from(f.expressions);
    }
    return args;
  }

  let portraitCheck;
  function portraitsReady(g) {
    const args = generationArgs();
    if (!args.expressions.length || !args.expressions.every(expr => g.items.some(it => it.expr === expr && it.seed === args.seed))) return false;
    const key = JSON.stringify(args);
    if (portraitCheck?.group !== g || portraitCheck.key !== key) {
      const check = portraitCheck = { group: g, key };
      ps.call("sprite.portraits_ready", args).then(result => result.ready, () => false).then(ready => {
        check.ready = ready;
        if (portraitCheck === check && activeGroup() === g) syncMake();
      });
    }
    return portraitCheck.ready;
  }

  const lastRun = new WeakMap();

  function makeInputs() {
    const f = form();
    const g = activeGroup();
    return JSON.stringify({
      ...f, expressions: [...f.expressions], source: g.source_id, palette: groupPalette(g),
      target: painting() ? inpaintKey() : null,
      basePrompt: paintsOwnWords() ? spriteInpaint.basePrompt(inpaintKey()) : groupWords(),
    });
  }

  // The card's parts that follow the painted area and the tries, from the state.
  function syncMake() {
    if (!makeCard) return;
    const area = painting();
    const ready = hasPicture(activeGroup()) && (!area || spriteInpaint.hasArea(inpaintKey()));
    const f = form();
    const last = lastRun.get(f);
    const reroll = !area && kind === "portraits" ? portraitsReady(activeGroup())
      : !!last && last.inputs === makeInputs() && (area ? !!spriteTries.draft(inpaintKey(), "Inpaint")
        : activeGroup().items.some(it => it.id === last.id));
    makeCard.setAction({
      label: reroll ? "Reroll" : "Generate",
      primary: ready, disabled: !ready || uiState.busy || reroll === undefined, onClick: () => runGenerate(reroll),
    });
    if (!basePromptBox) return;
    const own = paintsOwnWords();
    const text = own ? spriteInpaint.basePrompt(inpaintKey()) : groupWords();
    if (document.activeElement !== basePromptBox) basePromptBox.value = text;
    basePromptBox.reset.disabled = text === (own ? basePromptOf() : sourceOf(activeGroup())?.base_prompt ?? "");
  }

  function paletteRow(g) {
    const btn = el("button", "ppal-btn");
    btn.type = "button";
    btn.setAttribute("aria-haspopup", "dialog");
    btn.onclick = () => ppalOpenFor(paletteScope(g));
    paletteBtn = btn;
    paletteFitSeg = el("div", "tex-seg");
    paletteFitRow = texRow("Palette fit", paletteFitSeg);
    paletteFitRow.firstChild.title = "How freely the generator reworks hues and shading to match the palette";
    renderPaletteBtn();
    const wrap = el("div", "ppal-gen-wrap");
    wrap.append(texRow("Palette", btn), paletteFitRow);
    return wrap;
  }

  function renderPaletteBtn() {
    const g = activeGroup();
    if (ppalScopeId()) closeSources();
    if (paletteBtn && g) {
      const pal = groupPalette(g);
      ppalRenderBtn(paletteBtn, pal, { active: ppalScopeId() === `sprite-${g.id}` });
      ppalRenderFitRow(paletteFitRow, paletteFitSeg, pal, (next) => {
        paletteScope(g).onPick(next);
        renderPaletteBtn();
        if (ppalScopeId() === `sprite-${g.id}`) ppalRender();
      });
    }
  }
  window.renderExtraPaletteButtons = renderPaletteBtn;

  function renderSidebar() {
    // Rebuilt while a box is typed in, it goes on there.
    const typing = document.activeElement;
    const at = sidebarEl.contains(typing) && typing.dataset.field && { field: typing.dataset.field, from: typing.selectionStart, to: typing.selectionEnd };
    const scrolled = sidebarEl.scrollTop;
    makeCard = basePromptBox = null;
    if (!data) {
      sidebarEl.replaceChildren(ui.card("Sprites", { foldable: false }, ui.status("Open a project to make sprites.", "todo")));
      return;
    }
    sidebarEl.replaceChildren(groupCard(), ...(activeGroup() ? [generateCard()] : []));
    if (!makeCard) return;
    bindRows();
    spriteInpaint.sync();
    sidebarEl.scrollTop = scrolled;
    const box = at && sidebarEl.querySelector(`[data-field="${at.field}"]`);
    if (!box) return;
    box.focus({ preventScroll: true });
    box.setSelectionRange(at.from, at.to);
  }

  const PROMPT_HINTS = {
    sprites: "sword swing pose, potion icon, side view",
    layers: "long wool coat with a fur collar",
    scenes: "village square at dusk, lanterns",
  };
  const AVOID_HINTS = {
    sprites: "blurry, text",
    portraits: "blurry, text",
    layers: "jacket, hat (to take them off)",
    scenes: "people, text",
  };
  const SHAPES = { sprites: ["1:1", "4:3", "3:4", "16:9"], scenes: ["16:9", "4:3", "1:1", "9:16"] };

  // The card that generates: a new picture with the kind's settings, or the painted area of one.
  function generateCard() {
    const g = activeGroup();
    const { mode } = g;
    const f = form();
    const area = painting();
    const it = area ? selectedItem() : null;
    const whole = !area && mode;
    const describe = textField("Describe", f.prompt, PROMPT_HINTS[mode] || PROMPT_HINTS.sprites, 2, (v) => { f.prompt = v; });
    const avoid = textField("Avoid / Exclude", f.negative, AVOID_HINTS[mode], 2, (v) => { f.negative = v; syncAutoTags(); });
    const transparent = (checked, onChange) => ui.checkbox("Transparent background", { checked, onChange });
    const checks = el("div", "row-gap sp-checks");
    checks.append(ui.checkbox("Pixel Art", { checked: f.usePixelLora, onChange: (on) => { f.pixelChosen = true; f.usePixelLora = on; syncAutoTags(); } }));
    if (whole === "sprites") checks.append(transparent(f.removeBg, (on) => { f.removeBg = on; syncAutoTags(); }));
    if (whole === "portraits") checks.append(transparent(f.transparentMode !== "solid_white", (on) => { f.transparentMode = on ? "anima_rgba" : "solid_white"; syncAutoTags(); }));
    const style = ui.select([{ id: "", label: "None" }, ...data.loras.map((l) => ({ id: l.file, label: l.name || l.file }))], {
      value: f.loraName,
      onChange: (v) => { f.loraName = v; renderSidebar(); },
    });
    const rows = el("template");
    rows.innerHTML = (SHAPES[whole] ? xsShapeRow("sp-aspect", SHAPES[whole], f.aspect) : "")
      + (whole && whole !== "layers" ? xsMegapixelsRow("sp-megapixels", "sp-size", f.megapixels) : "") // an outfit keeps its picture's size
      + xsSeedRow("sprites", "sp-seed", f.seed)
      + `<details class="subbox sp-more"><summary>More</summary>${
        xsAutoTagsRow("sp-auto-tags", "Auto tags", "Tags added automatically from your settings. Edit to override or clear.")
      }${xsAutoTagsRow("sp-auto-avoid", "Auto avoid", "Tags added to Avoid for a transparent background. Edit to override or clear.")}</details>`;
    makeCard = ui.card(it ? it.label : `New ${KIND_NAMES[mode]}`, { stepNum: 2, action: { label: "Generate", lockBusy: false } }, ...[
      texRow("Redraw", texSeg("Redraw", [["area", "Painted Area"], ["whole", "Whole Picture"]], area ? "area" : "whole", setRedraw, inpaintKey() ? [] : ["area"])),
      area && inpaintHostEl,
      whole === "portraits" && framingRow(),
      whole === "portraits" && expressionRows(g),
      whole !== "portraits" && describe,
      avoid,
      basePromptField(),
      (area || mode === "layers") && ui.slider({
        label: "Strength", ends: ["Less", "More"], min: 0.2, max: 1.0, step: 0.05, value: f.denoise,
        onInput: (v) => { f.denoise = v; },
      }),
      checks,
      whole === "scenes" && sceneRefRow(),
      !it && paletteRow(g), // a saved picture keeps its own
      ui.field("Style", style),
      f.loraName && ui.slider({ label: "Style Strength", min: 0, max: 2, step: 0.05, value: f.loraStrength, onInput: (v) => { f.loraStrength = v; } }),
      rows.content,
    ].filter(Boolean));
    makeCard.addEventListener("input", syncMake);
    makeCard.addEventListener("change", syncMake);
    return makeCard;
  }

  // The rows that are found by their ids, once they are in the page.
  function bindRows() {
    const f = form();
    xsBindSegs();
    $("sp-aspect")?.addEventListener("change", (e) => { f.aspect = e.target.value; });
    if ($("sp-megapixels")) {
      const mp = xsMegapixelsInit({
        inputId: "sp-megapixels", aspectId: "sp-aspect", outId: "sp-size", containerSel: ".xs-mp",
        computeSize: (aspect, value) => sizeFromAspectMp($("sp-aspect") ? aspect : f.aspect, value),
        onChange: () => { f.megapixels = mp.value(); syncMake(); },
      });
      mp.bind();
    }
    xsSeedInit("sprites", {
      onChange(seed) { f.seed = seed; syncMake(); },
      onCommit(seed) {
        const g = activeGroup();
        g.settings.seed = seed;
        ps.call("sprite.group_settings", { group_id: g.id, settings: { seed } }).catch(err => toast(err.message, true));
      },
    });
    const more = sidebarEl.querySelector(".sp-more");
    more.open = moreOpen;
    more.ontoggle = () => { moreOpen = more.open; };
    for (const [id, field] of [["sp-auto-tags", "autoTags"], ["sp-auto-avoid", "autoAvoid"]]) {
      $(id).dataset.field = id;
      xsAutoTagsSet(id, f[field]);
      xsAutoTagsInit(id, () => {
        f[field] = xsAutoTagsValue(id) ?? null;
        syncMake();
        syncAutoTags();
      });
    }
    syncAutoTags();
  }

  // The automatic tags of the card's settings, in their fields unless something else was typed there.
  async function syncAutoTags() {
    const show = () => {
      xsAutoTagsSync("sp-auto-tags", addedTags.auto_tags);
      xsAutoTagsSync("sp-auto-avoid", addedTags.auto_negative);
    };
    show();
    const f = form();
    const want = {
      group_id: activeGroupId, ...(painting() && selectedItem() && { item_id: selectedItemId }),
      negative: f.negative, remove_bg: f.removeBg, transparent_mode: f.transparentMode, use_pixel_lora: f.usePixelLora,
    };
    const key = JSON.stringify([want, activeGroup().source_id]);
    if (syncAutoTags.key === key) return;
    syncAutoTags.key = key;
    const read = await ps.call("sprite.auto_tags", want).catch(() => null);
    if (!read || syncAutoTags.key !== key || !$("sp-auto-tags")) return;
    addedTags = read;
    show();
  }

  function setRedraw(redraw) {
    form().redraw = redraw;
    activeTool = null;
    renderSidebar();
    syncScreen();
    renderStage();
  }

  const framingRow = () => texRow("Framing", texSeg("Framing", [["headshot", "Face"], ["bust", "Bust"], ["half_body", "Waist"]], form().framing, (v) => {
    form().framing = v;
    renderSidebar();
  }));

  function expressionRows(g) {
    const picked = form().expressions;
    const grid = el("div", "sp-expr-grid tex-seg");
    [...data.presets.expressions, ...g.custom_expressions].forEach((ex) => {
      const on = picked.has(ex.id);
      const chip = el("button", on ? "active" : "", ex.label);
      chip.type = "button";
      chip.title = ex.tags || ex.label;
      chip.setAttribute("aria-pressed", String(on));
      chip.onclick = () => {
        if (on) picked.delete(ex.id);
        else picked.add(ex.id);
        renderSidebar();
      };
      grid.appendChild(chip);
    });
    const custom = el("input");
    custom.type = "text";
    custom.placeholder = "Another expression, then Enter";
    custom.onkeydown = async (e) => {
      const label = custom.value.trim();
      if (e.key !== "Enter" || !label) return;
      try {
        const res = await ps.call("sprite.group_update", { group_id: g.id, custom_expressions: [...g.custom_expressions, { label, tags: label }] });
        picked.add(res.group.custom_expressions.at(-1).id);
        await refreshState(true);
      } catch (err) {
        ps.toast(err.message, true);
      }
    };
    const rows = el("div", "sp-expressions");
    rows.append(ui.field(`Expressions (${picked.size})`, grid), custom);
    return rows;
  }

  function sceneRefRow() {
    const ref = form().sceneRef;
    const box = el("span", "sp-ref2");
    box.append(ui.hudButton(ref ? ref.name : "Add a picture", {
      title: "A second picture the scene borrows from",
      onClick: () => fileExtraRefInp.click(),
    }));
    if (ref) box.append(ui.hudButton("Remove", { onClick: () => { form().sceneRef = null; renderSidebar(); } }));
    return texRow("Also from", box);
  }

  // ---- Stage: the picked result in the shared frame ----

  let preview = null;
  async function outfitUrl(g, saved) {
    const edits = [];
    const draft = !selectedItemId && spriteTries.entry(inpaintKey());
    for (const it of draft ? [...g.items, editablePicture()] : g.items) {
      const key = pictureKey(it.id);
      const entry = spriteTries.entry(key);
      const layer = pictureEditUrl("sprite", it.id) || entry?.url;
      if (!layer || it.visible === false) continue;
      const mask = pictureMaskB64(key);
      edits.push({
        item_id: it.draft_id ? null : it.id,
        layer_b64: layer.split(",")[1],
        erase_b64: mask === undefined ? entry?.erase_b64 : mask,
      });
    }
    const outline = looks.outline.cfg(outfitKey(g));
    if (!edits.length && !outline) return saved;
    const args = { group_id: g.id, edits, outline: outline || undefined };
    const key = JSON.stringify([saved, args]);
    if (preview?.key !== key) {
      const url = ps.call("sprite.outfit_preview", args).then((result) => inpaintPng(result.image_b64));
      preview = { key, url };
    }
    return preview.url;
  }

  let stageSeq = 0;
  let hasEdge = false; // the shown picture has transparent pixels
  let stageKey = ""; // what the zoom was made for: another picture gets it again
  let liveOn = false;

  let compareDom = null;

  function showPicture(url, key) {
    stageKey = key;
    imgEl.hidden = !url;
    if (!url) imgEl.removeAttribute("src");
    else if (imgEl.getAttribute("src") !== url) imgEl.src = url;
    syncEmpty();
    syncEditBar();
  }

  // What to do first, over the empty view.
  function syncEmpty() {
    const g = activeGroup();
    const missing = !!g && !hasPicture(g);
    emptyStageEl.hidden = !imgEl.hidden || (!!g && !missing && (g.mode === "layers" || g.items.length > 0));
    const card = el("div", "subbox sp-empty-card");
    if (missing) {
      const acts = el("div", "sp-form-acts");
      const concept = data.concepts.concept_enabled;
      if (concept) acts.append(ui.button("Make a Concept", { primary: true, onClick: () => ps.navigate("concept") }));
      acts.append(ui.button("Upload a Picture", { primary: !concept, onClick: () => fileSourceInp.click() }));
      card.append(el("b", "", `No picture of the ${data.kind} yet`), acts);
    } else {
      card.append(el("b", "", `No ${(g ? RESULT_NAMES : MODE_LABELS)[kind].toLowerCase()} yet`));
    }
    emptyStageEl.replaceChildren(card);
  }

  function showLiveStepPreview(url) {
    if (!url) return;
    stageSeq += 1;
    liveOn = true;
    closeTool();
    spriteInpaint.close();
    syncLook(null);
    showPicture(url, "live");
  }

  async function renderStage() {
    const seq = ++stageSeq;
    const g = activeGroup();
    const it = editablePicture();
    const keys = changedKeys();
    const worn = g?.mode === "layers";
    const saved = worn && groupUrl(g) ? await ps.assets.url(groupUrl(g)) : "";
    if (seq !== stageSeq) return;
    const url = worn ? saved && await outfitUrl(g, saved) : it ? await shownUrl(it) : "";
    const size = worn && url && await loadImageElement(url);
    let before = null;
    if (keys.length) {
      if (worn) before = saved;
      else if (it) before = it.draft_id ? it.url : await ps.assets.url(it.url).catch(() => null);
    }
    if (seq !== stageSeq) return;
    liveOn = false;
    showPicture(url, `${g?.id}|${it?.id}`);
    const thumb = worn && sidebarEl.querySelector(".sp-group.sel img");
    if (thumb && url && thumb.src !== url) thumb.src = url;
    // One tool is put down before the next is taken: each has the frame for itself.
    const brush = !!url && !activeTool && painting();
    if (!brush) spriteInpaint.close();
    syncLook(url && LOOK_TOOLS.includes(activeTool) ? activeTool : null, worn ? size : it);
    if (brush) spriteInpaint.open(inpaintKey(), worn ? size : it);
    await syncTool(size);
    if (seq !== stageSeq) return;
    const canvas = frameEl.querySelector(":scope > :is(.pixel-paint-canvas, .cutout-edit-canvas)");
    if (canvas && size) {
      const ctx = canvas.getContext("2d");
      ctx.imageSmoothingEnabled = false;
      ctx.globalCompositeOperation = "copy";
      ctx.drawImage(size, 0, 0, canvas.width, canvas.height);
      ctx.globalCompositeOperation = "source-over";
    }
    xsSyncCompare({ dom: compareDom, tool: activeTool, keys, before });
  }

  let openTool = null; // what the shared tool is open on

  function closeTool() {
    openTool = null;
    frameEl._closePaintMode();
    frameEl._closeCutoutMode();
  }

  // The shared tool follows the picked tool and result, and starts again when the saved picture changes.
  async function syncTool(size) {
    const it = editablePicture();
    const entry = it && spriteTries.entry(pictureKey(it.id));
    const want = it && DRAW_TOOLS.includes(activeTool) ? `${activeTool}|${it.id}|${entry?.url || it.url}|${size?.width}|${size?.height}` : null;
    if ((openTool?.key || null) === want) return openTool?.ready;
    closeTool();
    if (!want) return;
    openTool = { key: want };
    openTool.ready = enterTool(it, want, size);
    return openTool.ready;
  }

  async function enterTool(it, want, size) {
    const [cutout, raw] = it.draft_id ? [it.url, it.url] : await Promise.all([it.url, it.restore_url].map((url) => ps.assets.url(url).catch(() => "")));
    const entry = spriteTries.entry(pictureKey(it.id));
    const mask = entry ? entry.eraseUrl : it.erase_url && await ps.assets.url(it.erase_url);
    if (openTool?.key !== want) return;
    const opts = { target: "sprite", id: it.id, screen: "sprites", urls: { cutout, raw }, item: { id: it.id, data: { url: cutout }, sprite: it } };
    if (size) opts.underneath = { url: mask, width: size.width, height: size.height };
    await (activeTool === "paint" ? frameEl._enterPaintMode(opts) : frameEl._enterCutoutMode(opts));
  }

  let openLook = null; // "<tool>|<picture>" that Style, Palette or Outline is open on

  function syncLook(tool, size) {
    const g = activeGroup();
    const around = tool === "outline" && g.mode === "layers" ? g : null; // the outline goes around the whole outfit
    const want = tool && `${tool}|${around ? outfitKey(around) : selectedItemId}`;
    if (openLook === want) return;
    openLook = want;
    if (tool !== "style") spriteStyle.close();
    if (tool !== "palette") looks.paletteTool.close();
    if (tool !== "outline") looks.outline.close();
    if (tool === "style") spriteStyle.open(pictureKey(selectedItemId), size);
    if (tool === "palette") looks.paletteTool.open();
    if (tool === "outline") looks.outline.open(around ? "outfit" : "sprite", around?.id || selectedItemId);
  }

  // ---- Tool Rail & Options Row ----

  function canUse(toolId) {
    if (toolId === "inpaint") return !!inpaintKey();
    const outfit = activeGroup()?.mode === "layers";
    if (toolId === "outline") return (outfit || !!selectedItem()) && hasEdge; // without an edge there is nothing to go around
    if (DRAW_TOOLS.includes(toolId)) return !!editablePicture();
    if (!selectedItem()) return false;
    if (toolId === "style" || toolId === "palette") return data.concepts.concept_enabled; // it draws the way the concept was
    return true;
  }

  const brushInHand = () => !activeTool && painting();

  function setTool(nextTool) {
    if (nextTool === "inpaint") return setRedraw(brushInHand() ? "whole" : "area");
    activeTool = activeTool === nextTool ? null : nextTool;
    if (activeTool) xsCompare.cutOn = false;
    syncScreen();
    renderStage();
  }

  // Everything around the picture, from the state.
  function syncScreen() {
    if (activeTool && !canUse(activeTool)) activeTool = null;
    syncEditBar();
    toolRail.sync({ tool: brushInHand() ? "inpaint" : activeTool, busy: uiState.busy, can: canUse });

    const it = editablePicture();
    const around = activeTool === "outline" && activeGroup().mode === "layers" ? activeGroup() : null;
    const hosts = { paint: paintHostEl, cut: cutHostEl, style: styleHostEl, palette: paletteHostEl, outline: outlineHostEl };
    optionsRow.sync({
      tool: activeTool, can: canUse, name: around ? around.name : it ? it.label || it.id : "", picked: !!(around || it),
      els: activeTool ? [hosts[activeTool]] : [],
      caption: String(it?.prompt || "").trim(), changed: changedKeys().length > 0,
    });
    strip.sync({
      ...results, sel: selectedItemId, making: null,
      actions: !activeGroup() ? [] : activeGroup().items.length ? [btnUpload, btnDownloadAll] : [btnUpload],
    });
  }

  // ---- Results ----

  let stripSeq = 0;
  async function renderStrip() {
    const seq = ++stripSeq;
    const g = activeGroup();
    const items = await Promise.all((g?.items || []).map(async (it) => ({
      id: it.id,
      label: it.label || it.id,
      thumb: await shownUrl(it),
      title: it.pixel_lora_file,
      group: g.mode === "portraits" ? it.expr : "",
      palette: { colors: ppalColors(spriteTries.entry(pictureKey(it.id))?.palette || it.palette) },
      pending: hasPendingForItem(it.id),
      off: g.mode === "layers" && it.visible === false,
      item: it,
    })));
    if (seq !== stripSeq) return;
    if (g?.mode === "layers") items.unshift({ id: null, label: "New Piece", group: "", pending: hasPendingForItem(`new.${g.id}`) });
    results = { name: g ? RESULT_NAMES[g.mode] : "", items };
    syncScreen();
  }

  // ---- Actions ----

  async function runGenerate(reroll) {
    const g = activeGroup();
    const mode = g.mode;
    const f = form();
    if (reroll) xsKeepSeed("sprites", xsRandomSeed());
    const inputs = makeInputs();
    if (painting()) {
      activeTool = null;
      syncScreen();
      await renderStage(); // the brush is back in hand
      const result = await spriteInpaint.run();
      if (result) lastRun.set(f, { inputs });
      syncMake();
      return;
    }
    const args = generationArgs();
    if (mode === "portraits") {
      if (!args.expressions.length) return ps.toast("Pick at least one expression.", true);
    } else if (mode === "layers") {
      args.prompt = f.prompt.trim();
      args.denoise = f.denoise;
      if (!args.prompt && !f.negative.trim()) return ps.toast("Describe the piece, or what to take off.", true);
    } else if (mode === "scenes") {
      args.prompt = f.prompt.trim();
      if (f.sceneRef) args.extra_ref_b64 = f.sceneRef.b64;
      if (!args.prompt) return ps.toast("Describe the scene to generate.", true);
    } else {
      args.prompt = f.prompt.trim();
      args.remove_bg = f.removeBg;
      if (!args.prompt) {
        sidebarEl.querySelector('[data-field="Describe"]').focus();
        return ps.toast("Write in Describe first.", true);
      }
    }

    let res = null;
    try {
      res = await ps.runJob(`Generating ${g.name}…`, "sprite.generate", args, {
        rethrow: false,
        // the steps show on this group's stage only (another group may be open by now)
        onPreview: (url) => { if (activeGroupId === g.id) showLiveStepPreview(url); },
      });
    } finally {
      if (liveOn && (!res?.ok || res.interrupted)) renderStage();
    }
    if (res?.ok && !res.interrupted) {
      const result = res.generated.at(-1);
      if (result) {
        lastRun.set(f, { inputs, id: result.id });
        if (activeGroupId === g.id) selectedItemId = result.id;
      }
      await refreshState(true);
    }
  }

  function selectResult(id) {
    selectedItemId = id;
    renderSidebar();
    syncScreen();
    renderStage();
  }

  async function renamePicked(label) {
    try {
      await ps.call("sprite.item_update", { item_id: selectedItemId, label });
      await refreshState(true);
    } catch (err) {
      ps.toast(err.message, true);
    }
  }

  // Fills the card with what a picture was made with.
  async function useSettings({ made_with: made, expr, seed }) {
    Object.assign(form(), formOf(made), { pixelChosen: true, redraw: "whole", ...(expr && { expressions: new Set([expr]) }) });
    activeTool = null;
    await saveGroupWords(made.base_prompt);
    if (seed >= 0) xsKeepSeed("sprites", seed);
    await updateGroup({ settings: { palette: made.palette } }, "Could not use its palette.");
    toast("Its settings are in the card.");
  }

  function reuseSeed({ seed, label }) {
    lastRun.delete(form());
    xsKeepSeed("sprites", seed, label);
  }

  // Pictures that are gone, or saved with what waited for Apply on them.
  function forgetPictures(keys) {
    steps.drop((step) => step.keys.some((k) => keys.some((key) => k.endsWith(`:${key}`))));
    keys.forEach((key) => pictureDocs.delete(key));
    spriteInpaint.forget(keys.map((key) => `inpaint:${key}`));
    spriteStyle.forget(keys);
    looks.forget(keys);
  }

  function copyTo(item, anchor) {
    xsOpenMenu({ id: "copy-to" }, groupsOf(kind).filter((g) => g.id !== activeGroupId).map((g) => ({
      label: g.name,
      run: async () => {
        try {
          await ps.call("sprite.item_copy", { item_id: item.id, group_id: g.id });
          toast(`Copied '${item.label}' to '${g.name}'.`);
          await refreshState(true);
        } catch (err) {
          toast(err.message, true);
        }
      },
    })), anchor);
  }

  // Uses a picture, or puts a piece on or takes it off.
  async function toggleCorner({ item }) {
    const change = kind === "layers" ? { visible: item.visible === false } : { crown: true };
    if (change.crown && item.crowned) return;
    try {
      await ps.call("sprite.item_update", { item_id: item.id, ...change });
      await refreshState(true);
    } catch (err) {
      toast(err.message, true);
    }
  }

  const deletePicked = () => xsDeleteItem({
    screen: "sprites",
    items: results.items,
    item: selectedItem() && results.items.find((x) => x.id === selectedItemId),
    remove: ({ id }) => ps.call("sprite.item_delete", { item_id: id }),
    pick: (id) => {
      forgetPictures([pictureKey(selectedItemId)]);
      selectedItemId = id;
      return refreshState(true);
    },
  });

  async function applyEdits() {
    const keys = ps.pending.keys("sprites");
    if (!keys.length || uiState.busy) return;
    try {
      await xsApplyEdits(keys, steps, async () => {
        if (activeTool) setTool(activeTool);
        closeTool();
        pictureDocsForget(keys);
        spriteInpaint.forget(keys);
        const pictures = [...new Set(keys.map((key) => key.slice(key.indexOf(":") + 1)))];
        spriteStyle.forget(pictures);
        looks.forget(pictures);
        await refreshState(true);
      });
    } catch (err) {
      toast(err.message, true);
    }
  }

  async function discardEdits() {
    const keys = ps.pending.keys("sprites");
    if (!keys.length || uiState.busy) return;
    steps.push(await xsDiscardEdits(keys));
    syncEditBar();
  }

  async function moveStep(dir) {
    if (uiState.busy) return;
    try {
      await steps.move(dir);
    } catch (err) {
      toast(err.message, true);
    }
    syncEditBar();
  }

  function renderAll() {
    renderSidebar();
    if (sourcePanel) renderSources();
    syncScreen();
    renderStage();
    renderStrip();
  }

  // ---- Mount DOM ----

  function buildDom() {
    const rootEl = el("div", "sp-shell");

    // The screen template's frame (theme.css): cards left; edit bar, view + tool rail, results, options row right.
    sidebarEl = el("aside", "sp-sidebar");
    const main = el("main", "xs-main sp-main");

    btnSaveCopy = ui.hudButton("Save as Copy", {
      title: "Keep the original and add this one as a new result",
      onClick: () => spriteInpaint.saveCopy(inpaintKey()),
    });
    editBar = xsEditBar({
      toggles: [XS_ZOOM, { id: "checker", label: "Checker" }],
      onToggle: setView,
      onUndo: () => moveStep("undo"),
      onRedo: () => moveStep("redo"),
      onDiscard: discardEdits,
      onApply: applyEdits,
      extras: [btnSaveCopy],
    });

    const stage = el("div", "xs-stage");
    stageHostEl = el("div", "xs-view sp-stage-host");
    frameEl = el("div", "concept-frame xs-frame checkerboard");
    imgEl = el("img");
    imgEl.alt = "";
    imgEl.draggable = false;
    imgEl.hidden = true;
    let sized = "";
    imgEl.addEventListener("load", () => {
      const edge = xsHasClearPixels(imgEl);
      if (edge !== hasEdge) {
        hasEdge = edge;
        syncScreen();
        if (!liveOn) renderStage();
      }
      const key = `${stageKey}|${imgEl.naturalWidth}x${imgEl.naturalHeight}`;
      if (key !== sized) applyZoom(zoomMode || "fit");
      sized = key;
    });
    frameEl.append(imgEl);
    stageHostEl.appendChild(frameEl);
    paintHostEl = el("div", "cutout-bar-host");
    cutHostEl = el("div", "cutout-bar-host");
    inpaintHostEl = el("div", "sp-brush");
    // Any of the brush's controls picks it up again.
    inpaintHostEl.addEventListener("click", () => { if (activeTool) setRedraw("area"); }, true);
    styleHostEl = el("div", "cutout-bar-host");
    paletteHostEl = el("div", "cutout-bar-host");
    outlineHostEl = el("div", "cutout-bar-host");
    const inpaintUrl = (target, id, look) => spriteTries.url(`${target}:${id}`, look);
    attachInlineZoomPan(frameEl, () => imgEl, null, onZoom, {
      externalBarHost: cutHostEl,
      pending: true,
      inpaintUrl,
      actions: { save: savePicture().action, args: savePicture().args },
    });
    attachPixelPaint(frameEl, () => imgEl, {
      externalBarHost: paintHostEl,
      inpaintUrl,
      palette: ({ sprite }) => spriteTries.entry(pictureKey(sprite.id))?.palette || (ppalIsLimited(sprite.palette) ? sprite.palette : groupPalette(activeGroup())),
      save: savePicture,
    });
    initInlineZoomFrames();
    compareDom = { button: editBar.compare, body: frameEl, view: stageHostEl };
    emptyStageEl = el("div", "sp-empty-stage");
    stageHostEl.appendChild(emptyStageEl);
    // The page can render before its frame has a size, and the frame can change its size.
    new ResizeObserver(() => { if (zoomMode && imgEl.naturalWidth) applyZoom(zoomMode); }).observe(frameEl);

    toolRail = xsToolRail({ tools: TOOLS, onTool: setTool });
    stage.append(stageHostEl, toolRail.el);

    btnUpload = xsHud("Upload", () => fileAddResultInp.click());
    btnUpload.title = "Add a picture of your own as a result";
    btnDownloadAll = xsHud("Download All", () => ps.assets.download("/api/plugins/sprite/export-zip", "sprites.zip").catch((e) => toast(e.message, true)));
    btnDownloadAll.title = "Every result as a ZIP";
    strip = xsStrip({
      id: "sprites-grid",
      // A picture of a set is the one in use; a piece of an outfit is worn or not.
      corner: {
        quick: () => kind === "layers",
        icon: ({ item }) => (kind !== "layers" ? "crown" : item.visible === false ? "eye-off" : "eye"),
        active: ({ item }) => (kind === "layers" ? item.visible !== false : item.crowned),
        marked: ({ item }) => (kind === "layers" ? item.visible === false : item.crowned),
        title: ({ item }) => (kind === "layers" ? (item.visible === false ? "Wear it" : "Take it off") : item.crowned ? "In use" : "Use this one"),
        toggle: toggleCorner,
      },
      menu: ({ item }) => [
        { label: "Rename", run: () => strip.rename(item, renamePicked) },
        ...(item.seed >= 0 ? [{ label: "Reuse Its Seed", run: () => reuseSeed(item) }] : []),
        ...(item.made_with ? [{ label: "Use its settings", run: () => useSettings(item) }] : []),
        ...(groupsOf(kind).length > 1 ? [{ label: "Copy to", run: (anchor) => copyTo(item, anchor) }] : []),
        { label: "Download PNG", href: item.url },
        { label: "Delete", key: "Del", busy: true, run: deletePicked },
      ],
      onSelect: selectResult,
    });

    optionsRow = xsOptionsRow({ tools: TOOLS });

    main.append(editBar.el, stage, strip.el, optionsRow.el);
    const body = el("div", "sp-body");
    body.append(sidebarEl, main);

    const pickFile = (onFile) => {
      const inp = el("input", "sp-hidden-file");
      inp.type = "file";
      inp.accept = "image/png,image/jpeg,image/webp";
      inp.onchange = async () => {
        const f = inp.files?.[0];
        inp.value = "";
        if (f) await onFile(f).catch((err) => ps.toast(err.message || "Could not read the picture.", true));
      };
      return inp;
    };
    fileSourceInp = pickFile(async (f) => {
      const g = activeGroup();
      await ps.call("sprite.upload_source", {
        image_b64: await fileToBase64(f),
        label: f.name.replace(/\.[^.]+$/, ""),
        group_id: g ? g.id : null,
      });
      await refreshState(true);
    });
    fileExtraRefInp = pickFile(async (f) => {
      form().sceneRef = { b64: await fileToBase64(f), name: f.name.replace(/\.[^.]+$/, "").slice(0, 18) };
      renderSidebar();
    });
    fileAddResultInp = pickFile(async (f) => {
      const g = activeGroup();
      if (!g) return;
      const label = f.name.replace(/\.[^.]+$/, "");
      const { id } = await ps.call("sprite.add", { mode: g.mode, group_id: g.id, image_b64: await fileToBase64(f), label, title: label });
      if (activeGroupId === g.id) selectedItemId = id;
      await refreshState(true);
    });

    rootEl.append(body, fileSourceInp, fileExtraRefInp, fileAddResultInp);

    xsBindKeys({
      tools: TOOLS,
      can: canUse,
      items: () => results.items,
      sel: () => selectedItemId,
      tool: () => activeTool,
      frame: () => frameEl,
      onTool: setTool,
      onSelect: selectResult,
      onMove: moveStep,
      onDelete: deletePicked,
      onEscape: closeSources,
    });

    return rootEl;
  }

  ps.mount("screen.workbench", buildDom(), {
    toolbar: false,
    mount() {
      return refreshState(false);
    },
    onState() {
      refreshState(true);
    },
  });

  ps.on("pending", () => {
    syncScreen();
    if (!liveOn) renderStage();
    renderStrip();
  });
  ps.on("pending.edit", (edit) => {
    steps.push(xsEditStep(edit, spriteTries.editStep(edit)));
    syncEditBar();
  });

  let working = false;
  function syncBusy() {
    uiState.busy = working || ps.busy();
    spriteInpaint.sync();
    spriteStyle.sync();
    if (looks.paletteTool.active()) looks.paletteTool.render();
    syncScreen();
    xsSyncMenu();
  }
  window.setBusy = (on) => {
    working = on;
    syncBusy();
  };
  ps.on("busy", syncBusy);
})();
