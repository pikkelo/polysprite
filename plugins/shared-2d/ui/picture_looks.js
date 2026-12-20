// A picture shows its Inpaint, Style or Palette try (including earlier strokes), then later strokes, then its outline.
const PICTURE_NO_PALETTE = { source: "none" };

async function pictureB64(url) {
  const im = await loadImageElement(url);
  const c = document.createElement("canvas");
  c.width = im.naturalWidth;
  c.height = im.naturalHeight;
  c.getContext("2d").drawImage(im, 0, 0);
  return c.toDataURL("image/png").split(",")[1];
}

function pictureLooks(page) {
  // The picture the strokes are painted on.
  const baseUrl = (key) => page.tries().url(key) || page.savedUrl(key);
  const strokesUrl = (key) => {
    const at = key.indexOf(":");
    return pictureEditUrl(key.slice(0, at), key.slice(at + 1)) || baseUrl(key);
  };
  const shownUrl = (key) => outline.url(key, strokesUrl(key)) || strokesUrl(key);

  async function finishedUrl(key) {
    const strokes = strokesUrl(key);
    return (await outline.finished(key, strokes)) || strokes;
  }

  const outline = pictureOutline({
    host: page.outlineHost,
    screen: page.screen,
    sourceUrl: (target, id) => strokesUrl(`${target}:${id}`),
    save: page.save,
    saved: page.savedOutline,
    redraw: () => page.redraw(),
  });

  const strength = { denoise: PALETTE_STRENGTH };
  const palette = (item) => page.tries().entry(item?.key)?.palette || item?.palette;
  let pick = null;
  const selected = () => pick?.key === page.item()?.key ? pick?.value : null;
  const current = () => selected() || palette(page.item()) || PICTURE_NO_PALETTE;

  function pickPalette(value) {
    if (!page.item() || uiState.busy) return;
    pick = { key: page.item().key, value };
    return changed();
  }

  const status = () => ({ moved: ppalIsLimited(current()) });

  function changed() {
    paletteTool.render();
    return page.style().auto(status, preview);
  }

  async function preview() {
    if (uiState.busy || !ppalIsLimited(current())) return;
    if (await page.style().palette(current(), strength.denoise)) {
      page.redraw();
    }
    paletteTool.render();
  }

  let shown;
  const paletteTool = ppalTool({
    host: page.paletteHost,
    scope: () => ({
      id: "picture",
      title: page.title(),
      emptyLabel: "None",
      get: current,
      applied: () => page.item()?.palette || PICTURE_NO_PALETTE,
      isPending: () => !!selected() || !!page.tries().entry(page.item()?.key)?.palette,
      onPick: pickPalette,
      onEdit: pickPalette,
    }),
    switchTry: async (delta) => {
      const key = page.item().key;
      if (!page.tries().canStep(key, delta)) return;
      pick = null;
      await page.tries().step(key, delta);
      page.redraw();
    },
    controls: () => {
      const key = page.item()?.key;
      const entry = page.tries().entry(key);
      if (entry !== shown) {
        shown = entry;
        pick = null;
        ppalRender();
      }
      const draft = page.tries().draft(key, "Palette");
      return {
        state: strength, draft, keep: page.style().keepEdits(), changed: page.style().fromPicture() && changed,
        buttons: page.style().previewButtons(status, preview),
        moved: !!draft || !!selected() || strength.denoise !== PALETTE_STRENGTH,
        reset: async () => {
          pick = null;
          strength.denoise = PALETTE_STRENGTH;
          await page.style().resetPalette(key);
          ppalRender();
          paletteTool.render();
        },
      };
    },
    toolOff: page.toolOff,
  });

  function forget(keys) {
    if (keys.includes(pick?.key)) pick = null;
    outline.forget(keys.map((key) => `outline:${key}`));
  }

  function clear() {
    shown = pick = null;
    outline.clear();
  }

  return { baseUrl, strokesUrl, shownUrl, finishedUrl, palette, outline, paletteTool, paletteChanged: changed, forget, clear };
}
