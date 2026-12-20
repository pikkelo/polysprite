/* The LOD probe's page script (tests only): a pick-one grid in the LOD card and a tool on the rail,
   built with the page API (window.ps). Picking a level is a pending edit: Apply keeps it, Undo and
   Discard take it back. */
(function () {
  const ps = window.ps;
  if (!ps || ps.version.split(".")[0] !== "1") return;

  let data = { levels: [], picked: null };

  // A small preview of a level: a mesh-like pattern, denser for more triangles.
  function thumb(level, i) {
    const c = document.createElement("canvas");
    c.width = 48;
    c.height = 36;
    const g = c.getContext("2d");
    g.fillStyle = "#2b2326";
    g.fillRect(0, 0, 48, 36);
    g.strokeStyle = "#d3c0ac";
    const n = Math.max(1, 6 - i * 2);
    for (let y = 0; y <= n; y++) {
      for (let x = 0; x <= n; x++) {
        const px = 6 + (x * 36) / n;
        const py = 4 + (y * 28) / n;
        if (x < n) g.strokeRect(px, py, 36 / n, 28 / n);
        if (x < n && y < n) {
          g.beginPath();
          g.moveTo(px, py);
          g.lineTo(px + 36 / n, py + 28 / n);
          g.stroke();
        }
      }
    }
    return c;
  }

  const fmt = (n) => Number(n).toLocaleString("en-US");
  const items = () => data.levels.map((t, i) => ({ id: i, label: `${fmt(t)} tris`, el: thumb(t, i) }));

  const grid = ps.mount("pick", null, {
    step: "lod",
    items: [],
    onPick: (id) => pick(id === null ? null : Number(id)),
  });

  const seg = ps.ui.segmented([], { label: "LOD level" });
  const segBox = ps.ui.optionsRow(seg);

  function show(v) {
    grid.set(items(), v);
    renderSeg(v);
  }

  function renderSeg(v) {
    seg.innerHTML = "";
    data.levels.forEach((t, i) => {
      const b = ps.ui.hudButton(`LOD${i}`, { title: `${fmt(t)} tris`, active: v === i });
      b.onclick = () => pick(v === i ? null : i);
      seg.appendChild(b);
    });
  }

  function pick(index) {
    const ok = ps.pending.add({
      key: "lod.pick",
      label: "LOD level",
      value: index,
      previous: data.picked,
      step: "lod",
      action: "lod.pick",
      args: (v) => ({ index: v }),
      show,
    });
    if (!ok) show(data.picked); // no model to edit: nothing changes
  }

  async function load() {
    try {
      data = await ps.call("lod.get");
    } catch (_) {
      return;
    }
    show(data.picked);
  }

  ps.mount("rail.tool", segBox, {
    id: "lod",
    label: "LOD",
    group: "shape",
    key: "o",
    hint: "O turns it off",
  });

  ps.state.on("state", load);
  load();
})();
