// The Probe view screen: draws what it is shown.
(function () {
  "use strict";
  window.probeDraws = [];
  const label = document.createElement("div");
  label.className = "probe-view";
  ps.mount("screen.view", null, {
    toggles: [{ id: "grid", label: "Grid", value: true }],
    draw: (el, item, view) => {
      window.probeDraws.push({ item: item && item.id, view });
      label.textContent = item ? item.label : "Nothing yet";
      if (!label.parentNode) el.appendChild(label);
    },
  });
})();
