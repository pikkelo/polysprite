/* ==== UX-A: Getting started guide (first launch, reopen from "? Guide") ==== */
// Three illustrated stages, with project-specific copy and artwork.
const GUIDE_STEPS = [
  ["Concept", "Describe a character or upload an image."],
  ["3D & Texture", "Create a mesh and pixel textures."],
  ["Rig & Export", "Add movement, then export to your game."],
];
const GUIDE_STEPS_PROP = [
  ["Concept", "Describe a prop or upload an image."],
  ["3D & Texture", "Create a mesh and pixel textures."],
  ["Parts & Export", "Export a static prop or add moving parts."],
];

let guideExample = null;
let guideExampleKind = null;

function selectGuideExample(button) {
  guideExample = button === guideExample ? null : button;
  for (const choice of document.querySelectorAll(".guide-examples [data-example-tags]")) {
    choice.setAttribute("aria-pressed", String(choice === guideExample));
  }
}

async function startGuideConcept() {
  const example = guideExample ? { ...guideExample.dataset } : null;
  const kinds = typeof shellKinds === "function" ? shellKinds() : [];
  const kind = (uiState.kind && kinds.some((k) => k.id === uiState.kind) ? uiState.kind : kinds[0]?.id) || "";
  closeGuide();
  if (!kind) {
    document.getElementById("btn-open-plugins")?.click();
    return;
  }
  const info = typeof shellKindInfo === "function" ? shellKindInfo(kind) : null;
  const startScreen = info?.default_screen;
  const fill = example && String(info?.owner || "").startsWith("plugin:") ? () =>
    ps.call("character.meta", {
      character_name: example.exampleName,
      appearance_tags: example.exampleTags,
      ...(example.exampleCategory ? { category: example.exampleCategory } : {}),
    }) : null;
  if (!(await confirmLeaveProject("Start with Concept")) || !(await startNewProject(kind, "", fill))) {
    openGuide();
    return;
  }
  if (startScreen) window.psFrames.focusScreenInput(startScreen, "char-appearance");
}

function openGuide() {
  const ov = $("guide-overlay");
  if (!ov) return;
  const ol = $("guide-steps");
  const kinds = typeof shellKinds === "function" ? shellKinds() : [];
  const activeKind = uiState.kind || kinds[0]?.id || "";
  const isProp = activeKind === "prop";
  const guideKind = activeKind || "empty";
  const startBtn = $("btn-guide-start");
  if (startBtn) startBtn.textContent = kinds.length ? "Start with Concept" : "Open Plugins";
  if (guideExampleKind !== guideKind) {
    selectGuideExample(null);
    guideExampleKind = guideKind;
  }
  if (ol && ol.dataset.kind !== guideKind) {
    GuideModels.close();
    ol.replaceChildren();
    ol.dataset.kind = guideKind;
    (isProp ? GUIDE_STEPS_PROP : GUIDE_STEPS).forEach(([name, text], i) => {
      const li = document.createElement("li");
      li.className = "guide-step stage-card";
      const heading = document.createElement("h3");
      heading.className = "guide-step-name";
      heading.textContent = `${i + 1}. ${name}`;
      const caption = document.createElement("p");
      caption.className = "guide-step-text";
      caption.textContent = text;
      let visual;
      if (i === 0) {
        visual = document.createElement("img");
        visual.className = "guide-art";
        visual.src = `/static/vendor/guide/${isProp ? "chest-concept" : "warrior-cleaned-concept"}.png`;
        visual.alt = isProp
          ? "Treasure chest concept generated in Polysprite"
          : "Warrior concept generated in Polysprite";
        visual.width = 128;
        visual.height = 128;
      } else {
        const model = isProp ? (i === 1 ? "tank" : "chest") : (i === 1 ? "frog" : "courier");
        const fallbackName = isProp
          ? (i === 1 ? "tank-model" : "chest-parts")
          : (i === 1 ? "frog-model" : "courier-rig");
        const label = isProp
          ? (i === 1 ? "Generated tank model, textured and in wireframe" : "Generated treasure chest with an animated hinged lid")
          : (i === 1 ? "Generated frog model, textured and in wireframe" : "Generated courier model with its animated skeleton");
        visual = document.createElement("div");
        visual.className = "guide-art guide-model";
        visual.dataset.guideModel = model;
        visual.setAttribute("role", "img");
        visual.setAttribute("aria-label", label);
        const fallback = document.createElement("img");
        fallback.src = `/static/vendor/guide/${fallbackName}.png`;
        fallback.alt = "";
        visual.append(fallback);
      }
      li.append(heading, visual, caption);
      ol.append(li);
    });
  }
  ov.hidden = false;
  GuideModels.open(ov);
  $("btn-guide-close")?.focus();
}

function closeGuide() {
  GuideModels.close();
  const ov = $("guide-overlay");
  if (ov) ov.hidden = true;
  try {
    localStorage.setItem("polysprite.guideSeen", "1");
  } catch (_) {}
}

function initGuide() {
  if (!$("guide-overlay")) return;
  $("btn-open-guide").onclick = openGuide;
  $("btn-guide-close").onclick = closeGuide;
  $("btn-guide-start").onclick = startGuideConcept;
  document.querySelector(".guide-examples")?.addEventListener("click", (e) => {
    const button = e.target.closest("[data-example-tags]");
    if (button) selectGuideExample(button);
  });
  $("guide-overlay").addEventListener("click", (e) => {
    if (e.target === $("guide-overlay")) closeGuide();
  });
  const onGuideEsc = (e) => {
    const ov = $("guide-overlay");
    if (e.key === "Escape" && ov && !ov.hidden) {
      e.preventDefault();
      e.stopPropagation();
      closeGuide();
      return true;
    }
  };
  if (window.psKeyDispatch) window.psKeyDispatch.register("guide-esc", onGuideEsc, { phase: "capture", priority: 78 });
  else document.addEventListener("keydown", onGuideEsc);
  let seen = false;
  try {
    seen = localStorage.getItem("polysprite.guideSeen") === "1";
  } catch (_) {}
  // POLISH-B (first run): startFirstRunDialogs() opens it once the Models check is done (one dialog at a time)
  void seen;
}

// ==== ABOUT-LICENCES: About dialog; the component list is THIRD_PARTY_NOTICES.md from the engine ====
let aboutNoticesLoaded = false;

async function loadAboutNotices() {
  const pre = $("about-notices");
  if (!pre || aboutNoticesLoaded) return;
  try {
    const res = await fetch("/api/about/licenses", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    pre.innerHTML = renderSimpleMarkdown(await res.text()); // POLISH-B (B32): rendered, not raw
    aboutNoticesLoaded = true;
  } catch (err) {
    pre.textContent = `Could not load THIRD_PARTY_NOTICES.md from the engine (${err.message}). The file is in the Polysprite folder.`;
  }
}

function openAbout() {
  if (typeof openSettingsModal === "function") {
    openSettingsModal("about");
    return;
  }
  loadAboutNotices();
  loadAboutVersion();
}

// ==== POLISH-B (B32): a small Markdown renderer for the notices (headings, lists, links, tables,
// code, bold / italic; no external library). Everything is HTML-escaped first; links to web pages
// open outside the studio, links to files in the app folder open the licence folder. ====
function mdEscape(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function mdInline(text) {
  const codes = [];
  // BUGBASH-F10: \u0000 / \u0001 are the placeholder markers below: never taken from the input
  let s = mdEscape(String(text).replace(/[\u0000\u0001]/g, "")).replace(/`([^`]+)`/g, (_, c) => `\u0000${codes.push(c) - 1}\u0000`);
  // BUGBASH-F10: generated anchors are parked behind \u0001N\u0001 placeholders, so the bare-URL
  // autolink and bold/italic only ever run on text segments, never inside a generated attribute.
  const links = [];
  const keep = (html) => `\u0001${links.push(html) - 1}\u0001`;
  const fmt = (t) => t.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
  s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, href) => {
    const web = /^https?:\/\//i.test(href);
    return keep(web
      ? `<a href="${href}" target="_blank" rel="noopener noreferrer">${fmt(label)}</a>`
      : `<a href="#" class="md-file-link" data-md-file="${href}" title="${href} (in the Polysprite folder)">${fmt(label)}</a>`);
  });
  s = s.replace(/(^|[\s(;])(https?:\/\/[^\s<)\u0001]+[^\s<).,;:\u0001])/g, (_, pre, url) => `${pre}${keep(`<a href="${url}" target="_blank" rel="noopener noreferrer">${url}</a>`)}`);
  s = fmt(s).replace(/\u0001(\d+)\u0001/g, (_, i) => links[Number(i)]);
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[Number(i)]}</code>`);
}

function renderSimpleMarkdown(md) {
  const lines = String(md || "").replace(/\r\n?/g, "\n").split("\n");
  const out = [];
  let para = [];
  let list = null; // {tag, items: [text]}
  const flushPara = () => {
    if (para.length) out.push(`<p>${mdInline(para.join(" "))}</p>`);
    para = [];
  };
  const flushList = () => {
    if (list) out.push(`<${list.tag}>${list.items.map((t) => `<li>${mdInline(t)}</li>`).join("")}</${list.tag}>`);
    list = null;
  };
  const cells = (row) => row.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (/^\s*```/.test(line)) {
      flushPara();
      flushList();
      const code = [];
      for (i += 1; i < lines.length && !/^\s*```/.test(lines[i]); i++) code.push(lines[i]);
      out.push(`<pre class="md-code">${mdEscape(code.join("\n"))}</pre>`);
      continue;
    }
    const h = /^(#{1,6})\s+(.*)$/.exec(line);
    if (h) {
      flushPara();
      flushList();
      const lvl = Math.min(6, h[1].length + 2); // # -> h3: the dialog already has its h2
      out.push(`<h${lvl}>${mdInline(h[2])}</h${lvl}>`);
      continue;
    }
    if (/^\s*\|.*\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
      flushPara();
      flushList();
      const head = cells(line);
      const rows = [];
      for (i += 2; i < lines.length && /^\s*\|/.test(lines[i]); i++) rows.push(cells(lines[i]));
      i -= 1;
      out.push(
        `<div class="md-table-wrap"><table class="md-table"><thead><tr>${head.map((c) => `<th>${mdInline(c)}</th>`).join("")}</tr></thead>` +
          `<tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${mdInline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`
      );
      continue;
    }
    if (/^\s*(---+|\*\*\*+)\s*$/.test(line)) {
      flushPara();
      flushList();
      out.push("<hr>");
      continue;
    }
    const li = /^\s*([-*+]|\d+[.)])\s+(.*)$/.exec(line);
    if (li) {
      flushPara();
      const tag = /\d/.test(li[1]) ? "ol" : "ul";
      if (!list || list.tag !== tag) {
        flushList();
        list = { tag, items: [] };
      }
      list.items.push(li[2]);
      continue;
    }
    if (!line.trim()) {
      flushPara();
      flushList();
      continue;
    }
    if (list && /^\s{2,}\S/.test(line)) {
      list.items[list.items.length - 1] += " " + line.trim(); // a wrapped list item
      continue;
    }
    flushList();
    para.push(line.trim());
  }
  flushPara();
  flushList();
  return out.join("\n");
}

let aboutVersionLoaded = false;
async function loadAboutVersion() {
  const el = $("about-version");
  if (!el || aboutVersionLoaded) return;
  try {
    const res = await fetch("/api/health", { cache: "no-store" });
    const h = await res.json();
    if (h && h.version) {
      el.textContent = `Version ${h.version}`;
      aboutVersionLoaded = true;
    }
  } catch (_) {}
}

function initAboutExtras() {
  $("btn-about-licfolder")?.addEventListener("click", () => openAppFolder("licenses"));
  $("settings-pane-about")?.addEventListener("click", async (e) => {
    const fileLink = e.target instanceof Element ? e.target.closest("a.md-file-link") : null;
    if (fileLink) {
      e.preventDefault();
      const f = fileLink.dataset.mdFile || "";
      const m = /^LICENSES\/([^/]+)$/.exec(f);
      openAppFolder("licenses", m ? m[1] : null);
      return;
    }
    const webLink = e.target instanceof Element ? e.target.closest('a[href^="https://"], a[href^="http://"]') : null;
    if (!webLink) return;
    e.preventDefault();
    const url = webLink.href;
    try {
      const res = await fetch("/api/open-url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
    } catch (_) {
      window.open(url, "_blank", "noopener,noreferrer");
    }
  });
}
// ==== /POLISH-B ====

function initAbout() {
  initAboutExtras(); // POLISH-B (B32)
  $("btn-guide-about")?.addEventListener("click", () => {
    closeGuide();
    openAbout();
  });
}
// ==== /ABOUT-LICENCES ====

