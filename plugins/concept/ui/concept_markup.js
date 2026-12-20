/* The Concept panel from app/ui/index.html. */
document.getElementById("app").insertAdjacentHTML("beforeend", `
    <div id="panel-concept" class="studio-split xs-screen" data-mode-panel="concept">
      <aside class="sidebar">
        <!-- Character Identity Card -->
        <section class="stage-card" id="card-identity">
          <div class="stage-head">
            <h2 class="stage-title"><span class="step-num">1</span> <span class="char-only">Character Identity</span><span class="prop-only">Object</span></h2>
          </div>

          <div class="grid2">
            <label class="field">
              <span class="char-only">Character Name</span><span class="prop-only">Object Name</span>
              <input id="char-name" type="text" placeholder="e.g. Neko Mira" />
            </label>
            <label class="field char-only" title="Character silhouette tag. Pick None for objects, vehicles, or creatures.">
              Body Type
              <select id="char-gender">
                <option value="1girl">Female</option>
                <option value="1boy">Male</option>
                <option value="1other" selected>Neutral / Other</option>
                <option value="none">None (object / creature)</option>
              </select>
            </label>
            <label class="field prop-only" title="Sets the default view, size, front direction and triangle budget">
              Category
              <select id="prop-category">
                <option value="vehicle">Vehicle</option>
                <option value="weapon">Weapon</option>
                <option value="item">Item</option>
                <option value="pickup">Pickup</option>
                <option value="furniture">Furniture</option>
                <option value="other" selected>Other</option>
              </select>
            </label>
          </div>

          <label class="field prop-only" title="Camera view added to the concept prompt. 3/4 gives the 3D model the most shape; side suits long items.">
            View
            <select id="prop-view">
              <option value="auto" selected>Auto (category default)</option>
              <option value="three_quarter">3/4 view</option>
              <option value="side">Side view</option>
              <option value="top_three_quarter">3/4 from above</option>
              <option value="front">Front view</option>
            </select>
          </label>

          <label class="field">
            Notes
            <input id="char-notes" type="text" placeholder="Optional character notes…" />
          </label>

        </section>

        <!-- Concept Generator Card -->
        <!-- ==== CONCEPT-UX ==== -->
        <section class="stage-card" id="card-concept-gen">
          <div class="stage-head">
            <h2 class="stage-title">
              <span class="step-num">2</span> Concept
            </h2>
            <button type="button" id="btn-gen-concept" class="stage-action primary">Generate</button>
          </div>

          <!-- PROP-SUBJECT: what to draw comes first; it also feeds the T-pose / Clean View -->
          <label class="field subject-field" title="Also used for the T-pose / Clean View">
            <span class="char-only">Appearance</span><span class="prop-only">What is it?</span>
            <textarea
              id="char-appearance"
              rows="2"
              placeholder="silver hair, cat ears, amber eyes, streetwear jacket"
            ></textarea>
            <span id="subject-nudge" class="subject-nudge" hidden></span>
          </label>
          <label class="field">
            Avoid / Exclude
            <textarea id="negative" rows="2" placeholder="hat, glasses"></textarea>
          </label>

          <div class="row-gap concept-style-toggles">
            <label class="check-row"><input type="checkbox" id="concept-use-pixel-lora" checked />Pixel Art</label>
            <label class="check-row" title="Generate directly with native RGBA transparency (uploaded opaque images get an automatic cutout)">
              <input type="checkbox" id="post-rembg" checked />
              Transparent background
            </label>
          </div>
          <div id="concept-gen-pixel-controls" class="concept-gen-pixel-controls" data-pixel-gen="concept"></div>
          <div id="concept-gen-sliders" class="concept-gen-sliders"></div>
          <div class="ppal-gen-wrap">
            <div class="tex-row">
              <span class="tex-row-label">Palette</span>
              <button type="button" id="concept-gen-palette-btn" class="ppal-btn" aria-haspopup="dialog" aria-expanded="false"></button>
            </div>
            <div class="tex-row" id="concept-gen-palette-fit-row" hidden>
              <span class="tex-row-label" title="How freely the generator reworks hues and shading to match the palette">Palette fit</span>
              <div id="concept-gen-palette-fit" class="tex-seg"></div>
            </div>
          </div>
          <label class="field">
            Style
            <select id="anima-lora"></select>
          </label>

          <label class="field" id="lora-strength-wrap" hidden>
            <span class="row-between">
              <span>Style Strength</span>
              <span id="lora-val" class="val-readout">1.00</span>
            </span>
            <input type="range" id="lora-strength" min="0" max="2" step="0.05" value="1" />
          </label>

          <div id="concept-style-ref-wrap" class="style-ref-block">
            <input type="file" id="file-style-ref" accept="image/*" hidden />
            <div class="tex-row" id="style-ref-empty-row">
              <span class="tex-row-label">Style ref</span>
              <span class="style-ref-pair">
                <button type="button" id="btn-style-ref-file" class="hud-btn" data-lock-busy title="Add an image file from disk (or drop one here)">
                  <svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-folder"></use></svg> File
                </button>
                <button type="button" id="btn-style-ref-concept" class="hud-btn" data-lock-busy title="Use the currently viewed concept as a style reference">
                  <svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-pick"></use></svg> Concept
                </button>
              </span>
            </div>
            <div id="style-ref-active-box" class="style-ref-active" hidden>
              <div class="row-between">
                <span class="tex-row-label">Style ref <span id="style-ref-count">(0/3)</span></span>
                <button type="button" id="btn-style-ref-clear" class="hud-btn style-ref-clear" data-lock-busy>Clear</button>
              </div>
              <div id="style-ref-strip" class="style-ref-strip"></div>
            </div>
          </div>

          ${xsShapeRow("concept-aspect", ["3:2", "4:3", "1:1", "3:4", "2:3"], "1:1")}
          ${xsMegapixelsRow("concept-megapixels", "concept-size")}
          ${xsSeedRow("concept", "seed")}
          <details id="concept-advanced" class="subbox">
            <summary>More</summary>
            <div class="tex-row" id="concept-palette-tag-row">
              <span class="tex-row-label">Color feel</span>
              <span class="tex-seg" id="concept-palette-tag" role="group" aria-label="Color feel"></span>
            </div>
            <div class="tex-row" id="style-ref-pull-row" hidden>
              <span class="tex-row-label">Style pull</span>
              <span class="tex-seg" id="style-ref-pull-seg" role="group" aria-label="Style pull">
                <button type="button" class="hud-btn" data-style-pull="-0.3" data-lock-busy>Soft</button>
                <button type="button" class="hud-btn active" data-style-pull="0" data-lock-busy>Normal</button>
                <button type="button" class="hud-btn" data-style-pull="0.4" data-lock-busy>Strong</button>
              </span>
            </div>
            <label class="field">
              Style Tags
              <textarea id="prompt" rows="3">simple background, full body</textarea>
            </label>
            ${xsAutoTagsRow("concept-auto-tags", "Auto tags", "Tags added automatically from your settings (background, pixel art, palette, style). Edit to override or clear.")}
            ${xsAutoTagsRow("concept-auto-avoid", "Auto avoid", "Tags added to Avoid for a transparent background. Edit to override or clear.")}
          </details>

        </section>
        <!-- ==== /CONCEPT-UX ==== -->
      </aside>

      <!-- the edit bar, the view with its tools, the results strip and the options row: shared-2d/extra_screens.js -->
      <main class="xs-main" id="xs-main-concept"></main>
      <!-- what the template places: the view's picture and per-tool options hosts -->
      <div class="xs-holder" hidden>
        <div id="concept-frame" class="concept-frame checkerboard xs-frame">
          <div id="concept-empty" class="empty-hint">
            <div class="first-run-card">
              <div class="first-run-mark" role="img" aria-label="Pip, the Polysprite mascot"></div>
              <div class="first-run-title">No concept yet</div>
              <div class="first-run-text">Generate a concept or drop a PNG.</div>
              <button type="button" class="small" data-open-guide>? Getting started &amp; example prompts</button>
            </div>
          </div>
          <img id="concept-img" alt="Concept preview" hidden />
          <div id="concept-live-overlay" class="concept-live-overlay" hidden>
            <img id="concept-live-img" alt="Live concept preview" hidden />
            <div id="concept-live-wait" class="empty-hint">Starting…</div>
          </div>
        </div>
        <div id="concept-paint-host" class="cutout-bar-host paint-bar-host" hidden></div>
        <div id="concept-cutout-host" class="cutout-bar-host" hidden></div>
        <div id="concept-inpaint-host" class="cutout-bar-host" hidden></div>
        <div id="concept-style-host" class="cutout-bar-host" hidden></div>
        <div id="concept-palette-host" class="cutout-bar-host" hidden></div>
        <div id="concept-outline-host" class="cutout-bar-host" hidden></div>
        <input type="file" id="file-concept" accept="image/*" hidden />
      </div>
    </div>
`);
