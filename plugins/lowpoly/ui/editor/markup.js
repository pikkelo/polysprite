document.getElementById("app").innerHTML = `
    <div id="panel-3d" class="studio-3d-layout deck-expanded">
      <!-- Left Sidebar: Controls for Active Outfit -->
      <aside class="sidebar">
        <!-- Card 1: Outfit & T-Pose -->
        <section class="stage-card" id="card-step-tpose" data-step="tpose">
          <div class="stage-head">
            <h2 class="stage-title"><span class="step-num">1</span> <span class="char-only">Outfit &amp; T-Pose</span><span class="prop-only">View</span></h2>
            <button type="button" id="btn-gen-tpose" class="stage-action primary" data-lock-busy>Generate</button>
            <button type="button" id="btn-cancel-tpose" class="stage-action danger" hidden title="Cancel generation">Cancel</button>
          </div>
          <div id="step-status-tpose" class="step-status" aria-live="polite"></div>

          <div id="cloth-swap-fields" class="subbox" hidden>
            <label class="field">
              Name
              <input type="text" id="swap-outfit-name" placeholder="e.g. Winter, Armored" />
            </label>
            <div class="row-between outfit-type-row">
              <span id="outfit-type-label" class="pane-label">Mode</span>
              <div class="btn-row" role="group" aria-labelledby="outfit-type-label">
                <button type="button" id="outfit-kind-full" class="small active" data-outfit-kind="full" aria-pressed="true" data-lock-busy>Variant</button>
                <button type="button" id="outfit-kind-garment" class="small" data-outfit-kind="garment" aria-pressed="false" data-lock-busy>Garment</button>
              </div>
            </div>
            <div id="outfit-source-row" class="row-between outfit-type-row">
              <span id="outfit-source-label" class="pane-label">From</span>
              <div class="btn-row" role="group" aria-labelledby="outfit-source-label">
                <button type="button" id="outfit-source-swap" class="small active" data-tpose-mode="cloth_swap" aria-pressed="true" data-lock-busy>Base</button>
                <button type="button" id="outfit-source-concept" class="small" data-tpose-mode="from_concept" aria-pressed="false" data-lock-busy>Concept</button>
              </div>
            </div>
            <div id="outfit-concept-wrap" class="field" hidden>
              <span>Concept</span>
              <div id="outfit-concept-picker" class="outfit-concept-picker" role="listbox" aria-label="Source concept"></div>
            </div>
            <div id="swap-prompt-fields">
            <label class="field">
              Outfit Clothes
              <input type="text" id="swap-outfit-prompt" placeholder="long jeans, closed winter sweater, boots" />
            </label>
            <label class="field">
              Remove Old Clothes (e.g. jacket, hat, shorts)
              <input
                type="text"
                id="swap-outfit-negative"
                placeholder="Replaced items to remove: jacket, tanktop, hat, shorts..."
              />
            </label>
            </div>
            <div id="garment-inpaint-box" class="garment-inpaint-box" hidden>
              <span id="garment-base-empty" class="mono-dim">Generate or upload Default Outfit T-pose first.</span>
              <button type="button" id="btn-open-garment-inpaint" class="small primary" data-lock-busy disabled title="Open full-viewport Garment Inpaint Studio to paint mask and preview garment">Paint Garment Mask…</button>
            </div>
          </div>

          <!-- UX-SWEEP-B (#9): style toggles + extra style + transparency up front -->
          <div class="grid2 tpose-style-toggles">
            <label class="check-row" title="Generate a front T-pose">
              <input type="checkbox" id="ref-use-tpose-lora" checked />
              <span class="char-only">T-Pose</span><span class="prop-only">3D View</span>
            </label>
            <label class="check-row" title="Use pixel-art styling">
              <input type="checkbox" id="ref-use-pixel-lora" />
              Pixel Art
            </label>
          </div>
          <div class="pixel-style-field" id="ref-pixel-style-wrap" hidden>
            <label class="field">
              <span class="row-between pixel-style-ends">
                <span>Game asset</span>
                <span>Illustration</span>
              </span>
              <input type="range" id="ref-style-x" min="-${PIXEL_STYLE_MAX}" max="${PIXEL_STYLE_MAX}" step="0.5" value="0" aria-label="Pixel style: Game asset to Illustration" />
            </label>
            <label class="field">
              <span class="row-between pixel-style-ends">
                <span>Simplified</span>
                <span>Layered</span>
              </span>
              <input type="range" id="ref-style-y" min="-${PIXEL_STYLE_MAX}" max="${PIXEL_STYLE_MAX}" step="0.5" value="0" aria-label="Pixel shading: Simplified to Layered" />
            </label>
          </div>
          <label class="field" id="ref-extra-lora-wrap">
            Extra Style
            <select id="ref-lora"></select>
          </label>
          <label class="field" id="ref-extra-lora-strength-wrap" hidden>
            <span class="row-between">
              <span>Extra Style Strength</span>
              <span id="ref-extra-lora-val" class="val-readout">1.00</span>
            </span>
            <input type="range" id="ref-extra-lora-strength" min="0" max="2" step="0.05" value="1" />
          </label>
          ${xsShapeRow("ref-aspect", ["3:2", "4:3", "1:1", "3:4", "2:3"], "1:1")}
          ${xsMegapixelsRow("tpose-megapixels", "tpose-size")}
          ${xsSeedRow("tpose", "ref-seed")}
          <div id="tpose-build" hidden></div>

          <details class="subbox">
            <summary><span class="char-only">T-Pose Prompt</span><span class="prop-only">Clean View Prompt</span></summary>
            <label class="field">
              <span class="char-only">T-Pose Prompt</span><span class="prop-only">Clean View Prompt</span>
              <textarea id="ref-prompt" rows="2"></textarea>
            </label>

            <div class="chip-row char-only">
              <button type="button" class="chip" data-ref-swap="t pose|standing a-pose">T-Pose &harr; A-Pose</button>
              <button type="button" class="chip" data-ref-chip="3d render, clay render">+ 3D Clay</button>
              <button type="button" class="chip" data-ref-chip="feet apart">+ Feet Apart</button>
            </div>

            <label class="field">
              Avoid / Exclude
              <textarea id="ref-negative" rows="2"></textarea>
            </label>
          </details>

          <details id="tpose-advanced" class="subbox">
            <summary>Advanced</summary>
            ${xsAutoTagsRow("tpose-auto-tags", "Auto tags", "Tags added automatically from your settings (background, pixel art, style). Edit to override or clear.")}
            ${xsAutoTagsRow("tpose-auto-avoid", "Auto avoid", "Tags added to Avoid for a transparent background. Edit to override or clear.")}
            <div id="swap-advanced-wrap" hidden>
              <label class="field" id="swap-lora-strength-wrap">
                <span class="row-between">
                  <span>T-Pose Strength</span>
                  <span id="swap-lora-val" class="val-readout">1.00</span>
                </span>
                <input type="range" id="swap-lora-strength" min="0" max="2" step="0.05" value="1" />
              </label>
              <label class="check-row">
                <input type="checkbox" id="ref-lock-seed" checked />
                Lock seed to Default Outfit T-Pose
              </label>
            </div>

            <details id="tpose-reference" class="subbox">
              <summary>Reference</summary>
            <div id="ref-source-row" class="row-between" style="margin-top: 6px;">
              <label class="field" style="flex: 1">
                Reference Source
                <select id="ref-source">
                  <option value="concept" selected>Concept</option>
                  <option value="custom">Uploaded Ref PNG</option>
                </select>
              </label>
              <div style="align-self: flex-end">
                <button type="button" id="btn-upload-ref" class="small" data-lock-busy>Upload Ref</button>
              </div>
            </div>
            <input type="file" id="file-ref" accept="image/*" hidden />

              <div class="grid2">
                <label class="field">
                  Strength
                  <input type="number" id="ref-strength" value="1.0" min="0" max="2" step="0.05" />
                </label>
                <label class="field">
                  Reference MP
                  <input type="number" id="ref-megapixels" value="0.25" min="0.15" max="1.5" step="0.05" />
                </label>
              </div>
            </details>
          </details>
          <div class="tpose-btn-row">
            <button type="button" id="btn-upload-tpose" class="small" data-lock-busy title="Upload a PNG directly as this outfit's T-pose / Clean View">Upload PNG</button>
            <input type="file" id="file-tpose" accept="image/*" hidden />
            <button type="button" id="btn-edit-tpose" class="small" hidden data-lock-busy>Edit</button>
            <button type="button" id="btn-clear-tpose" class="small" hidden data-lock-busy title="Remove the generated T-pose / Clean View so Generate 3D Mesh uses the Concept">Clear</button>
          </div>
        </section>

        <!-- Card 2: 3D Mesh -->
        <section class="stage-card" id="card-step-mesh" data-step="mesh">
          <div class="stage-head">
            <h2 class="stage-title"><span class="step-num">2</span> 3D Mesh</h2>
            <button type="button" id="btn-gen-mesh" class="stage-action primary" data-lock-busy title="Build a 3D mesh from this outfit's T-pose (or the concept), then reduce it to Target Triangles">Generate</button>
          </div>
          <div id="step-status-mesh" class="step-status" aria-live="polite"></div>

          <label class="field">
            <span class="row-between">
              <span>Target Triangles</span>
              <span id="faces-val" class="val-readout">3,000</span>
            </span>
            <input type="range" id="faces-slider" min="300" max="10000" step="100" value="3000" />
          </label>
          <label class="tex-row char-only" title="Character height in metres. New meshes are fitted to it; Fit to Height under Fix Shape re-fits the existing mesh.">
            <span class="tex-row-label">Height (m)</span>
            <input type="number" id="mesh-height" value="1.80" min="0.2" max="20" step="0.05" />
          </label>
          <div class="mono-dim step-note tri-scale-hint prop-only" id="prop-tri-hint">Props need few triangles: crate 200–500 · pickup 100–600 · tank 1,500–3,000</div>

          ${xsSeedRow("mesh", "mesh-seed")}

          <label class="field" id="mesh-shape-model-wrap" style="margin-bottom: 6px;" title="3D shape generator backend (Hunyuan3D)">
            Shape Model
            <select id="mesh-shape-model" data-lock-busy>
              <option value="hy3d">Hunyuan3D-2mini Turbo</option>
            </select>
          </label>



          <div class="subbox prop-only prop-front-size" id="prop-front-size">
            <div class="row-between">
              <span class="pane-label" title="Engines expect a consistent forward: the prop's front faces +Z, it stands on Y = 0 and is centred">Front &amp; Size</span>
              <span id="prop-dims-readout" class="mono-dim">No mesh yet</span>
            </div>
            <div class="btn-row prop-turn-row">
              <button type="button" id="btn-prop-turn-left" class="small" data-lock-busy disabled title="Turn the object 90° to the left: use it when the front points sideways">&#8634; Turn 90°</button>
              <button type="button" id="btn-prop-turn-right" class="small" data-lock-busy disabled title="Turn the object 90° to the right">Turn 90° &#8635;</button>
              <button type="button" id="btn-prop-flip" class="small" data-lock-busy disabled title="Turn the object 180°: use it when the back is facing front">Flip Front</button>
            </div>
            <div class="grid2">
              <label class="field" title="Which dimension the size sets: Length = front to back (Z), Width = side to side (X), Height = ground to top (Y)">
                Size By
                <select id="prop-size-dim">
                  <option value="length">Length</option>
                  <option value="width">Width</option>
                  <option value="height">Height</option>
                </select>
              </label>
              <label class="field" title="Type a size and press Enter (or click away) to resize immediately">
                Metres
                <input type="number" id="prop-size-m" value="1.0" min="0.01" max="1000" step="0.05" />
              </label>
            </div>
            <div class="btn-row">
              <select id="prop-size-preset" data-lock-busy title="Real-world size presets"><!-- BUGBASH-F6 -->
                <option value="">Size preset…</option>
              </select>
            </div>
            <div class="scale-ref-row">
              <button type="button" id="btn-banana-scale" class="tiny banana-scale-btn" aria-pressed="false" title="Banana for scale (20 cm): hover the 3D view to measure, click to pin/unpin, Esc to hide">
                <svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-banana"/></svg>
                <span>20 cm</span>
              </button>
              <button type="button" id="btn-human-scale" class="tiny human-scale-btn" aria-pressed="false" title="Human for scale (1.70 m): hover the 3D view to measure, click to pin/unpin, Esc to hide">
                <svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-human"/></svg>
                <span>1.7 m</span>
              </button>
              <button type="button" id="btn-ruler-scale" class="tiny ruler-scale-btn" aria-pressed="false" title="3D Ruler: click two points on the mesh or floor to measure distance (hold Shift to lock an axis), Esc to hide">
                <svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-ruler"/></svg>
                <span>Ruler</span>
              </button>
            </div>
          </div>

          <details class="subbox">
            <summary>Fix Shape &amp; Mesh Options</summary>
            <label class="field">
              3D Shape Input
              <select id="mesh-source">
                <option value="auto" selected>Auto (T-Pose if ready, else Concept)</option>
                <option value="tpose">Active Outfit T-Pose</option>
                <option value="concept">2D Concept</option>
              </select>
            </label>
            <div class="grid2" style="gap: 6px;">
              <button type="button" id="btn-knife" class="small" style="width: 100%" data-lock-busy disabled title="Cut tool (K): draw lines in the 3D view to separate parts that touch, like hair fused to arms">Cut Tool (K)</button>
              <button type="button" id="btn-knife-reset" class="small" style="width: 100%" data-lock-busy disabled title="Rebuild the mesh without any cuts">Remove All Cuts</button>
              <button type="button" id="btn-remesh-solid" class="small" style="width: 100%; grid-column: span 2" data-lock-busy disabled title="Build a solid SDF volume to enable Cut (K)">Make Solid</button>
              <button type="button" id="btn-redecimate" class="small" style="width: 100%; grid-column: span 2" data-lock-busy disabled title="Rebuild the low-poly mesh at the current Target Triangles (keeps cuts and paint)">Rebuild at Tri Count</button>
              <button type="button" id="btn-align-mesh" class="small char-only" style="width: 100%; grid-column: span 2" data-lock-busy disabled title="Re-fit the mesh to the character height above and stand it on the floor. Drops the rig: re-run Auto-Rig afterwards.">Fit to Height</button>
            </div>
            <label class="check-row">
              <input type="checkbox" id="import-decimate" checked />
              Decimate imported GLB
            </label>
            <input type="file" id="file-mesh" accept=".glb" hidden />
          </details>
          <div class="btn-row">
            <button type="button" id="btn-import-mesh" class="small" data-lock-busy title="Use your own .glb instead of generating one">Import .GLB</button>
          </div>
        </section>

        <!-- Card 3: Texture -->
        <section class="stage-card tex-card" id="card-step-texture" data-step="texture">
          <div class="stage-head">
            <h2 class="stage-title"><span class="step-num">3</span> Texture</h2>
            <button type="button" id="btn-paint-bake" class="stage-action primary" data-lock-busy title="Paints 6 views of the mesh and projects them onto it as a UV texture">Generate</button>
          </div>
          <div id="step-status-texture" class="step-status" aria-live="polite"></div>

          <!-- TEXTURE-VIEWS: the 6 painted/refined views; click a painted thumbnail for the large comparison -->
          <details id="views-box" class="subbox views-box" open>
            <summary>
              <span class="views-head">
                <span>Views</span>
                <span id="views-src-seg" class="wiggle-mode-seg views-src-seg" role="group" aria-label="Painted or refined" hidden>
                  <button type="button" class="hud-btn" data-views-src="painted">Raw</button>
                  <button type="button" class="hud-btn" data-views-src="refined">Refined</button>
                </span>
              </span>
            </summary>
            <div id="views-grid" class="views-grid"></div>
          </details>

          <div class="tex-row">
            <span class="tex-row-label">Reference</span>
            <span id="paint-source" class="wiggle-mode-seg" role="group" aria-label="Reference">
              <button type="button" class="hud-btn" value="tpose">T-Pose</button>
              <button type="button" class="hud-btn" value="concept">Concept</button>
            </span>
          </div>
          <div class="tex-row" id="paint-quality-wrap">
            <span class="tex-row-label">Quality</span>
            <span id="paint-quality-seg" class="wiggle-mode-seg" role="group" aria-label="Paint quality">
              <button type="button" class="hud-btn" data-paint-quality="fast" title="Fewer steps for a quicker, rougher preview">Fast</button>
              <button type="button" class="hud-btn active" data-paint-quality="standard" title="More steps for finer detail, takes a little longer">Standard</button>
            </span>
          </div>
          <label class="tex-row" id="paint-resolution-wrap">
            <span class="tex-row-label">Paint size</span>
            <select id="paint-resolution" title="Size of each painted view. Larger views can show more detail and take longer to paint.">
              <option value="512">512 px</option>
              <option value="768">768 px</option>
              <option value="1024" selected>1024 px</option>
            </select>
          </label>
          <div class="tex-row">
            <span class="tex-row-label">Palette</span>
            <button type="button" id="tex-gen-palette-btn" class="ppal-btn" aria-haspopup="dialog" aria-expanded="false"></button>
          </div>
          ${xsSeedRow("paint", "paint-seed")}

          <details id="tex-more" class="subbox tex-card">
            <summary>More</summary>
            <!-- Only once Hunyuan3D-2 Paint is downloaded (Models & Storage › Texture › Optional) -->
            <label class="tex-row" id="paint-backend-wrap" hidden>
              <span class="tex-row-label">Painter</span>
              <select id="paint-backend">
                <option value="anima_mvpaint">Anima MV-Paint</option>
              </select>
            </label>
            <label class="tex-row check-row" title="Paint on the detailed shape instead of the simplified shape the texture lands on. Off keeps outlines lined up with the low-poly mesh.">
              <input type="checkbox" id="tex-paint-lowpoly" />
              Paint on the high-poly shape
            </label>
            <label class="tex-row check-row" id="paint-pixel-lora-wrap" title="Paint the views in a pixel-art style">
              <input type="checkbox" id="tex-paint-pixel-lora" />
              Pixel Art
            </label>
            <label class="tex-row check-row" id="paint-strict-palette-wrap" title="Lock painted and refined views to exact palette colors. Off keeps finer detail while following the concept's colors.">
              <input type="checkbox" id="tex-strict-palette" />
              Strict palette
            </label>
            <label class="tex-row" id="paint-lora-wrap">
              <span class="tex-row-label">Style</span>
              <select id="tex-paint-lora"></select>
            </label>
            <label class="field" id="paint-lora-strength-wrap" hidden>
              <span class="row-between">
                <span>Style Strength</span>
                <span id="paint-lora-val" class="val-readout">1.00</span>
              </span>
              <input type="range" id="tex-paint-lora-strength" min="0" max="2" step="0.05" value="1" />
            </label>
          </details>

        </section>

        <!-- Card 4: Tune (texture_shading.js + Refine): refine views, atlas size, palette swap & material shading -->
        <section class="stage-card tex-card" id="card-colors" data-step="colors">
          <div class="stage-head">
            <h2 class="stage-title"><span class="step-num">4</span> Tune</h2>
            <button type="button" id="btn-refine-texture" class="stage-action" data-lock-busy disabled title="Repaint the painted views with these settings, then bake them onto the mesh">Refine</button>
          </div>
          <label class="field">
            <span class="row-between">
              <span title="0.1 keeps the painted views, 0.9 repaints almost everything">Strength</span>
              <span class="row-gap">
                <button type="button" class="hud-btn slider-reset" id="btn-reset-refine-denoise" data-slider-reset="refine-denoise" title="Reset to default (0.22)" aria-label="Reset Strength to default" disabled>
                  <svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-revert"></use></svg>
                </button>
                <span id="refine-denoise-val" class="val-readout">0.22</span>
              </span>
            </span>
            <input type="range" id="refine-denoise" min="0.10" max="0.90" step="0.01" value="0.22" />
          </label>
          <span class="xs-holder" hidden>
            <select id="refine-scope">
              <option value="front" selected>Front</option>
              <option value="all">All</option>
            </select>
          </span>
          <div class="tex-row">
            <span class="tex-row-label">Views</span>
            <span class="xs-seg" data-xs-seg="refine-scope"></span>
          </div>
          <div class="tex-row">
            <span class="tex-row-label">Size</span>
            <span class="tex-seg" id="tsh-size" data-n="6" role="group" aria-label="Texture size"></span>
          </div>
          <div class="tex-row">
            <span class="tex-row-label">Palette swap</span>
            <button type="button" id="tsh-palette-btn" class="ppal-btn" aria-haspopup="dialog" aria-expanded="false"></button>
          </div>
          <div class="tex-row" id="tsh-swap-preview-row" hidden>
            <span class="tex-row-label"></span>
            <button type="button" id="tsh-swap-preview" class="small" hidden title="Preview the 6-view diffusion palette swap before applying">Preview</button>
          </div>
          <div class="tex-row">
            <span class="tex-row-label">Outline</span>
            <span class="tex-seg" id="tsh-outline" role="group" aria-label="3D outline"></span>
          </div>
          <div class="tex-row" id="tsh-outline-more" hidden>
            <span class="tex-row-label">Thickness</span>
            <span class="tex-row-ctl">
              <span class="tex-seg" id="tsh-outline-width" role="group" aria-label="Outline thickness"></span>
              <input type="color" id="tsh-outline-color" value="#141013" aria-label="Outline color" hidden />
            </span>
          </div>
          <div class="tex-row" id="tsh-dither-row" hidden>
            <span class="tex-row-label">Dither</span>
            <span class="tex-seg" id="tsh-dither" role="group" aria-label="Dither"></span>
          </div>
          <div id="tsh-shading" class="tsh" hidden>
            <div class="tsh-sec">Shading</div>
            <div id="tsh-mats" class="tsh-mats" role="list" aria-label="Materials"></div>
            <div class="tsh-sl2">
              <label class="tsh-sl">
                <span class="tsh-sl-top"><span>Brightness</span><b id="tsh-bright-v">0</b></span>
                <input type="range" id="tsh-bright" min="-4" max="4" step="1" value="0" />
              </label>
              <label class="tsh-sl">
                <span class="tsh-sl-top"><span>Contrast</span><b id="tsh-contrast-v">0</b></span>
                <input type="range" id="tsh-contrast" min="-4" max="4" step="1" value="0" />
              </label>
            </div>
          </div>
          <details id="tsh-more" class="subbox">
            <summary>More</summary>
            <label class="check-row" title="Refines each view up close and repaints less along the shape's outlines, so edges stay where the paint put them">
              <input type="checkbox" id="refine-edge-hold" checked />
              Keep outlines on the edges
            </label>
            <label class="check-row" title="Keep the outfit's palette (or Palette swap) during Refine">
              <input type="checkbox" id="refine-use-palette" checked />
              Keep palette colors
            </label>
            <label class="tex-row">
              <span class="tex-row-label">Style</span>
              <select id="refine-lora"></select>
            </label>
            <label class="field" id="refine-lora-strength-wrap" hidden>
              <span class="row-between">
                <span>Style Strength</span>
                <span id="refine-lora-val" class="val-readout">1.00</span>
              </span>
              <input type="range" id="refine-lora-strength" min="0" max="2" step="0.05" value="1" />
            </label>
            <label class="field">
              <span class="row-between">
                <span>Prompt</span>
                <span id="btn-autofill-refine" class="inline-action">auto-fill</span>
              </span>
              <textarea id="refine-prompt" rows="2"></textarea>
            </label>
            <div class="field" id="refine-cnet-wrap" style="display: flex; flex-direction: column; gap: 3px;" title="Keeps the repaint on the mesh's shape using its depth">
              <span class="row-between">
                <label class="check-row" style="margin: 0;">
                  <input type="checkbox" id="refine-use-depth" checked />
                  <span>Depth guide</span>
                </label>
                <span class="row-gap">
                  <button type="button" class="hud-btn slider-reset" id="btn-reset-refine-cnet" data-slider-reset="refine-cnet-strength" title="Reset to default (0.22)" aria-label="Reset Depth guide to default" disabled>
                    <svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-revert"></use></svg>
                  </button>
                  <span id="refine-cnet-val" class="val-readout">0.22</span>
                </span>
              </span>
              <input type="range" id="refine-cnet-strength" min="0.00" max="1.00" step="0.01" value="0.22" aria-label="Depth guide strength" />
            </div>
            ${xsSeedRow("refine", "refine-seed")}
          </details>
          <div id="refine-clear-row" class="tpose-btn-row" hidden>
            <button type="button" id="btn-clear-refine" class="small" data-lock-busy title="Remove refined views and rebake from the original painted views">Clear Refine</button>
          </div>
        </section>

        <!-- Card 5: Rig -->
        <section class="stage-card char-only" id="card-step-rig" data-step="rig">
          <div class="stage-head">
            <h2 class="stage-title"><span class="step-num">5</span> Rig</h2>
            <button type="button" id="btn-rig-mesh" class="stage-action primary" data-lock-busy disabled>Auto-Rig</button>
          </div>
          <div id="step-status-rig" class="step-status" aria-live="polite"></div>
          <div id="rig-base-stale" class="step-status warn" hidden>
            <span>Base skeleton updated</span>
            <button type="button" id="btn-rig-reapply-base" class="tiny primary" data-lock-busy>Re-apply</button>
          </div>
          <div id="rig-skel-row" class="row-between" hidden>
            <span id="rig-skel-label" class="pane-label">Skeleton</span>
            <div class="btn-row" role="group" aria-labelledby="rig-skel-label">
              <button type="button" id="rig-skel-base" class="small" data-skel-mode="base" aria-pressed="false" data-lock-busy>Match Base</button>
              <button type="button" id="rig-skel-own" class="small active" data-skel-mode="own" aria-pressed="true" data-lock-busy>Own Rig</button>
            </div>
          </div>
          <div id="rig-type-row" class="row-between">
            <span id="rig-type-label" class="pane-label">Rig type</span>
            <div class="btn-row" role="group" aria-labelledby="rig-type-label">
              <button type="button" id="rig-type-humanoid" class="small active" aria-pressed="true" data-lock-busy>Humanoid</button>
              <button type="button" id="rig-type-free" class="small" aria-pressed="false" data-lock-busy>Free rig</button>
            </div>
          </div>
          <details id="rig-base-more" class="subbox" hidden>
            <summary>More</summary>
            <div class="row-between">
              <span id="rig-weights-label" class="pane-label">Weights</span>
              <div class="btn-row" role="group" aria-labelledby="rig-weights-label">
                <button type="button" id="rig-weight-transfer" class="small active" data-weight-method="transfer" aria-pressed="true" data-lock-busy>Copy from Base</button>
                <button type="button" id="rig-weight-reskin" class="small" data-weight-method="reskin" aria-pressed="false" data-lock-busy>Re-calculate</button>
              </div>
            </div>
            <label id="rig-rigid-loose-wrap" class="check-row">
              <input type="checkbox" id="rig-rigid-loose" checked data-lock-busy />
              Keep small accessories rigid
            </label>
          </details>

          <div class="btn-row">
            <button type="button" id="btn-tune-joints" class="small" data-lock-busy disabled title="Adjust 3D rig joint positions interactively (J)">
              Tune Joints
            </button>
          </div>

          <!-- Jiggle weights (_WIGGLE secondary motion) -->
          <div class="anim-pack-box subbox">
            <div class="row-between">
              <span class="pane-label" title="Per-vertex jiggle weights (stored as the _WIGGLE attribute; engines need the jiggle shader from Export)">Jiggle Weights</span>
            </div>
            <div class="btn-row">
              <button type="button" id="btn-auto-wiggle" class="small" data-lock-busy disabled title="Auto-seed smooth root-to-tip jiggle weights on hair, ears, skirt & tail">
                Auto-Seed
              </button>
              <button type="button" id="btn-paint-wiggle" class="small" data-lock-busy disabled title="Paint / erase jiggle weights in the viewport (touch-up tool Jiggle, W). Not color: Paint (B) paints the texture">
                Paint Jiggle (W)
              </button>
            </div>
          </div>


        </section>

        <!-- Card 4 (props): Parts & Motion. Filled by the Parts & Motion step (parts3d). -->
        <section class="stage-card prop-only" id="card-parts" data-step="parts">
          <div class="stage-head">
            <h2 class="stage-title"><span class="step-num">5</span> Parts &amp; Motion</h2>
            <button type="button" id="btn-parts-detect" class="stage-action" data-lock-busy disabled>Find Parts</button>
          </div>
          <!-- PROPS-PARTS / GRAB-PART: filled by parts_cuts.js (renderPartsCard). The list is the parts Grab › Part
               selects in the view; a part's role and numbers are in the options row under the view. -->
          <div id="step-status-parts" class="step-status" aria-live="polite"></div>
          <div id="parts-names-bar" class="row-between" hidden>
            <span id="parts-names-count" class="mono-dim"></span>
            <button type="button" id="btn-parts-use-suggested" class="tiny" data-lock-busy>Use Suggested</button>
          </div>
          <div id="parts-list" class="parts-list" role="listbox" aria-label="Parts"></div>
          <details id="parts-fix" class="subbox parts-fix">
            <summary>Fix Parts</summary>
            <div class="btn-row">
              <button type="button" id="btn-parts-merge" class="small" disabled title="Ctrl+click parts in the list to pick several">Merge</button>
              <button type="button" id="btn-parts-split" class="small" disabled>Split</button>
              <!-- ==== SUGGEST-CUTS ==== -->
              <button type="button" id="btn-parts-suggest" class="small" data-lock-busy disabled>Suggest Cuts</button>
              <!-- ==== /SUGGEST-CUTS ==== -->
            </div>
            <label class="check-row">
              <input type="checkbox" id="parts-guess-roles" />
              Guess roles when finding parts
            </label>
            <div id="parts-hint" class="parts-hint mono-dim"></div>
            <!-- ==== SUGGEST-CUTS: filled by app.js (renderSuggestCuts) ==== -->
            <div id="parts-cuts" class="parts-cuts subbox" hidden>
              <div class="row-between">
                <span class="pane-label">Suggested cuts</span>
                <span id="parts-cuts-pieces" class="mono-dim"></span>
              </div>
              <div id="parts-cuts-list" class="parts-cuts-list"></div>
              <div id="parts-cuts-hint" class="parts-hint mono-dim"></div>
              <div class="btn-row">
                <button type="button" id="btn-parts-cuts-apply" class="primary" data-lock-busy disabled>Apply Cuts &amp; Find Parts</button>
                <button type="button" id="btn-parts-cuts-close" class="small">Dismiss</button>
              </div>
            </div>
            <!-- ==== /SUGGEST-CUTS ==== -->
          </details>
          <div id="parts-summary" class="mono-dim"></div>
        </section>

        <input type="file" id="file-anim" accept=".bvh,.glb,.gltf" hidden />

        <!-- Card 6: Export -->
        <section class="stage-card" id="card-step-export" data-step="export">
          <div class="stage-head">
            <h2 class="stage-title"><span class="step-num">6</span> Export</h2>
            <button type="button" id="btn-export-zip" class="stage-action primary" data-lock-busy disabled title="Save a .zip with the best mesh of each checked outfit and a contents list into the exports folder">Export</button>
          </div>
          <div id="step-status-export" class="step-status" aria-live="polite"></div>
          <label class="field" title="Which game engine the bundle is for: picks the matching jiggle shader">
            Engine
            <select id="export-engine">
              <option value="godot" selected>Godot 4</option>
              <option value="unity">Unity</option>
              <option value="three">three.js</option>
            </select>
          </label>
          <label class="check-row" title="Put the engine's jiggle shader in the zip. Leave it out once your project already has it.">
            <input type="checkbox" id="export-include-shader" checked />
            Include Shader
          </label>
          <label class="check-row" title="Put the animation clips in the model. The rig is exported either way.">
            <input type="checkbox" id="export-include-animations" checked />
            Include Animations
          </label>
          <div class="field">
            <div class="row-between export-include-head">
              <span><span class="char-only">Include</span><span class="prop-only">Variants</span></span>
              <span class="row-gap export-quick-picks">
                <button type="button" id="btn-export-pick-current" class="tiny" title="Include only the active outfit">Current</button>
                <button type="button" id="btn-export-pick-all" class="tiny" title="Include all ready outfits">All</button>
              </span>
            </div>
            <div id="export-outfit-list" class="export-outfit-tiles"></div>
          </div>
          <div id="export-bundle-row" class="row-between char-only" hidden>
            <span id="export-bundle-label" class="pane-label">Output</span>
            <div class="btn-row" role="group" aria-labelledby="export-bundle-label">
              <button type="button" id="export-bundle-separate" class="small active" data-export-bundle="separate" aria-pressed="true">Separate .glbs</button>
              <button type="button" id="export-bundle-merged" class="small" data-export-bundle="merged" aria-pressed="false">One .glb</button>
            </div>
          </div>
          <!-- Props: export options. The Parts & Motion step adds its Rig (Skinned / Nodes) control here;
               any control inside with data-export-param="name" is sent to /export/bundle as ?name=value. -->
          <div id="export-prop-opts" class="export-prop-opts prop-only">
            <!-- PROPS-PARTS: rig mode of the exported GLB (?rig=) -->
            <label class="field parts-rig-field" title="Skinned: a bone per part. Nodes: a named node per part. Static: one mesh, no parts.">
              Rig
              <select id="export-prop-rig" data-export-param="rig">
                <option value="skinned" selected>Skinned (bone per part)</option>
                <option value="nodes">Nodes (node per part)</option>
                <option value="static">Static (no parts)</option>
              </select>
            </label>
            <div class="prop-icons-box">
              <div class="row-between">
                <span class="pane-label" title="Inventory icons rendered from the finished 3D prop: from the chosen angle, transparent background, through the texture palette">Icons</span>
                <span id="prop-icons-badge" class="tag-badge muted">Not rendered</span>
              </div>
              <div id="prop-icons-grid" class="prop-icons-grid"></div>
              <div class="grid3">
                <label class="field" title="Which side of the prop the icon shows. Pick a Back view when the front faces away.">
                  Angle
                  <select id="prop-icon-yaw">
                    <option value="45" selected>Front ¾</option>
                    <option value="-45">Front ¾, other side</option>
                    <option value="0">Front</option>
                    <option value="90">Side</option>
                    <option value="-90">Other side</option>
                    <option value="135">Back ¾</option>
                    <option value="-135">Back ¾, other side</option>
                    <option value="180">Back</option>
                  </select>
                </label>
                <label class="field" title="1-px outline around the icon silhouette">
                  Outline
                  <select id="prop-icon-outline">
                    <option value="outer" selected>Outer</option>
                    <option value="inner">Inner</option>
                    <option value="none">None</option>
                  </select>
                </label>
                <label class="field" title="Light the icon (soft / toon) or show the texture as is">
                  Shading
                  <select id="prop-icon-shading">
                    <option value="soft" selected>Soft</option>
                    <option value="toon">Toon</option>
                    <option value="none">Texture only</option>
                  </select>
                </label>
              </div>
              <div class="btn-row">
                <button type="button" id="btn-prop-icons" class="small" data-lock-busy disabled title="Render 16, 32, 64 and 128 px icons of the active variant (CPU, a second or two)">Render Icons</button>
              </div>
              <label class="check-row" title="Put the icons in the zip as icons/&lt;name&gt;_&lt;size&gt;.png (rendered on export if missing or out of date)">
                <input type="checkbox" id="export-include-icons" data-export-param="icons" data-export-checkbox="1" checked />
                Include icons in the zip
              </label>
            </div>
          </div>
          <label class="check-row" title="Exported textures keep hard pixel edges (nearest-neighbour sampling)">
            <input type="checkbox" id="tex-nearest" checked />
            Crisp pixels
          </label>
          <label class="check-row" title="Also put each outfit's texture atlas as a PNG in the zip">
            <input type="checkbox" id="export-include-atlas" checked />
            Include texture atlas PNGs
          </label>
          <label class="check-row" id="export-outline-row" title="Bake each outfit's 3D outline (inverted hull) into the exported GLB" hidden>
            <input type="checkbox" id="export-include-outline" checked />
            Include 3D outline
          </label>
          <!-- POLISH-B (B33): where the last export went -->
          <div id="export-last" class="export-last" hidden>
            <span class="mono-dim">Saved</span>
            <span id="export-last-file" class="export-last-file"></span>
            <span class="mono-dim">in exports</span>
            <button type="button" id="btn-export-show" class="tiny" title="Open the exports folder with this zip selected">Show in Folder</button>
          </div>
          <details class="subbox">
            <summary>Single Files (Active Outfit)</summary>
          <div class="btn-row export-single-row">
            <a id="btn-dl-lp" href="#" class="btn-like small disabled-link" download title="Low-poly mesh without texture or rig (.glb)">Untextured</a>
            <a id="btn-dl-final" href="#" class="btn-like small disabled-link" download title="Textured low-poly mesh, no rig (.glb)">Textured</a>
            <a id="btn-dl-rigged" href="#" class="btn-like small disabled-link char-only" download title="Textured mesh with the humanoid rig, baked clips and jiggle weights (.glb)">Rigged + Animated</a>
          </div>
            <div class="shader-dl-row">
              <span class="mono-dim">Jiggle shader:</span>
              <a href="/api/lite/mesh/wiggle-shader?engine=godot" class="btn-like tiny" download>Godot 4</a>
              <a href="/api/lite/mesh/wiggle-shader?engine=unity" class="btn-like tiny" download>Unity</a>
              <a href="/api/lite/mesh/wiggle-shader?engine=three" class="btn-like tiny" download>Three.js</a>
            </div>
          </details>
        </section>
      </aside>

      <!-- Outfit strip: single compact bar above the viewport -->
      <section id="outfit-deck" class="outfit-deck">
        <div class="outfit-deck-head">
          <strong class="pane-label"><span class="char-only">Outfits</span><span class="prop-only">Variants</span></strong>
          <span class="row-gap">
            <button type="button" id="btn-new-outfit" class="small char-only" data-lock-busy title="Add a full character variant (alternate outfit or body)">+ Variant</button>
            <button type="button" id="btn-new-garment" class="small char-only" data-lock-busy title="Add an inpaint-based modular garment over the base character">+ Garment</button>
          </span>
        </div>
        <div id="outfit-deck-grid" class="outfit-deck-grid"></div>
      </section>

      <!-- Right column: edit bar / (3D view | tool rail) / plugin panel / options row. The view keeps one size in
           every tool, and nothing floats over the model. -->
      <main class="viewport-pane">
        <!-- Edit bar: Undo / Redo, the view toggles, then the pending touch-ups with Discard and Apply -->
        <div id="edit-bar" class="edit-bar" role="toolbar" aria-label="Edit and view">
          <div class="edit-history">
          <button type="button" id="btn-edit-undo" class="hud-btn" disabled title="Ctrl+Z">Undo</button>
          <button type="button" id="btn-edit-redo" class="hud-btn" disabled title="Ctrl+Y">Redo</button>
          </div>
          <div class="edit-view-controls" role="group" aria-label="View controls" tabindex="0">
          <select id="anim-select" class="hud-select" disabled title="Animation playback">
            <option value="bind">Bind Pose</option>
          </select>
          <details id="hud-overlays-menu" class="hud-menu view-menu">
            <summary class="hud-btn">
              Overlays &#9662;
            </summary>
            <div class="hud-popover view-overlays" role="group" aria-label="Overlays">
              <div class="ov-top-row">
                <label class="check-row">
                  <input id="hud-wire" type="checkbox" />
                  Wireframe
                </label>
                <label class="check-row">
                  <input id="hud-skeleton" type="checkbox" disabled />
                  Skeleton
                </label>
                <label class="check-row">
                  <input id="hud-grid" type="checkbox" checked />
                  Floor Grid
                </label>
              </div>
              <label class="view-backdrop"><span>Backdrop</span>
                <select id="hud-backdrop" aria-label="Backdrop">
                  <option value="workshop">Workshop</option>
                  <option value="studio">Studio Grey</option>
                  <option value="night">Night</option>
                  <option value="custom">Custom</option>
                </select>
                <input type="color" id="hud-backdrop-color" value="#3b3b3d" aria-label="Backdrop color" hidden />
              </label>
              <div id="hud-base-box" class="ov-base-box">
                <div class="ov-base-main">
                  <label class="check-row">
                    <input id="hud-ghost" type="checkbox" disabled />
                    <span class="char-only">Base Outfit</span><span class="prop-only">Base Variant</span>
                  </label>
                  <div id="hud-base-style-row" class="ov-base-modes" role="group" aria-label="Base Outfit style" hidden>
                    <button type="button" class="hud-btn" data-base-style="textured">Textured</button>
                    <button type="button" class="hud-btn" data-base-style="clay">Clay</button>
                    <button type="button" class="hud-btn" data-base-style="xray">X-Ray</button>
                    <button type="button" class="hud-btn" data-base-style="wireframe">Wire</button>
                  </div>
                </div>
                <label id="hud-base-opacity-row" class="ov-op-row" hidden>
                  <span>Opacity</span>
                  <input id="hud-base-opacity" type="range" min="10" max="90" step="5" value="35" />
                  <b id="hud-base-opacity-val">35%</b>
                </label>
              </div>
            </div>
          </details>
          <details id="hud-preview-menu" class="hud-menu view-menu">
            <summary class="hud-btn">
              Preview &#9662;
            </summary>
            <div class="hud-popover view-preview" role="group" aria-label="Preview">
              <div class="view-checks preview-checks">
                <label class="check-row"><input id="hud-ps1" type="checkbox" />Pixelated</label>
                <label class="check-row"><input id="hud-texture" type="checkbox" checked />Texture</label>
                <label class="check-row"><input id="hud-wiggle" type="checkbox" checked title="Jiggle preview (view only)" />Jiggle</label>
              </div>
              <div class="view-choice">
                <span>
                  Lighting
                </span>
                <div class="view-lighting" role="group" aria-label="Lighting">
                  <button type="button" class="hud-btn" data-view-option="unlit" data-value="false">
                    Lit
                  </button>
                  <button type="button" id="hud-unlit" class="hud-btn" data-view-option="unlit" data-value="true">
                    Unlit
                  </button>
                  <button type="button" class="hud-btn" data-view-light="dither">Dither</button>
                  <button type="button" class="hud-btn" data-view-light="cel">Cel</button>
                  <button type="button" class="hud-btn" data-view-light="soft">Soft</button>
                </div>
              </div>
              <div id="hud-shading-options" class="view-choice" hidden>
                <span>
                  Shading
                </span>
                <div role="group" aria-label="Shading">
                  <button type="button" id="hud-flat" class="hud-btn" data-view-option="flatShading" data-value="true">
                    Flat
                  </button>
                  <button type="button" class="hud-btn" data-view-option="flatShading" data-value="false">
                    Smooth
                  </button>
                </div>
              </div>
              <div class="view-choice">
                <span>
                  Texture filter
                </span>
                <div role="group" aria-label="Texture filter">
                  <button type="button" id="hud-nearest" class="hud-btn" data-view-option="nearestFilter" data-value="true">
                    Sharp
                  </button>
                  <button type="button" class="hud-btn" data-view-option="nearestFilter" data-value="false">
                    Blended
                  </button>
                </div>
              </div>
            </div>
          </details>
          <span class="edit-bar-sep" aria-hidden="true"></span>
          <div class="mirror-controls">
          <button type="button" id="btn-mirror-x" class="hud-btn mirror-x-btn" aria-pressed="false" title="Mirror edits across the X axis (X)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-mirror"/></svg>Mirror X</button>
            <details id="mirror-center-menu" class="hud-menu">
              <summary id="btn-mirror-menu" class="hud-btn" aria-label="Mirror X options" title="Mirror X options">▾</summary>
              <div class="hud-popover mirror-center-pop">
                <button type="button" id="mirror-center-adjust" class="hud-btn">Adjust center</button>
                <button type="button" id="mirror-center-reset" class="hud-btn">Reset center</button>
                <label for="mirror-center-position">Center <span class="mirror-center-number">
                  <button type="button" id="mirror-center-decrease" class="hud-btn" aria-label="Move mirror center left">−</button>
                  <input id="mirror-center-position" type="number" step="0.01" value="0" aria-label="Mirror center" />
                  <button type="button" id="mirror-center-increase" class="hud-btn" aria-label="Move mirror center right">+</button>
                </span></label>
              </div>
            </details>
          </div>
          </div>
          <!-- PICTURE-EDIT: the picture's zoom and source while picture mode is on -->
          <div id="pic-view-controls" class="edit-view-controls pic-view-controls" role="group" aria-label="Picture view">
            <button type="button" class="hud-btn" data-pic-zoom="fit" title="Fit the picture">Fit</button>
            <button type="button" class="hud-btn" data-pic-zoom="1">1:1</button>
            <button type="button" class="hud-btn" data-pic-zoom="2">2&times;</button>
            <span class="edit-bar-sep" aria-hidden="true"></span>
            <button type="button" id="pic-checker" class="hud-btn" title="Checkerboard behind see-through pixels">Checker</button>
            <button type="button" id="pic-coverage" class="hud-btn" title="Dim what the other views paint" hidden>Coverage</button>
          </div>
          <div class="edit-commit">
          <button type="button" id="btn-edit-compare" class="hud-btn xs-cmp-btn" title="Before and after (hold Space for before)" hidden><i class="xs-cmp-ico"></i>Compare</button>
          <span class="edit-pending-wrap">
            <span id="edit-pending" class="edit-pending" role="button" tabindex="0" aria-haspopup="dialog" aria-expanded="false" aria-live="polite">No changes</span>
            <div id="edit-pending-pop" class="hud-popover edit-pending-pop" role="dialog" aria-label="Pending changes" hidden></div>
          </span>
          <button type="button" id="btn-edit-reset" class="hud-btn" disabled>Discard</button>
          <button type="button" id="btn-save-edits" class="hud-btn" disabled>Apply</button>
          </div>
        </div>

        <div class="viewport-stage">
          <div class="viewport-view">
            <div id="viewport"></div>
            <div id="view-navigation" role="group" aria-label="Camera navigation" hidden>
              <div id="view-cube-stage" tabindex="0" role="group" aria-label="Orientation cube" title="Drag to orbit · Arrow keys to turn · Home to reset">
                <div id="view-cube">
                  <button type="button" class="view-cube-face view-cube-front" data-cam-view="0,0" aria-label="View front">
                    Front
                  </button>
                  <button type="button" class="view-cube-face view-cube-right" data-cam-view="0,90" aria-label="View right">
                    Right
                  </button>
                  <button type="button" class="view-cube-face view-cube-back" data-cam-view="0,180" aria-label="View back">
                    Back
                  </button>
                  <button type="button" class="view-cube-face view-cube-left" data-cam-view="0,270" aria-label="View left">
                    Left
                  </button>
                  <button type="button" class="view-cube-face view-cube-top" data-cam-view="90,0" aria-label="View top">
                    Top
                  </button>
                  <button type="button" class="view-cube-face view-cube-under" data-cam-view="-90,180" aria-label="View under">
                    Under
                  </button>
                </div>
              </div>
              <div class="view-camera-actions">
                <button type="button" id="hud-ortho" class="hud-btn" aria-label="Perspective · Switch to orthographic" title="Perspective · Switch to orthographic">
                </button>
                <button type="button" id="hud-reset" class="hud-btn" aria-label="Reset camera" title="Reset camera (Home)">
                </button>
              </div>
              <canvas id="light-ball" width="24" height="24" tabindex="0" role="group" aria-label="Light" title="Drag to move the light" hidden></canvas>
            </div>
            <button type="button" id="mirror-center-handle" aria-label="Drag mirror center" title="Drag center · Arrow keys to nudge · Esc to cancel" hidden>
              <svg viewBox="0 0 48 28" aria-hidden="true"><path d="M3 14H45M3 14L9 8M3 14L9 20M45 14L39 8M45 14L39 20M21 5H27V23H21Z"/></svg>
            </button>
            <output id="mirror-center-value" hidden>0</output>
            <!-- PICTURE-EDIT: one flat picture in the view's box, its filmstrip at the left -->
            <div id="pic-stage" class="pic-stage">
              <div id="pic-strip" class="pic-strip" role="listbox" aria-label="Pictures"></div>
              <div id="pic-frame" class="pic-frame checkerboard">
                <img id="pic-img" class="pic-img" alt="" draggable="false" />
                <div id="pic-cover" class="pic-over" hidden></div>
              </div>
            </div>
            <div id="viewport-empty" class="viewport-empty" hidden>
              <div class="viewport-empty-card">
                <div id="viewport-empty-title" class="viewport-empty-title">No mesh yet</div>
                <div id="viewport-empty-actions" class="viewport-empty-actions"></div>
              </div>
            </div>
            <div id="joint-cursor-label" class="joint-cursor-label" hidden></div>
            <!-- WEIGHT-PAINT: influences under the cursor + the grouped bone picker -->
            <div id="weight-cursor-label" class="joint-cursor-label wp-cursor-label" hidden></div>
            <div id="wp-bone-pop" class="hud-popover wp-bone-pop" role="menu" aria-label="Pick a bone" hidden></div>

            <div id="tpose-live-overlay" class="tpose-live-overlay" hidden>
              <div class="tpose-live-card">
                <div class="tpose-live-head">
                  <span id="tpose-live-badge" class="live-badge" hidden>LIVE PREVIEW</span>
                  <div class="row-gap tpose-live-head-actions">
                    <button type="button" id="btn-tpose-stop-early" class="danger">Stop Early</button>
                  </div>
                </div>
                <div id="tpose-live-progress" class="tpose-live-progress" hidden>
                  <progress id="tpose-live-bar" max="1" value="0"></progress>
                </div>
                <div class="tpose-live-body checkerboard">
                  <div id="tpose-live-wait" class="empty-hint">Starting…</div>
                  <img id="tpose-live-img" alt="Live diffusion preview" hidden />
                  <div id="tpose-live-cube" class="mv-cube-frame tpose-live-cube" hidden></div>
                </div>
              </div>
            </div>

            <div id="multiview-preview-overlay" class="mv-preview-overlay" hidden>
              <div class="mv-preview-card">
                <div class="mv-preview-head">
                  <div class="row-gap" style="flex-wrap: wrap;">
                    <span id="mv-preview-title" class="live-badge">REFINE PREVIEW</span>
                    <div id="mv-preview-tabs" class="view-tabs"></div>
                  </div>
                  <div class="row-gap mv-preview-head-actions">
                    <span id="mv-preview-mode-seg" class="wiggle-mode-seg mv-mode-seg" role="group" aria-label="Preview layout">
                      <button type="button" class="hud-btn active" data-mv-mode="cube">Cube</button>
                      <button type="button" class="hud-btn" data-mv-mode="flat">Flat</button>
                    </span>
                    <button type="button" id="btn-mv-preview-close" class="small" title="Close preview (Esc)">
                      &times; Close
                    </button>
                  </div>
                </div>
                <div id="mv-preview-body" class="mv-preview-body">
                  <div id="mv-preview-before-col" class="mv-preview-col">
                    <div id="mv-preview-before-label" class="mv-col-badge">Painted (Before)</div>
                    <div id="mv-preview-before-frame" class="concept-frame checkerboard mv-zoom-frame">
                      <img id="mv-preview-before-img" alt="Painted view" />
                    </div>
                    <div id="mv-preview-before-cube" class="concept-frame checkerboard mv-cube-frame" hidden></div>
                  </div>
                  <div id="mv-preview-after-col" class="mv-preview-col">
                    <div id="mv-preview-after-label" class="mv-col-badge accent">Refined (After)</div>
                    <div id="mv-preview-after-frame" class="concept-frame checkerboard mv-zoom-frame">
                      <img id="mv-preview-after-img" alt="Refined view" />
                    </div>
                    <div id="mv-preview-after-cube" class="concept-frame checkerboard mv-cube-frame" hidden></div>
                  </div>
                </div>
                <div id="mv-preview-foot" class="mv-preview-foot mono-dim">
                  Drag to spin &middot; Click face or tab to focus &middot; Scroll to zoom &middot; Double-click to reset &middot; Esc to close
                </div>
              </div>
            </div>

          </div>

          <!-- Tool rail: right of the view, grouped Texture / Shape / Rig (Rig: characters only) -->
          <!-- PICTURE-EDIT: the picture tools, in the rail's place while picture mode is on -->
          <div id="pic-rail" class="tool-rail pic-rail" role="toolbar" aria-orientation="vertical" aria-label="Picture tools">
            <span class="tool-group" role="group" aria-label="Picture">
              <button type="button" class="hud-btn touchup-tool" data-pic-tool="paint" title="Paint (B)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-paint"/></svg><kbd>B</kbd></button>
              <button type="button" class="hud-btn touchup-tool" data-pic-tool="cutout" title="Cut Out (C)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-erase"/></svg><kbd>C</kbd></button>
              <button type="button" class="hud-btn touchup-tool" data-pic-tool="inpaint" title="Inpaint (I)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-inpaint"/></svg><kbd>I</kbd></button>
              <button type="button" class="hud-btn touchup-tool" data-pic-tool="style" title="Style (S)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-sliders"/></svg><kbd>S</kbd></button>
              <button type="button" class="hud-btn touchup-tool" data-pic-tool="palette" title="Palette (A)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-palette"/></svg><kbd>A</kbd></button>
              <button type="button" class="hud-btn touchup-tool" data-pic-tool="outline" title="Outline (O)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-outline"/></svg><kbd>O</kbd></button>
            </span>
          </div>
          <div id="touchup-bar" class="tool-rail" role="toolbar" aria-orientation="vertical" aria-label="Tools" hidden>
            <span class="tool-group" data-tool-group="texture" role="group" aria-label="Texture">
              <button type="button" class="hud-btn touchup-tool" data-tool="paint" title="Paint (B)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-paint"/></svg><kbd>B</kbd></button>
              <button type="button" class="hud-btn touchup-tool" data-tool="erase" title="Erase (E)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-erase"/></svg><kbd>E</kbd></button>
              <!-- PAINT-ALPHA --><button type="button" class="hud-btn touchup-tool" data-tool="transparent" title="See-through (T)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-clear"/></svg><kbd>T</kbd></button>
            </span>
            <span class="tool-group" data-tool-group="shape" role="group" aria-label="Shape">
              <button type="button" class="hud-btn touchup-tool" data-tool="sculpt_smooth" title="Smooth (S)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-smooth"/></svg><kbd>S</kbd></button>
              <button type="button" class="hud-btn touchup-tool" data-tool="sculpt_grab" title="Grab / Parts (M)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-grab"/></svg><kbd>M</kbd></button>
              <button type="button" class="hud-btn touchup-tool" id="btn-touchup-knife" data-tool="knife" title="Cut (K)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-cut"/></svg><kbd>K</kbd></button>
              <!-- DETAIL-BRUSH --><button type="button" class="hud-btn touchup-tool" id="btn-touchup-detail" data-tool="detail" title="Density (D)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-detail"/></svg><kbd>D</kbd></button>
            </span>
            <span class="tool-group" role="group" aria-label="Rig">
              <button type="button" class="hud-btn touchup-tool char-only" data-tool="joints" title="Joints (J)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-joints"/></svg><kbd>J</kbd></button>
              <!-- WEIGHT-PAINT --><button type="button" class="hud-btn touchup-tool char-only" id="btn-touchup-weights" data-tool="weights" title="Weights (H)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-weights"/></svg><kbd>H</kbd></button>
              <button type="button" class="hud-btn touchup-tool" data-tool="wiggle" title="Jiggle (W)"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-jiggle"/></svg><kbd>W</kbd></button>
            </span>
          </div>
        </div>

        <!-- The 3d.panel slot: as high as what its pages show -->
        <div id="view-panel"></div>

        <!-- Options row: the active tool's name and settings in one row; keys and gestures at the right end.
             Low-use settings sit under More. -->
        <div id="touchup-panel" class="options-row">
          <div class="tool-options-scroll" role="group" aria-label="Tool options" tabindex="0">
          <span id="pic-tool-name" class="options-tool-name pic-only"></span>
          <div id="pic-opts" class="options-opts xs-opts pic-only">
            <div id="pic-paint-host" class="cutout-bar-host" hidden></div>
            <div id="pic-cut-host" class="cutout-bar-host" hidden></div>
            <div id="pic-palette-host" class="cutout-bar-host" hidden></div>
            <div id="pic-outline-host" class="cutout-bar-host" hidden></div>
            <div id="pic-inpaint-host" class="cutout-bar-host" hidden></div>
            <div id="pic-style-host" class="cutout-bar-host" hidden></div>
          </div>
          <span id="touchup-tool-name" class="options-tool-name"></span>
          <div id="touchup-opts-row" class="options-opts">
            <div id="touchup-paint-opts" class="touchup-brush" hidden>
              <!-- BRUSH-FILL: Paint and See-through each have a Brush / Fill / Line mode (Fill = G, Line = L) -->
              <span class="wiggle-mode-seg brushfill-seg" role="group" aria-label="Brush, fill or line">
                <button type="button" class="hud-btn brushfill-btn active" data-bf="brush" title="B">Brush</button>
                <button type="button" class="hud-btn brushfill-btn" data-bf="fill" title="G">Fill</button>
                <button type="button" class="hud-btn brushfill-btn" data-bf="line" title="L">Line</button>
              </span>
              <!-- The color swatch; the palette and recent colors open behind it -->
              <span class="brush-color-wrap">
                <button type="button" id="brush-swatch-btn" class="hud-btn brush-swatch-btn" aria-haspopup="dialog" aria-expanded="false" title="Color"><i id="brush-swatch-chip" class="brush-swatch-chip"></i></button>
                <div id="brush-color-pop" class="hud-popover brush-color-pop" role="dialog" aria-label="Color" hidden>
                  <div id="recent-swatches" class="recent-swatches"></div>
                  <label class="brush-custom-color">Custom <input type="color" id="brush-color" value="#f5c6a5" /></label>
                </div>
              </span>
              <button type="button" id="btn-eyedropper" class="hud-btn touchup-tool" data-tool="eyedropper" title="I"><svg class="ps-ico" aria-hidden="true"><use href="#ps-icon-pick"/></svg>Pick</button>
              <label class="check-row touchup-pixel">
                <input type="checkbox" id="brush-pixel-art" />
                Pixel
              </label>
              <button type="button" id="btn-paint-tri" class="hud-btn paint-tri-btn" aria-pressed="false" title="Only paint inside the pointed triangle (R)">Tri</button>
              <details class="opt-more opt-tail">
                <summary class="hud-btn">More &#9662;</summary>
                <div class="hud-popover opt-more-pop">
                  <button type="button" id="btn-clear-paint-layer" class="hud-btn" data-lock-busy title="Remove every saved touch-up">Clear Touch-ups</button>
                </div>
              </details>
            </div>
            <!-- HIDDEN-FILL: Fill mode (Color = flood fill by color, Hidden = recolor areas no bake view saw) -->
            <div id="touchup-fill-opts" class="touchup-brush" hidden>
              <span class="wiggle-mode-seg fill-mode-seg" role="group" aria-label="Fill mode">
                <button type="button" class="hud-btn fill-mode-btn active" data-fill-mode="color">Color</button>
                <button type="button" class="hud-btn fill-mode-btn" data-fill-mode="hidden" title="Areas no view saw">Hidden</button>
              </span>
              <button type="button" id="btn-fill-tri" class="hud-btn fill-tri-btn" aria-pressed="false" title="Whole triangles (R)">Tri</button>
              <span id="hidden-fill-status" class="mono-dim hidden-fill-status"></span>
            </div>
            <!-- GRAB-PART: Grab is a brush (Region) or picks a whole part (Part): its name, Role, Delete; numbers
                 and the pivot under More. With nothing picked: Find Parts (props) and the part count. -->
            <div id="touchup-grab-opts" class="touchup-brush" hidden>
              <span class="wiggle-mode-seg" role="group" aria-label="Grab or Parts mode">
                <button type="button" class="hud-btn grab-mode-btn active" data-grab-mode="part" title="Parts (M)">Parts</button>
                <button type="button" class="hud-btn grab-mode-btn" data-grab-mode="region" title="Grab brush (M)">Region</button>
                <button type="button" class="hud-btn grab-mode-btn" data-grab-mode="select" title="Vertex select (Q)">Select</button>
              </span>
              <span id="grab-select-sep" class="opt-sep" aria-hidden="true" hidden></span>
              <span id="grab-select-opts" class="grab-part-group grab-select-group" hidden>
                <span class="wiggle-mode-seg vs-shape-seg" role="group" aria-label="Selection shape">
                  <button type="button" class="hud-btn vs-shape-btn active" data-vs-shape="box">Box</button>
                  <button type="button" class="hud-btn vs-shape-btn" data-vs-shape="lasso">Lasso</button>
                </span>
                <label class="check-row" title="Select back-facing vertices through the mesh">
                  <input type="checkbox" id="vs-through" />
                  Through
                </label>
                <span id="vs-count" class="mono-dim vs-count">0 verts</span>
                <span class="wiggle-mode-seg vs-grow-seg" role="group" aria-label="Grow or shrink selection">
                  <button type="button" id="btn-vs-shrink" class="hud-btn" title="Shrink selection" disabled>&minus;</button>
                  <button type="button" id="btn-vs-grow" class="hud-btn" title="Grow selection" disabled>+</button>
                </span>
                <button type="button" id="btn-vs-push-out" class="hud-btn" title="Push selected vertices outward (+2 mm; Shift pulls in)" disabled>Push Out</button>
                <button type="button" id="btn-vs-clear-body" class="hud-btn char-only" data-lock-busy title="Push clipping garment vertices clear of Default Outfit" hidden>Clear Body</button>
                <details id="vs-more" class="opt-more opt-tail">
                  <summary class="hud-btn">More &#9662;</summary>
                  <div class="hud-popover opt-more-pop part-more-pop vs-more-pop">
                    <div class="part-more-row">
                      <span class="part-more-lab">Move</span>
                      <label class="touchup-num">X <input type="number" id="vs-move-x" value="0" step="1" /></label>
                      <label class="touchup-num">Y <input type="number" id="vs-move-y" value="0" step="1" /></label>
                      <label class="touchup-num">Z <input type="number" id="vs-move-z" value="0" step="1" /></label>
                      <span class="mono-dim">cm</span>
                    </div>
                    <div class="part-more-row">
                      <span class="part-more-lab">Turn</span>
                      <label class="touchup-num">X <input type="number" id="vs-turn-x" value="0" step="5" /></label>
                      <label class="touchup-num">Y <input type="number" id="vs-turn-y" value="0" step="5" /></label>
                      <label class="touchup-num">Z <input type="number" id="vs-turn-z" value="0" step="5" /></label>
                      <span class="mono-dim">&deg;</span>
                    </div>
                    <div class="part-more-row">
                      <span class="part-more-lab">Scale</span>
                      <label class="touchup-num">X <input type="number" id="vs-scale-x" value="100" min="5" step="5" /></label>
                      <label class="touchup-num">Y <input type="number" id="vs-scale-y" value="100" min="5" step="5" /></label>
                      <label class="touchup-num">Z <input type="number" id="vs-scale-z" value="100" min="5" step="5" /></label>
                      <span class="mono-dim">%</span>
                    </div>
                    <label class="part-more-row">
                      <span class="part-more-lab">Clearance</span>
                      <input type="range" id="vs-clearance" min="1" max="12" step="1" value="4" />
                      <span id="vs-clearance-val" class="mono-dim vs-slider-val">4 mm</span>
                    </label>
                    <label class="part-more-row">
                      <span class="part-more-lab">Soft Falloff</span>
                      <input type="range" id="vs-soft-radius" min="0" max="40" step="1" value="0" />
                      <span id="vs-soft-radius-val" class="mono-dim vs-slider-val">0 mm</span>
                    </label>
                    <div class="part-more-row">
                      <button type="button" id="btn-vs-invert" class="hud-btn">Invert</button>
                      <button type="button" id="btn-vs-clear" class="hud-btn" disabled>Clear</button>
                    </div>
                  </div>
                </details>
              </span>
              <span id="grab-part-none" class="grab-part-group" hidden>
                <span id="grab-part-count" class="mono-dim grab-part-count"></span>
              </span>
              <span id="grab-part-sel" class="grab-part-group" hidden>
                <span id="grab-part-name" class="grab-part-name"></span>
                <label id="grab-part-role-wrap" class="grab-part-role prop-only"><span>Role</span><select id="part-role" class="hud-select"></select></label>
                <span id="part-role-saved" class="part-role-saved prop-only" aria-live="polite" hidden>&#10003; Saved</span>
                <button type="button" id="btn-part-reset-xform" class="hud-btn" title="Reset this part's movement, rotation and scale" disabled>Reset</button>
                <button type="button" id="btn-part-delete" class="hud-btn danger">Delete</button>
                <details id="part-more" class="opt-more">
                  <summary class="hud-btn">More &#9662;</summary>
                  <div class="hud-popover opt-more-pop part-more-pop">
                    <div class="part-more-row">
                      <span class="part-more-lab">Move</span>
                      <label class="touchup-num">X <input type="number" id="part-move-x" value="0" step="1" /></label>
                      <label class="touchup-num">Y <input type="number" id="part-move-y" value="0" step="1" /></label>
                      <label class="touchup-num">Z <input type="number" id="part-move-z" value="0" step="1" /></label>
                      <span class="mono-dim">cm</span>
                    </div>
                    <div class="part-more-row">
                      <span class="part-more-lab">Turn</span>
                      <label class="touchup-num">X <input type="number" id="part-turn-x" value="0" step="5" /></label>
                      <label class="touchup-num">Y <input type="number" id="part-turn-y" value="0" step="5" /></label>
                      <label class="touchup-num">Z <input type="number" id="part-turn-z" value="0" step="5" /></label>
                      <span class="mono-dim">&deg;</span>
                    </div>
                    <div class="part-more-row">
                      <span class="part-more-lab">Scale</span>
                      <label class="touchup-num">X <input type="number" id="part-scale-x" value="100" min="5" step="5" /></label>
                      <label class="touchup-num">Y <input type="number" id="part-scale-y" value="100" min="5" step="5" /></label>
                      <label class="touchup-num">Z <input type="number" id="part-scale-z" value="100" min="5" step="5" /></label>
                      <span class="mono-dim">%</span>
                    </div>
                    <label id="part-name-wrap" class="part-more-row prop-only"><span class="part-more-lab">Name</span><input type="text" id="part-name" maxlength="48" spellcheck="false" /></label>
                    <!-- shown only when the role moves the part -->
                    <div id="part-motion-fields" class="part-motion-fields prop-only">
                      <label class="part-more-row"><span class="part-more-lab">Moves with</span><select id="part-parent"></select></label>
                      <div class="part-more-row">
                        <span class="part-more-lab">Axis</span>
                        <select id="part-axis-preset">
                          <option value="yaw">Turn (up)</option>
                          <option value="pitch">Tilt</option>
                          <option value="roll">Roll</option>
                          <option value="spin_auto">Spin</option>
                          <option value="hinge_auto">Hinge</option>
                          <option value="fixed">Fixed</option>
                          <option value="custom" disabled>Custom</option>
                        </select>
                        <button type="button" class="hud-btn" data-part-axis="x">X</button>
                        <button type="button" class="hud-btn" data-part-axis="y">Y</button>
                        <button type="button" class="hud-btn" data-part-axis="z">Z</button>
                        <button type="button" class="hud-btn" data-part-axis="auto">Auto</button>
                        <span id="part-axis-readout" class="mono-dim parts-readout"></span>
                      </div>
                      <div class="part-more-row">
                        <span class="part-more-lab">Range</span>
                        <label class="touchup-num part-lim-angle"><input type="number" id="part-lim-min" step="1" min="-360" max="360" /> &deg; to</label>
                        <label class="touchup-num part-lim-angle"><input type="number" id="part-lim-max" step="1" min="-360" max="360" /> &deg;</label>
                        <label class="touchup-num part-lim-rpm"><input type="number" id="part-lim-rpm" step="5" min="-3000" max="3000" /> rpm</label>
                        <label class="touchup-num">Bones
                          <select id="part-chain">
                            <option value="1">1</option>
                            <option value="2">2</option>
                            <option value="3">3</option>
                            <option value="4">4</option>
                          </select>
                        </label>
                      </div>
                      <div class="part-more-row">
                        <span class="part-more-lab">Pivot</span>
                        <span id="part-pivot-readout" class="mono-dim parts-readout"></span>
                        <button type="button" id="btn-part-pivot-auto" class="hud-btn">Auto</button>
                      </div>
                      <label class="part-more-row">
                        <span class="part-more-lab">Try</span>
                        <input type="range" id="part-test" min="-45" max="45" step="1" value="0" />
                        <span id="part-test-val" class="mono-dim">0&deg;</span>
                      </label>
                    </div>
                    <div class="part-more-row prop-only">
                      <button type="button" id="btn-part-reset" class="hud-btn">Reset Part</button>
                      <span id="part-reason" class="mono-dim parts-reason"></span>
                    </div>
                  </div>
                </details>
              </span>
            </div>
            <div id="knife-panel" class="touchup-brush knife-opts" hidden>
              <span class="wiggle-mode-seg knife-shape-seg" role="group" aria-label="Cut shape">
                <button type="button" class="hud-btn knife-shape-btn active" data-knife-shape="plane" title="Draw a slicing line across the mesh">Line</button>
                <button type="button" class="hud-btn knife-shape-btn" data-knife-shape="box" title="Drag a world-aligned box to separate or carve">Box</button>
                <button type="button" class="hud-btn knife-shape-btn" data-knife-shape="cylinder" title="Drag a world-aligned cylinder to separate or carve">Cylinder</button>
              </span>
              <span id="knife-op-seg" class="wiggle-mode-seg knife-op-seg" role="group" aria-label="Cut action" hidden>
                <button type="button" class="hud-btn knife-op-btn active" data-knife-op="separate" title="Cut around the shape to extract a separate part">Separate</button>
                <button type="button" class="hud-btn knife-op-btn" data-knife-op="carve" title="Remove the volume inside the shape">Carve</button>
              </span>
              <button type="button" id="btn-knife-mirror" class="hud-btn knife-mirror-btn" aria-pressed="false" title="Mirror this Box or Cylinder across X" hidden>Mirror X</button>
              <label id="knife-gap-wrap" class="touchup-num">Gap <input type="number" id="knife-gap" value="1.2" min="0.3" max="6" step="0.1" /> cm</label>
              <label class="touchup-num">Depth <input type="number" id="knife-depth" value="20" min="1" max="120" step="1" /> cm</label>
              <span id="knife-status" class="mono-dim knife-status opt-tail"></span>
              <details class="opt-more opt-tail">
                <summary class="hud-btn">More &#9662;</summary>
                <div class="hud-popover opt-more-pop">
                  <div id="knife-applied-list" class="knife-list"></div>
                </div>
              </details>
            </div>
            <!-- DETAIL-BRUSH: Density brush, triangles (Shape) or texture pixels (Texture) -->
            <div id="touchup-detail-opts" class="touchup-brush" hidden>
              <!-- TEXEL-DENSITY -->
              <span class="wiggle-mode-seg detail-target-seg" role="group" aria-label="Density of">
                <button type="button" class="hud-btn detail-target-btn active" data-detail-target="mesh">Shape</button>
                <button type="button" class="hud-btn detail-target-btn" data-detail-target="texture">Texture</button>
              </span>
              <span class="wiggle-mode-seg detail-mode-seg" role="group" aria-label="Density brush mode">
                <button type="button" class="hud-btn detail-mode-btn active" data-detail-mode="more">More</button>
                <button type="button" class="hud-btn detail-mode-btn" data-detail-mode="less">Less</button>
                <button type="button" class="hud-btn detail-mode-btn" data-detail-mode="erase">Erase</button>
              </span>
              <span class="detail-legend"><span>fewer</span><span class="detail-legend-bar"></span><span>more</span></span>
              <span id="detail-stamp-count" class="mono-dim detail-count opt-tail"></span>
              <button type="button" id="btn-touchup-cleardetail" class="hud-btn opt-tail">Clear</button>
            </div>
            <div id="touchup-wiggle-opts" class="touchup-brush" hidden>
              <span class="wiggle-mode-seg" role="group" aria-label="Jiggle brush mode">
                <button type="button" class="hud-btn wiggle-mode-btn active" data-wiggle-mode="paint">Add</button>
                <button type="button" class="hud-btn wiggle-mode-btn" data-wiggle-mode="erase">Remove</button>
                <button type="button" class="hud-btn wiggle-mode-btn" data-wiggle-mode="smooth">Smooth</button>
              </span>
              <span class="jiggle-legend"><span>rigid</span><span class="jiggle-legend-bar"></span><span>floppy</span></span>
              <details class="opt-more opt-tail">
                <summary class="hud-btn">More &#9662;</summary>
                <div class="hud-popover opt-more-pop">
                  <button type="button" id="btn-touchup-autowiggle" class="hud-btn char-only" title="Hair, ears, skirt and tail">Auto-Seed</button>
                  <button type="button" id="btn-touchup-clearwiggle" class="hud-btn">Clear All</button>
                </div>
              </details>
            </div>
            <!-- ==== WEIGHT-PAINT ==== bone picker, brush modes, flex preview, saved weight fixes -->
            <div id="touchup-weights-opts" class="touchup-brush" hidden>
              <button type="button" id="wp-bone-btn" class="hud-btn wp-bone-btn" aria-haspopup="true" aria-expanded="false" title="Bone (Alt+click picks one on the model)"><span class="wp-bone-swatch"></span><span id="wp-bone-name">Bone</span> &#9662;</button>
              <span class="wiggle-mode-seg wp-mode-seg" role="group" aria-label="Weight brush mode">
                <button type="button" class="hud-btn wp-mode-btn active" data-wp-mode="add">Add</button>
                <button type="button" class="hud-btn wp-mode-btn" data-wp-mode="subtract" title="Ctrl">Sub</button>
                <button type="button" class="hud-btn wp-mode-btn" data-wp-mode="replace">Set</button>
                <button type="button" class="hud-btn wp-mode-btn" data-wp-mode="smooth" title="Shift">Smooth</button>
                <button type="button" class="hud-btn wp-mode-btn" data-wp-mode="blur">Blur</button>
              </span>
              <label id="wp-value-wrap" class="touchup-slider" hidden>
                <span>Val</span>
                <input type="range" id="wp-value" min="0" max="1" step="0.05" value="0.5" />
                <span id="wp-value-val" class="val-readout">0.50</span>
              </label>
              <span id="wp-fix-status" class="mono-dim wp-fix-status opt-tail"></span>
              <button type="button" id="btn-wp-reapply" class="hud-btn opt-tail" data-lock-busy hidden title="Move the saved fixes onto the rebuilt mesh">Re-apply</button>
              <details class="opt-more opt-tail">
                <summary class="hud-btn">More &#9662;</summary>
                <div class="hud-popover opt-more-pop">
                  <button type="button" class="hud-btn wp-mode-btn" data-wp-mode="part" title="Give a whole piece to the bone">Part</button><!-- WEIGHTS-POLISH -->
                  <button type="button" id="btn-wp-lock" class="hud-btn" title="Strokes on other bones leave it alone">Lock</button>
                  <button type="button" id="btn-wp-flex" class="hud-btn" title="Bend the bone back and forth">Flex</button>
                  <button type="button" id="btn-wp-smooth-bone" class="hud-btn">Smooth Bone</button>
                  <span class="wp-legend"><span>0</span><span class="wp-legend-bar"></span><span>1</span></span>
                  <button type="button" id="btn-wp-discard" class="hud-btn" data-lock-busy hidden title="Go back to the auto weights">Discard Fixes</button>
                </div>
              </details>
            </div>
            <!-- ==== /WEIGHT-PAINT ==== -->
            <div id="touchup-joints-opts" class="touchup-brush" hidden>
              <span class="joint-legend"><span class="joint-dot joint-dot-l"></span>Left <span class="joint-dot joint-dot-r"></span>Right <span class="joint-dot joint-dot-c"></span>Centre</span>
              <button type="button" id="btn-joints-auto" class="hud-btn opt-tail" title="Put every joint back where Auto-Rig placed it">Reset Joints</button>
            </div>
            <div id="touchup-shared-opts" class="touchup-brush" hidden>
              <div id="touchup-brush-sliders" class="touchup-brush">
                <label id="touchup-size-wrap" class="touchup-slider">
                  <span>Size</span>
                  <input type="range" id="brush-size" min="2" max="72" step="1" value="18" />
                  <span id="brush-size-val" class="val-readout">18</span>
                </label>
                <label id="touchup-tol-wrap" class="touchup-slider" hidden>
                  <span>Tolerance</span>
                  <input type="range" id="bucket-tolerance" min="0" max="128" step="1" value="32" />
                  <span id="bucket-tolerance-val" class="val-readout">32</span>
                </label>
                <label id="touchup-line-wrap" class="touchup-slider" hidden>
                  <span>Width</span>
                  <input type="range" id="line-width" min="1" max="12" step="1" value="1" />
                  <span id="line-width-val" class="val-readout">1</span>
                </label>
                <label id="touchup-str-wrap" class="touchup-slider">
                  <span>Strength</span>
                  <input type="range" id="brush-strength" min="0.05" max="1" step="0.05" value="1" />
                  <span id="brush-strength-val" class="val-readout">1.00</span>
                </label>
                <label id="touchup-soft-wrap" class="touchup-slider">
                  <span>Soft</span>
                  <input type="range" id="brush-softness" min="0" max="1" step="0.05" value="0" />
                  <span id="brush-softness-val" class="val-readout">0.00</span>
                </label>
              </div>
            </div>
          </div>
          </div>
          <span id="touchup-hint" class="touchup-hint options-hint"></span>
          <span id="pic-hint" class="touchup-hint options-hint pic-only"></span>
          <!-- Animation transport (while a clip is selected) -->
          <div id="anim-transport" class="anim-transport" hidden>
            <button type="button" id="anim-step-back" class="hud-btn" title="Previous frame (,)" aria-label="Previous frame"><svg class="anim-icon" viewBox="0 0 16 16" aria-hidden="true" shape-rendering="crispEdges"><path d="M3 3h2v10H3z M11 3h2v10h-2v-2H9V9H7V7h2V5h2z" /></svg></button>
            <button type="button" id="anim-play" class="hud-btn"><svg class="anim-icon" viewBox="0 0 16 16" aria-hidden="true" shape-rendering="crispEdges"><path class="anim-icon-play" d="M5 3h2v2h2v2h2v2H9v2H7v2H5z" /><path class="anim-icon-pause" d="M4 3h3v10H4z M9 3h3v10H9z" /></svg></button>
            <button type="button" id="anim-step-fwd" class="hud-btn" title="Next frame (.)" aria-label="Next frame"><svg class="anim-icon" viewBox="0 0 16 16" aria-hidden="true" shape-rendering="crispEdges"><path transform="translate(16 0) scale(-1 1)" d="M3 3h2v10H3z M11 3h2v10h-2v-2H9V9H7V7h2V5h2z" /></svg></button>
            <span id="anim-frame" class="anim-frame mono-dim">0 / 0</span>
            <input type="range" id="anim-scrub" class="anim-scrub" min="0" max="1" step="0.001" value="0" aria-label="Frame" />
            <details id="anim-more" class="opt-more">
              <summary class="hud-btn">More &#9662;</summary>
              <div class="hud-popover opt-more-pop part-more-pop">
                <div class="part-more-row">
                  <span class="part-more-lab">Speed</span>
                  <span class="wiggle-mode-seg" role="group" aria-label="Speed">
                    <button type="button" class="hud-btn" data-anim-option="speed" data-value="0.1">0.1×</button>
                    <button type="button" class="hud-btn" data-anim-option="speed" data-value="0.25">0.25×</button>
                    <button type="button" class="hud-btn" data-anim-option="speed" data-value="0.5">0.5×</button>
                    <button type="button" class="hud-btn" data-anim-option="speed" data-value="1">1×</button>
                    <button type="button" class="hud-btn" data-anim-option="speed" data-value="2">2×</button>
                  </span>
                </div>
                <div class="part-more-row">
                  <span class="part-more-lab">At the End</span>
                  <span class="wiggle-mode-seg" role="group" aria-label="At the End">
                    <button type="button" class="hud-btn" data-anim-option="play" data-value="loop">Loop</button>
                    <button type="button" class="hud-btn" data-anim-option="play" data-value="once">Once</button>
                    <button type="button" class="hud-btn" data-anim-option="play" data-value="idle">Idle</button>
                  </span>
                </div>
                <div class="part-more-row">
                  <span class="part-more-lab">Frame Rate</span>
                  <span class="wiggle-mode-seg" role="group" aria-label="Frame Rate">
                    <button type="button" class="hud-btn" data-anim-option="fps" data-value="0">Smooth</button>
                    <button type="button" class="hud-btn" data-anim-option="fps" data-value="12">12</button>
                    <button type="button" class="hud-btn" data-anim-option="fps" data-value="10">10</button>
                    <button type="button" class="hud-btn" data-anim-option="fps" data-value="8">8</button>
                  </span>
                </div>
                <div class="part-more-row">
                  <span class="part-more-lab">Position</span>
                  <span class="wiggle-mode-seg" role="group" aria-label="Position">
                    <button type="button" class="hud-btn" data-anim-option="inPlace" data-value="false">Moves</button>
                    <button type="button" class="hud-btn" data-anim-option="inPlace" data-value="true">In Place</button>
                  </span>
                </div>
              </div>
            </details>
          </div>
        </div>
      </main>
    </div>
    <div id="garment-inpaint-overlay" class="cutout-modal-overlay garment-inpaint-overlay" hidden>
      <div class="cutout-modal-card garment-studio-card" role="dialog" aria-modal="true" aria-labelledby="garment-studio-title">
        <div class="cutout-modal-head garment-studio-head">
          <div class="row-gap">
            <h2 id="garment-studio-title" class="stage-title">Garment Inpaint</h2>
          </div>
          <div class="row-gap">
            <span id="garment-studio-zoom-seg" class="wiggle-mode-seg" role="group" aria-label="Zoom">
              <button type="button" class="hud-btn active" data-gz="fit">Fit</button>
              <button type="button" class="hud-btn" data-gz="1x">1:1</button>
              <button type="button" class="hud-btn" data-gz="2x">2×</button>
            </span>
            <button type="button" id="btn-garment-studio-checker" class="hud-btn active" aria-pressed="true">Checker</button>
            <button type="button" id="btn-garment-studio-base" class="hud-btn active" aria-pressed="true" title="Show or hide base character beneath the stripped garment">Base</button>
            <button type="button" id="btn-garment-studio-compare" class="hud-btn" aria-pressed="false" hidden title="Compare base character vs garment preview">Compare</button>
          </div>
          <div class="row-gap">
            <button type="button" id="btn-garment-studio-undo" class="hud-btn" disabled title="Undo (Ctrl+Z)">Undo</button>
            <button type="button" id="btn-garment-studio-redo" class="hud-btn" disabled title="Redo (Ctrl+Y)">Redo</button>
            <button type="button" id="btn-garment-studio-discard" class="hud-btn" disabled>Discard</button>
            <button type="button" id="btn-garment-studio-apply" class="hud-btn" disabled>Apply</button>
            <button type="button" id="btn-garment-studio-close" class="small" title="Close (Esc)">&times; Close</button>
          </div>
        </div>
        <div class="garment-studio-body">
          <div id="garment-studio-stage" class="garment-studio-stage checkerboard">
            <div id="garment-studio-canvas-wrap" class="garment-studio-canvas-wrap">
              <img id="garment-studio-base-img" alt="Base T-pose" draggable="false" />
              <img id="garment-studio-prev-img" alt="Garment preview" draggable="false" hidden />
              <div id="garment-studio-brush-wrap" class="garment-studio-brush-wrap"></div>
              <div id="garment-studio-cmp-line" class="xs-cmp-line" hidden><div class="xs-cmp-knob"></div></div>
            </div>
          </div>
          <div id="garment-studio-panel-host" class="garment-studio-panel-host"></div>
        </div>
        <div class="garment-studio-foot">
          <div id="garment-studio-bar-host"></div>
          <span class="mono-dim garment-studio-hint">Wheel zoom &middot; Space/Right-drag pan &middot; B/E &middot; Ctrl+Z</span>
        </div>
      </div>
    </div>
    <div id="outfit-step-tip" class="ps-tooltip outfit-step-tip" role="tooltip" hidden></div>
`;
