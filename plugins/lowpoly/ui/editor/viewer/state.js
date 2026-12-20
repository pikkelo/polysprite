/* Low-poly Three.js viewport for Character Generator Lite (Character Studio).
 * Supports live Wireframe, Flat Shading, Nearest-Neighbor / Crisp Linear Filtering,
 * Unlit (albedo-only) vs Lit mode, Ground Grid (Y=0), Turntable rotation,
 * PS1 Lo-Res mode, Skeletal Rig inspection (THREE.SkeletonHelper), Animation
 * playback (THREE.AnimationMixer), Ghost Base-Outfit proportion overlay,
 * and interactive 3D Surface Paint, Eyedropper, & Weld-Aware Vertex Sculpting.
 */

const LiteViewer = {}; // ==== CODE-SPLIT
  const MAX_UNDO = 50;
  const VALID_TOOLS = new Set([
    "orbit",
    "paint",
    "erase",
    "transparent", // PAINT-ALPHA: paints texels fully transparent
    "bucket",
    "eyedropper",
    "sculpt_grab",
    "sculpt_smooth",
    "vertex_select",
    "wiggle",
    "joints",
    "detail", // DETAIL-BRUSH: paints where the low-poly rebuild spends more / fewer triangles
    "stamp", // STAMP-LAYERS: paints the active page-API stamp layer (ps.viewer.stampBrush)
    "surface", // SURFACE-BRUSH: the active page-API surface brush (ps.viewer.surfaceBrush)
    "weights", // WEIGHT-PAINT: paints the rig's skin weights
  ]);

  // Knife Cut tool state: user-drawn separation lines and CSG box/cylinder cuts (stored in GLB-local space).
  const knife = {
    on: false, depth: 0.2, shape: "plane", op: "separate", mirrorX: false,
    cuts: [], applied: [], group: null, stroke: null, svg: null, line: null, svgRect: null, svgCircle: null,
    // Selected cut - a new one ("pending", not applied yet) or an applied one - with handles + drag state.
    // Applied edits stay local until app.js applies them.
    selKind: null, selIdx: -1, selData: null, handles: null, drag: null,
    orbitClick: null, // left-press that started off the mesh: OrbitControls orbits, a click deselects
    outline: null, hoverMark: null, hover: null, // selected cut's edge loop + hovered handle / edge marks
    inset: null, // KNIFE-INSET: side-view inset (DOM, camera, side, zoom)
    splitForward: false, // CUT-SPLIT: a press in the side view handed to the main view's orbit
  };

  let scene, camera, perspCamera, orthoCamera, renderer, controls, gridHelper, clock;
  let rimLight = null; // themed via applyLook()
  let contactShadow = null; // soft blob under the character's feet
  let contactShadowFor = null;
  let currentGroup = null;
  let ghostGroup = null;
  let skeletonHelper = null;
  let jointGizmoGroup = null;
  let jointState = null;
  let hoveredJointIdx = -1;
  let activeJointIdx = -1;
  let brushRing = null;
  let mixer = null;
  let currentClips = [];
  let activeAction = null;
  let originalMaterials = new WeakMap();
  let modelLoadToken = 0;
  let ghostLoadToken = 0;
  const baseOverlayState = {
    url: null,
    group: null,
    style: "textured",
    opacity: 1.0,
    origMats: new WeakMap(),
    clips: [],
    mixer: null,
    action: null,
    promise: null,
  };
  const layeredOutfits = new Map();
  const ps1SnapUniform = { value: 0.0 };
  const _viewerWiggleRig = createWiggleRig(ps1SnapUniform);
  const wiggleTimeUniform = _viewerWiggleRig.uniforms.uWiggleTime;
  const wiggleActiveUniform = _viewerWiggleRig.uniforms.uWiggleActive;
  const wiggleSwayUniform = _viewerWiggleRig.uniforms.uWiggleSway;
  const wiggleBreezeScaleUniform = _viewerWiggleRig.uniforms.uWiggleBreezeScale;
  const wiggleHeatmapUniform = _viewerWiggleRig.uniforms.uWiggleHeatmap;
  const wiggleHeadPivotUniform = _viewerWiggleRig.uniforms.uWiggleHeadPivot;
  const wiggleHipsPivotUniform = _viewerWiggleRig.uniforms.uWiggleHipsPivot;
  const wiggleHeadDispUniform = _viewerWiggleRig.uniforms.uWiggleHeadDisp;
  const wiggleHeadRotUniform = _viewerWiggleRig.uniforms.uWiggleHeadRot;
  const wiggleHipsDispUniform = _viewerWiggleRig.uniforms.uWiggleHipsDisp;
  const wiggleHipsRotUniform = _viewerWiggleRig.uniforms.uWiggleHipsRot;
  const wigglePhys = _viewerWiggleRig.phys;

  const raycaster = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();
  const zAxis = new THREE.Vector3(0, 0, 1);

  const state = {
    wireframe: false,
    flatShading: false,
    nearestFilter: false,
    nearestFilterPinned: false,
    unlit: true,
    light: "", // LIGHT-PREVIEW: dither | cel | soft over the Unlit view; empty = off
    noTexture: false,
    doubleSided: null,
    turntable: false,
    showGrid: true,
    skeletonVisible: true,
    ps1: false,
    ortho: false,
    wiggle: true,
    animSpeed: 1.0,
    animPaused: false,
    animLoop: true,
    currentAnimation: "bind",
  };

  // Interactive 3D paint + sculpt state
  const brush = {
    tool: "orbit",
    color: "#ffffff",
    size: 18,
    strength: 1.0,
    softness: 0,
    mirrorX: false,
    mirrorCenter: 0, // Unitless offset over the frozen reference width.
    mirrorPlaneX: 0, // Derived bind-space position used by edit operations.
    pixelArt: false,
    fillTri: false, // PIXEL-TRI: Fill works on whole mesh triangles (alone), or limits the color flood to one
    paintTri: false, // PAINT-TRI: Paint brush only affects texels inside the triangle currently pointed at
    fillColor: true, // PIXEL-TRI: Fill flood-fills by color (off = Tri alone)
    lineWidth: 1, // PIXEL-LINE: texels
    lineMode: false, // PIXEL-LINE: Paint / See-thru drag draws a 1-texel straight line
    ditherMode: "none",
    bucketTolerance: 32,
    wiggleMode: "paint", // paint | erase | smooth — default wiggle brush; Ctrl/Alt / Shift override
    grabMode: "part", // GRAB-PART: part (select a part: gizmo, Delete) | region (brush falloff) | select (vertices)
    fillClear: false, // PAINT-ALPHA: the Fill tool fills transparency instead of the color
    detailMode: "more", // DETAIL-BRUSH: more | less | erase; Ctrl/Alt = erase, Shift = the opposite
  };

  /* ==== PAINT-ALPHA ==== */
  // Transparent brush (tool "transparent", key T) and Fill's See-thru toggle make atlas texels fully
  // transparent. Alpha is binary (0 or 255, never partial): a texel flips when the brush's inner half
  // covers it (or by the Bayer threshold in Pixel mode). While the texture has any transparent texel
  // the material is an alpha cutout - alphaTest 0.5, FrontSide, not `transparent` - like the exported
  // glTF (alphaMode MASK): depth sorting stays correct, back faces are culled, so a hole shows the
  // surface behind it, or the background where nothing is behind. Erase restores the projection's
  // texel (alpha 255 again); painting a color on a transparent texel makes it opaque.
  // Paint / Fill / Pick ignore transparent texels when picking the surface, so you can paint the
  // forehead through see-through bangs. Erase hits them, to bring them back. The Transparent brush
  // hits them too, so a drag never drills on into the surface behind a texel it just cleared.
  const PAINT_ALPHA_CUT = 128;
  const CLEAR_TOOLS_SKIP = new Set(["paint", "bucket", "eyedropper"]);
  /* ==== /PAINT-ALPHA ==== */

  // Scale reference overlay (20 cm banana / 1.70 m human / 3D point-to-point ruler)
  const scaleBanana = {
    on: false,
    kind: "banana", // "banana" | "human" | "ruler"
    pinned: false,
    group: null,
    sizeM: 0.2,
    builtKey: "",
    clickDown: null,
    rulerGroup: null,
    rulerSprite: null,
    rulerA: null,
    rulerB: null,
    rulerHover: null,
  };
  let lastFloorSize = 3.0;
  const mirrorGuide = { group: null, builtFor: null };

