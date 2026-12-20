// Model/bind-space Mirror X adjustment. The handle changes future strokes, never mesh data.
const mirrorAdjust = {
  adjusting: false, drag: null, controlsEnabled: true, boundHandle: null,
  group: null, builtKey: "", boundsFor: null, bounds: null, lastNotice: "",
  referenceWidth: 1, referenceOriginX: 0, referenceCaptured: false,
};

function mirrorBindBounds() {
  const box = new THREE.Box3();
  if (!currentGroup) return box;
  currentGroup.updateMatrixWorld(true);
  const inverse = new THREE.Matrix4().copy(currentGroup.matrixWorld).invert();
  const transform = new THREE.Matrix4();
  const point = new THREE.Vector3();
  currentGroup.traverse((node) => {
    if (!node.isMesh || !node.visible || !node.geometry?.attributes.position) return;
    transform.multiplyMatrices(inverse, node.matrixWorld);
    const position = node.geometry.attributes.position;
    for (let i = 0; i < position.count; i++) {
      box.expandByPoint(point.fromBufferAttribute(position, i).applyMatrix4(transform));
    }
  });
  return box;
}

// Capture only when the loader installs the first model after an explicit reference reset.
// Geometry reloads, remeshing and stage changes must not redefine this basis.
function captureMirrorReferenceWidth() {
  if (mirrorAdjust.referenceCaptured || !currentGroup) return;
  const box = mirrorBindBounds();
  if (box.isEmpty()) return;
  const size = box.getSize(new THREE.Vector3());
  const extents = size.toArray().filter(value => Number.isFinite(value) && value > 0);
  const largest = extents.length ? Math.max(...extents) : 1;
  mirrorAdjust.referenceWidth = Number.isFinite(size.x) && size.x > largest * 1e-6 ? size.x : largest;
  mirrorAdjust.referenceCaptured = true;
  brush.mirrorPlaneX = mirrorAdjust.referenceOriginX + brush.mirrorCenter * mirrorAdjust.referenceWidth;
}

function resetMirrorReference() {
  setMirrorAdjusting(false);
  mirrorAdjust.referenceWidth = 1;
  mirrorAdjust.referenceOriginX = 0;
  mirrorAdjust.referenceCaptured = false;
  setBrushOptions({mirrorCenter:0});
  return getBrushOptions();
}

function scaleMirrorReference(factor, translationX = 0) {
  const scale = Number(factor);
  const translation = Number(translationX);
  const width = mirrorAdjust.referenceWidth * scale;
  const origin = mirrorAdjust.referenceOriginX * scale + translation;
  if (!Number.isFinite(scale) || scale <= 0 || !Number.isFinite(translation) || !Number.isFinite(origin) ||
      !Number.isFinite(width) || width <= 0 || !Number.isFinite(origin + brush.mirrorCenter * width)) return getBrushOptions();
  mirrorEndDrag(true);
  mirrorAdjust.referenceWidth = width;
  mirrorAdjust.referenceOriginX = origin;
  setBrushOptions({mirrorCenter:brush.mirrorCenter});
  return getBrushOptions();
}

function getMirrorResizeBounds() {
  const box = mirrorBindBounds();
  if (box.isEmpty()) return {height:0, centerX:0, diagonal:0};
  const height = box.max.y - box.min.y;
  const centerX = (box.min.x + box.max.x) * 0.5;
  const diagonal = box.getSize(new THREE.Vector3()).length();
  return {height:Number.isFinite(height) && height > 0 ? height : 0,
    centerX:Number.isFinite(centerX) ? centerX : 0,
    diagonal:Number.isFinite(diagonal) && diagonal > 0 ? diagonal : 0};
}

function mirrorAdjustFrame() {
  if (!currentGroup || !camera || !renderer) return null;
  if (mirrorGuide.builtFor === currentGroup && mirrorGuide.bounds) {
    mirrorAdjust.bounds = mirrorGuide.bounds;
    mirrorAdjust.boundsFor = currentGroup;
  } else if (mirrorAdjust.boundsFor !== currentGroup) {
    mirrorAdjust.bounds = mirrorBindBounds();
    mirrorAdjust.boundsFor = currentGroup;
  }
  const box = mirrorAdjust.bounds;
  if (!box || box.isEmpty()) return null;
  currentGroup.updateMatrixWorld(true);
  camera.updateMatrixWorld(true);
  const size = box.getSize(new THREE.Vector3());
  const span = Math.max(size.x, size.y, size.z, 0.05);
  const anchor = new THREE.Vector3(brush.mirrorPlaneX, box.max.y + span * 0.07, (box.min.z + box.max.z) * 0.5);
  const world = anchor.clone().applyMatrix4(currentGroup.matrixWorld);
  const axis = new THREE.Vector3(1, 0, 0).transformDirection(currentGroup.matrixWorld);
  const view = new THREE.Vector3();
  camera.getWorldDirection(view);
  const rect = renderer.domElement.getBoundingClientRect();
  const projected = world.clone().project(camera);
  const x = rect.left + (projected.x + 1) * rect.width * 0.5;
  const y = rect.top + (1 - projected.y) * rect.height * 0.5;
  const visible = projected.z > -1 && projected.z < 1 && x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom;
  const draggable = visible && Math.abs(view.dot(axis)) < 0.985 &&
    x >= rect.left + 24 && x <= rect.right - 24 && y >= rect.top + 16 && y <= rect.bottom - 16;
  const tip = world.clone().add(axis).project(camera);
  const angle = Math.atan2(-(tip.y - projected.y) * rect.height, (tip.x - projected.x) * rect.width);
  return { box, span, anchor, world, axis, view, rect, x, y, angle, draggable, visible };
}

function getMirrorAdjustState() {
  const frame = mirrorAdjustFrame();
  return { adjusting: mirrorAdjust.adjusting, draggable: !!frame?.draggable,
    mirrorCenter: brush.mirrorCenter, mirrorPlaneX: brush.mirrorPlaneX,
    mirrorReferenceWidth: mirrorAdjust.referenceWidth, mirrorReferenceOriginX: mirrorAdjust.referenceOriginX, available: !!frame };
}

function notifyMirrorAdjust() {
  const info = getMirrorAdjustState();
  const key = JSON.stringify(info);
  if (key === mirrorAdjust.lastNotice) return;
  mirrorAdjust.lastNotice = key;
  if (typeof LiteViewer.onMirrorAdjustChanged === "function") LiteViewer.onMirrorAdjustChanged(info);
}

function disposeMirrorAdjustGuide() {
  if (mirrorAdjust.group) {
    if (mirrorAdjust.group.parent) mirrorAdjust.group.parent.remove(mirrorAdjust.group);
    disposeObject3D(mirrorAdjust.group, originalMaterials);
  }
  mirrorAdjust.group = null;
  mirrorAdjust.builtKey = "";
}

function syncMirrorAdjustGuide(frame) {
  const {box,span,anchor} = frame;
  const key = [currentGroup.uuid, brush.mirrorPlaneX, ...box.min.toArray(), ...box.max.toArray()].join("|");
  if (key !== mirrorAdjust.builtKey) {
    disposeMirrorAdjustGuide();
    const pad = span * 0.025;
    const points = [
      new THREE.Vector3(brush.mirrorPlaneX, box.min.y - pad, box.min.z - pad),
      new THREE.Vector3(brush.mirrorPlaneX, box.max.y + pad, box.min.z - pad),
      new THREE.Vector3(brush.mirrorPlaneX, box.max.y + pad, box.max.z + pad),
      new THREE.Vector3(brush.mirrorPlaneX, box.min.y - pad, box.max.z + pad),
    ];
    points.push(points[0].clone());
    const material = new THREE.LineDashedMaterial({color:0x6fe0c0, dashSize:span*0.008,
      gapSize:span*0.015, transparent:true, opacity:0.6, depthTest:false, depthWrite:false});
    const outline = new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), material);
    outline.computeLineDistances();
    const axisPoints = [anchor.clone().add(new THREE.Vector3(-span*0.23,0,0)), anchor.clone().add(new THREE.Vector3(span*0.23,0,0))];
    const axis = new THREE.Line(new THREE.BufferGeometry().setFromPoints(axisPoints), new THREE.LineBasicMaterial({
      color:0x6fe0c0, transparent:true, opacity:0.55, depthTest:false, depthWrite:false}));
    const group = new THREE.Group();
    group.name = "__mirror_center_adjust__";
    group.add(outline,axis);
    group.renderOrder = 13;
    scene.add(group);
    mirrorAdjust.group = group;
    mirrorAdjust.builtKey = key;
  }
  mirrorAdjust.group.position.copy(currentGroup.position);
  mirrorAdjust.group.rotation.copy(currentGroup.rotation);
  mirrorAdjust.group.scale.copy(currentGroup.scale);
  mirrorAdjust.group.visible = true;
}

function mirrorEndDrag(restore) {
  const drag = mirrorAdjust.drag;
  if (!drag) return;
  mirrorAdjust.drag = null;
  if (restore) setBrushOptions({mirrorCenter:drag.start});
  const handle = mirrorAdjust.boundHandle;
  if (handle?.hasPointerCapture(drag.id)) handle.releasePointerCapture(drag.id);
  if (controls) controls.enabled = mirrorAdjust.adjusting ? true : mirrorAdjust.controlsEnabled;
}

function bindMirrorAdjustHandle() {
  const handle = document.getElementById("mirror-center-handle");
  if (!handle || mirrorAdjust.boundHandle === handle) return;
  mirrorAdjust.boundHandle = handle;
  handle.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || !mirrorAdjust.adjusting) return;
    const frame = mirrorAdjustFrame();
    if (!frame?.draggable) return;
    event.stopImmediatePropagation();
    event.preventDefault();
    // A camera-facing plane containing model X is stable until X points toward the camera.
    const normal = frame.view.clone().addScaledVector(frame.axis, -frame.view.dot(frame.axis)).normalize();
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, frame.world);
    const startHit = intersectDragPlane(event.clientX,event.clientY,plane);
    if (!startHit) return;
    mirrorAdjust.drag = {id:event.pointerId,start:brush.mirrorCenter,width:mirrorAdjust.referenceWidth,startHit,plane,
      inverse:new THREE.Matrix4().copy(currentGroup.matrixWorld).invert()};
    handle.setPointerCapture(event.pointerId);
    if (controls) controls.enabled = false;
  });
  handle.addEventListener("pointermove", (event) => {
    const drag = mirrorAdjust.drag;
    if (!drag || drag.id !== event.pointerId) return;
    event.stopImmediatePropagation();
    event.preventDefault();
    const hit = intersectDragPlane(event.clientX,event.clientY,drag.plane);
    if (!hit) return;
    const delta = hit.applyMatrix4(drag.inverse).sub(drag.startHit.clone().applyMatrix4(drag.inverse));
    setBrushOptions({mirrorCenter:drag.start+delta.x/drag.width});
  });
  handle.addEventListener("pointerup", (event) => {
    if (mirrorAdjust.drag?.id !== event.pointerId) return;
    event.stopImmediatePropagation();
    event.preventDefault();
    mirrorEndDrag(false);
  });
  handle.addEventListener("pointercancel", () => mirrorEndDrag(true));
  handle.addEventListener("lostpointercapture", () => mirrorEndDrag(true));
  handle.addEventListener("keydown", (event) => {
    if (!mirrorAdjust.adjusting || !["ArrowLeft","ArrowRight"].includes(event.key)) return;
    event.preventDefault();event.stopImmediatePropagation();
    const direction = event.key === "ArrowLeft" ? -1 : 1;
    setBrushOptions({mirrorCenter:brush.mirrorCenter+direction*(event.shiftKey?0.05:0.01)});
  });
  window.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !mirrorAdjust.adjusting) return;
    if (document.querySelector(".models-modal-overlay:not([hidden]), .cutout-modal-overlay:not([hidden])")) return;
    event.preventDefault();event.stopImmediatePropagation();
    if (mirrorAdjust.drag) mirrorEndDrag(true);
    else {
      const menu = document.getElementById("mirror-center-menu");
      if (menu?.open) menu.open = false;
      else setMirrorAdjusting(false);
    }
  }, {capture:true});
  window.addEventListener("blur", () => mirrorEndDrag(true));
}

function setMirrorAdjusting(on) {
  const next = !!on && !!mirrorAdjustFrame();
  if (next === mirrorAdjust.adjusting) return getMirrorAdjustState();
  mirrorEndDrag(true);
  if (next) {
    mirrorAdjust.controlsEnabled = controls ? controls.enabled : true;
    mirrorAdjust.adjusting = true;
    if (controls) controls.enabled = true;
    if (!brush.mirrorX) setBrushOptions({mirrorX:true});
    if (brushRing) brushRing.visible = false;
  } else {
    mirrorAdjust.adjusting = false;
    if (controls) controls.enabled = mirrorAdjust.controlsEnabled;
    disposeMirrorAdjustGuide();
    refreshBrushCursor();
  }
  refreshMirrorAdjust();
  return getMirrorAdjustState();
}

function tickMirrorAdjust() {
  bindMirrorAdjustHandle();
  const handle = document.getElementById("mirror-center-handle");
  const value = document.getElementById("mirror-center-value");
  if (!mirrorAdjust.adjusting) {
    if (handle) handle.hidden = true;
    if (value) value.hidden = true;
    if (mirrorAdjust.group) mirrorAdjust.group.visible = false;
    return;
  }
  const frame = mirrorAdjustFrame();
  if (!frame || !brush.mirrorX) {
    setMirrorAdjusting(false);
    return;
  }
  if (handle) handle.hidden = !(mirrorAdjust.adjusting && frame?.draggable);
  if (value) value.hidden = !(mirrorAdjust.adjusting && frame?.visible);
  if (mirrorAdjust.adjusting && frame) {
    syncMirrorAdjustGuide(frame);
    if (brushRing) brushRing.visible = false;
    const parent = (handle || value)?.parentElement;
    const rect = parent?.getBoundingClientRect();
    if (rect) {
      if (handle) {
        handle.style.left = `${frame.x-rect.left}px`;
        handle.style.top = `${frame.y-rect.top}px`;
        handle.style.transform = `translate(-50%,-50%) rotate(${frame.angle*180/Math.PI}deg)`;
      }
      if (value) {
        value.textContent = String(Number(brush.mirrorCenter.toFixed(3)));
        const halfWidth = value.offsetWidth * 0.5;
        const x = Math.max(frame.rect.left + halfWidth + 4, Math.min(frame.rect.right - halfWidth - 4, frame.x));
        const y = Math.max(frame.rect.top + value.offsetHeight + 4, frame.y - 20);
        value.style.left = `${x-rect.left}px`;
        value.style.top = `${y-rect.top}px`;
      }
    }
  } else if (mirrorAdjust.group) mirrorAdjust.group.visible = false;
  notifyMirrorAdjust();
}

function refreshMirrorAdjust() {
  tickMirrorAdjust();
  if (!mirrorAdjust.adjusting) notifyMirrorAdjust();
}
