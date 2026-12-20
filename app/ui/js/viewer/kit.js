/* ==== VIEW-KIT: ViewKit ====
   The stateless Three.js helpers shared by the studio's 3D view (viewer/*.js) and Stage3D (stage3d.js):
   backdrop presets, lights, floor, contact shadow, wiggle physics, PS1 / material shaders, glTF loading
   and clip seeking. Needs only three.min.js and GLTFLoader.js, so it also loads on its own (a plugin
   page). The helpers stay top-level functions, so the viewer's files call them by their bare names;
   they never touch the viewer's singletons (renderer, originalMaterials, ...): pass those in. */

// ---- Wiggle rig (from viewer/state.js): the PS1 snap / wiggle uniforms and spring state of one model
function createWiggleRig(ps1Uniform) {
  const uPs1Snap = ps1Uniform || { value: 0.0 };
  return {
    uniforms: {
      uPs1Snap,
      uWiggleTime: { value: 0.0 },
      uWiggleActive: { value: 1.0 },
      uWiggleSway: { value: 1.0 },
      uWiggleBreezeScale: { value: 1.0 },
      uWiggleHeatmap: { value: 0.0 },
      uWiggleHeadPivot: { value: new THREE.Vector3(0, 1.6, 0) },
      uWiggleHipsPivot: { value: new THREE.Vector3(0, 0.92, 0) },
      uWiggleHeadDisp: { value: new THREE.Vector3() },
      uWiggleHeadRot: { value: new THREE.Vector3() },
      uWiggleHipsDisp: { value: new THREE.Vector3() },
      uWiggleHipsRot: { value: new THREE.Vector3() },
    },
    phys: {
      hasPrev: false,
      prevHeadPos: new THREE.Vector3(),
      prevHeadQuat: new THREE.Quaternion(),
      prevHipsPos: new THREE.Vector3(),
      prevHipsQuat: new THREE.Quaternion(),
      headDisp: new THREE.Vector3(),
      headVel: new THREE.Vector3(),
      headRotDisp: new THREE.Vector3(),
      headRotVel: new THREE.Vector3(),
      hipsDisp: new THREE.Vector3(),
      hipsVel: new THREE.Vector3(),
      hipsRotDisp: new THREE.Vector3(),
      hipsRotVel: new THREE.Vector3(),
      tmpHeadPos: new THREE.Vector3(),
      tmpHeadQuat: new THREE.Quaternion(),
      tmpHipsPos: new THREE.Vector3(),
      tmpHipsQuat: new THREE.Quaternion(),
      tmpOmega: new THREE.Vector3(),
      tmpTarget: new THREE.Vector3(),
      headBone: null,
      hipsBone: null,
    },
  };
}

// ---- Look (from viewer/core.js): backdrop presets, lights, floor and contact shadow
const BACKDROP_PRESETS = {
  workshop: {
    bg: "radial-gradient(ellipse 75% 65% at 50% 35%, #2a2427 0%, #1d191b 55%, #161314 100%)",
    floor: "mat",
    mat: "#22433a",
    grid2: "#2c5548",
    grid: "#4a8571",
    gridAlpha: 0.65,
    axisX: "#e5484d",
    axisZ: "#3e8bff",
    rim: "#fff1dc",
    shadow: 0.6,
  },
  studio: {
    bg: "radial-gradient(ellipse 75% 65% at 50% 35%, #4a4a4c 0%, #3b3b3d 55%, #2e2e30 100%)",
    floor: "grid",
    mat: "#3b3b3d",
    grid: "#7a7a7e",
    grid2: "#535357",
    gridAlpha: 0.85,
    axisX: "#e5484d",
    axisZ: "#3e8bff",
    rim: "#ffffff",
    shadow: 0.45,
  },
  night: {
    bg: "radial-gradient(ellipse 80% 70% at 50% 30%, #121a3a 0%, #0a0f24 55%, #070a18 100%)",
    floor: "grid",
    mat: "#0a0f24",
    grid: "#38bdf8",
    grid2: "#1e293b",
    gridAlpha: 0.65,
    axisX: "#e5484d",
    axisZ: "#3e8bff",
    rim: "#c9dcff",
    shadow: 0.6,
  },
};

function resolveBackdropLook(name) {
  if (/^#/.test(name)) return { ...BACKDROP_PRESETS.studio, bg: name };
  return BACKDROP_PRESETS[name] || BACKDROP_PRESETS.workshop;
}

function linColor(hex) {
  const c = new THREE.Color(hex);
  if (typeof c.convertSRGBToLinear === "function") c.convertSRGBToLinear();
  return c;
}

function createStudioLights(targetScene, rimHex = "#ffffff") {
  const amb = new THREE.AmbientLight(0xffffff, 0.72);
  const key = new THREE.DirectionalLight(0xffffff, 0.85);
  key.position.set(3, 5, 4);
  const rim = new THREE.DirectionalLight(0xffffff, 0.35);
  rim.position.set(-4, 2, -4);
  rim.color = linColor(rimHex);
  if (targetScene) targetScene.add(amb, key, rim);
  return { ambient: amb, key, rim };
}

function disposeFloorGroup(group) {
  if (!group) return;
  while (group.children.length) {
    const ch = group.children.pop();
    if (ch.geometry) ch.geometry.dispose();
    if (ch.material) {
      if (ch.material.map) ch.material.map.dispose();
      ch.material.dispose();
    }
  }
}

function computeBoundsFloorSize(box) {
  if (!box || box.isEmpty()) return 3.0;
  const sz = box.getSize(new THREE.Vector3());
  const maxHoriz = Math.max(
    Math.abs(box.min.x), Math.abs(box.max.x),
    Math.abs(box.min.z), Math.abs(box.max.z),
    sz.y * 0.45
  );
  const need = maxHoriz * 2 * 1.45;
  if (need <= 3.0) return 3.0;
  const steps = [4, 6, 8, 10, 12, 16, 20, 25, 30, 40, 50, 60, 80, 100, 160, 200, 300, 400];
  for (const s of steps) {
    if (need <= s) return s;
  }
  return 400;
}

function makeMatTexture(base, minor, major, cells = 30, repeat = 1, targetRenderer) {
  const N = 512;
  const cv = document.createElement("canvas");
  cv.width = cv.height = N;
  const g = cv.getContext("2d");
  g.fillStyle = base;
  g.fillRect(0, 0, N, N);
  const step = N / cells;
  for (let i = 0; i <= cells; i++) {
    const isMajor = i % 5 === 0;
    g.fillStyle = isMajor ? major : minor;
    const w = isMajor ? 3 : 1;
    const p = Math.round(i * step) - (isMajor ? 1 : 0);
    g.fillRect(p, 0, w, N);
    g.fillRect(0, p, N, w);
  }
  const tex = new THREE.CanvasTexture(cv);
  if (repeat > 1) {
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(repeat, repeat);
  }
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  if ("encoding" in tex) tex.encoding = THREE.sRGBEncoding;
  if (targetRenderer && targetRenderer.capabilities) tex.anisotropy = Math.min(8, targetRenderer.capabilities.getMaxAnisotropy());
  return tex;
}

function buildFloorInto(group, size, look, targetRenderer) {
  if (!group) return;
  disposeFloorGroup(group);
  if (look.floor === "mat") {
    // Keep crisp metric divisions as the mat expands for buildings / vehicles:
    // 3m -> 10cm/50cm (1 tile); <=16m -> 20cm/1m; <=60m -> 50cm/2.5m; >60m -> 2m/10m
    let cells = 30;
    let repeat = 1;
    if (size > 3 && size <= 16) {
      cells = 10;
      repeat = Math.max(2, Math.round(size / 2));
    } else if (size > 16 && size <= 60) {
      cells = 10;
      repeat = Math.max(3, Math.round(size / 5));
    } else if (size > 60) {
      cells = 10;
      repeat = Math.max(4, Math.round(size / 20));
    }
    const tex = makeMatTexture(look.mat || "#2f5d4c", look.grid2 || "#3c6e5b", look.grid || "#5c9a80", cells, repeat, targetRenderer);
    const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.95, depthWrite: false });
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(size, size), mat);
    plane.rotation.x = -Math.PI / 2;
    plane.position.y = -0.002;
    plane.renderOrder = -2;
    group.add(plane);
  } else {
    const divs = size <= 3 ? 15 : size <= 20 ? Math.round(size * 2) : Math.min(60, Math.round(size));
    const grid = new THREE.GridHelper(size, divs, linColor(look.grid || "#38bdf8"), linColor(look.grid2 || "#1e293b"));
    grid.material.transparent = true;
    grid.material.opacity = Number(look.gridAlpha) || 0.65;
    group.add(grid);
  }
  // Axis lines through the origin: red X, blue Z (the "facing +Z" export convention)
  const half = size / 2;
  const axes = [
    [look.axisX || "#e5484d", [-half, 0.001, 0, half, 0.001, 0]],
    [look.axisZ || "#3e8bff", [0, 0.001, -half, 0, 0.001, half]],
  ];
  axes.forEach(([col, arr]) => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(arr), 3));
    const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: linColor(col), transparent: true, opacity: 0.85 }));
    group.add(line);
  });
}

function createContactShadow(opacity = 0.55) {
  const N = 64;
  const cv = document.createElement("canvas");
  cv.width = cv.height = N;
  const g = cv.getContext("2d");
  const grd = g.createRadialGradient(N / 2, N / 2, 0, N / 2, N / 2, N / 2);
  grd.addColorStop(0, "rgba(0,0,0,1)");
  grd.addColorStop(0.55, "rgba(0,0,0,0.55)");
  grd.addColorStop(1, "rgba(0,0,0,0)");
  g.fillStyle = grd;
  g.fillRect(0, 0, N, N);
  const mat = new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(cv), transparent: true, opacity, depthWrite: false });
  const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), mat);
  m.rotation.x = -Math.PI / 2;
  m.position.y = 0.003;
  m.renderOrder = -1;
  m.visible = false;
  return m;
}

function fitContactShadow(shadowMesh, box) {
  if (!shadowMesh) return;
  if (!box || box.isEmpty()) {
    shadowMesh.visible = false;
    return;
  }
  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());
  // The feet's footprint, not the T-pose arm span
  const w = Math.max(0.25, Math.min(size.x * 0.45, size.y * 0.32));
  const d = Math.max(0.2, Math.min(size.z * 1.3, size.y * 0.22));
  shadowMesh.scale.set(w, d, 1);
  shadowMesh.position.set(center.x, 0.003, center.z);
  shadowMesh.visible = true;
}

// Paint-camera angles (engine convention, three.js y-up, front +Z): the camera sits at
// (sin(az)·cos(el), sin(el), cos(az)·cos(el)) from the model centre, looking at it.
function paintCamDir(elev, azim) {
  const el = THREE.MathUtils.degToRad(Number(elev) || 0);
  const az = THREE.MathUtils.degToRad(Number(azim) || 0);
  return new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
}

// ---- Wiggle spring physics (from viewer/core.js)
function resetWiggleRig(rig) {
  if (!rig) return;
  const { phys, uniforms } = rig;
  phys.hasPrev = false;
  phys.headDisp.set(0, 0, 0);
  phys.headVel.set(0, 0, 0);
  phys.headRotDisp.set(0, 0, 0);
  phys.headRotVel.set(0, 0, 0);
  phys.hipsDisp.set(0, 0, 0);
  phys.hipsVel.set(0, 0, 0);
  phys.hipsRotDisp.set(0, 0, 0);
  phys.hipsRotVel.set(0, 0, 0);
  uniforms.uWiggleHeadDisp.value.set(0, 0, 0);
  uniforms.uWiggleHeadRot.value.set(0, 0, 0);
  uniforms.uWiggleHipsDisp.value.set(0, 0, 0);
  uniforms.uWiggleHipsRot.value.set(0, 0, 0);
  uniforms.uWiggleBreezeScale.value = 1.0;
}

function quatWorldAngularVelocity(prevQ, currQ, dt, outVec) {
  let cx = currQ.x;
  let cy = currQ.y;
  let cz = currQ.z;
  let cw = currQ.w;
  if (prevQ.x * cx + prevQ.y * cy + prevQ.z * cz + prevQ.w * cw < 0) {
    cx = -cx;
    cy = -cy;
    cz = -cz;
    cw = -cw;
  }
  const px = -prevQ.x;
  const py = -prevQ.y;
  const pz = -prevQ.z;
  const pw = prevQ.w;
  const dqx = cw * px + cx * pw + cy * pz - cz * py;
  const dqy = cw * py - cx * pz + cy * pw + cz * px;
  const dqz = cw * pz + cx * py - cy * px + cz * pw;
  const dqw = cw * pw - cx * px - cy * py - cz * pz;
  const sinHalf = Math.hypot(dqx, dqy, dqz);
  if (sinHalf > 1e-6 && dt > 1e-5) {
    const angle = 2.0 * Math.atan2(sinHalf, Math.max(-1, Math.min(1, dqw)));
    const scale = angle / (sinHalf * dt);
    outVec.set(dqx * scale, dqy * scale, dqz * scale);
  } else {
    outVec.set(0, 0, 0);
  }
  prevQ.set(cx, cy, cz, cw);
  return outVec;
}

function softCapVec3(vec, maxMag) {
  const len = vec.length();
  if (len <= 1e-6) return vec;
  const capped = Math.tanh(len / maxMag) * maxMag;
  return vec.multiplyScalar(capped / len);
}

function stepVec3Spring(disp, vel, target, stiffness, damping, dt, maxMag) {
  softCapVec3(target, maxMag);
  const subDt = dt * 0.5;
  for (let s = 0; s < 2; s++) {
    const ax = (target.x - disp.x) * stiffness - vel.x * damping;
    const ay = (target.y - disp.y) * stiffness - vel.y * damping;
    const az = (target.z - disp.z) * stiffness - vel.z * damping;
    vel.x += ax * subDt;
    vel.y += ay * subDt;
    vel.z += az * subDt;
    disp.x += vel.x * subDt;
    disp.y += vel.y * subDt;
    disp.z += vel.z * subDt;
  }
  const dLen = disp.length();
  const hardCap = maxMag * 1.45;
  if (dLen > hardCap) disp.multiplyScalar(hardCap / dLen);
}

function stepWiggleRig(rig, group, delta, enabled, timeRate = 1.0) {
  const dt = Math.min(Math.max(delta || 0, 0), 0.05);
  if (!enabled || !group || !rig) {
    resetWiggleRig(rig);
    return;
  }
  const { phys, uniforms } = rig;
  uniforms.uWiggleTime.value += dt * timeRate;

  group.updateMatrixWorld(true);
  const headPos = phys.tmpHeadPos;
  const headQuat = phys.tmpHeadQuat;
  const hipsPos = phys.tmpHipsPos;
  const hipsQuat = phys.tmpHipsQuat;

  if (phys.headBone) {
    headPos.setFromMatrixPosition(phys.headBone.matrixWorld);
    phys.headBone.getWorldQuaternion(headQuat);
  } else {
    headPos.set(0, 1.6, 0).applyMatrix4(group.matrixWorld);
    group.getWorldQuaternion(headQuat);
  }

  if (phys.hipsBone) {
    hipsPos.setFromMatrixPosition(phys.hipsBone.matrixWorld);
    phys.hipsBone.getWorldQuaternion(hipsQuat);
  } else {
    hipsPos.set(0, 0.92, 0).applyMatrix4(group.matrixWorld);
    group.getWorldQuaternion(hipsQuat);
  }

  uniforms.uWiggleHeadPivot.value.copy(headPos);
  uniforms.uWiggleHipsPivot.value.copy(hipsPos);

  if (!phys.hasPrev || dt <= 1e-5) {
    phys.prevHeadPos.copy(headPos);
    phys.prevHeadQuat.copy(headQuat);
    phys.prevHipsPos.copy(hipsPos);
    phys.prevHipsQuat.copy(hipsQuat);
    phys.hasPrev = true;
    return;
  }

  // 1. Head linear + angular spring-damper (ears, bangs, side-locks, upper hair)
  const hvx = (headPos.x - phys.prevHeadPos.x) / dt;
  const hvy = (headPos.y - phys.prevHeadPos.y) / dt;
  const hvz = (headPos.z - phys.prevHeadPos.z) / dt;
  phys.prevHeadPos.copy(headPos);
  const headOmega = quatWorldAngularVelocity(phys.prevHeadQuat, headQuat, dt, phys.tmpOmega);

  const linGain = 0.15;
  const angGain = 0.24;
  const headStiff = 115.0;
  const headDamp = 8.4;
  const hipsStiff = 98.0;
  const hipsDamp = 7.6;

  phys.tmpTarget.set(-hvx * linGain, -hvy * linGain * 1.25, -hvz * linGain);
  stepVec3Spring(phys.headDisp, phys.headVel, phys.tmpTarget, headStiff, headDamp, dt, 0.095);

  phys.tmpTarget.set(-headOmega.x * angGain, -headOmega.y * angGain, -headOmega.z * angGain);
  stepVec3Spring(phys.headRotDisp, phys.headRotVel, phys.tmpTarget, headStiff, headDamp, dt, 0.42);

  // 2. Hips linear + angular spring-damper (tail, skirt, coat hem)
  const pvx = (hipsPos.x - phys.prevHipsPos.x) / dt;
  const pvy = (hipsPos.y - phys.prevHipsPos.y) / dt;
  const pvz = (hipsPos.z - phys.prevHipsPos.z) / dt;
  phys.prevHipsPos.copy(hipsPos);
  const hipsOmega = quatWorldAngularVelocity(phys.prevHipsQuat, hipsQuat, dt, phys.tmpOmega);

  phys.tmpTarget.set(-pvx * linGain, -pvy * linGain * 1.3, -pvz * linGain);
  stepVec3Spring(phys.hipsDisp, phys.hipsVel, phys.tmpTarget, hipsStiff, hipsDamp, dt, 0.105);

  phys.tmpTarget.set(-hipsOmega.x * angGain, -hipsOmega.y * angGain * 1.2, -hipsOmega.z * angGain);
  stepVec3Spring(phys.hipsRotDisp, phys.hipsRotVel, phys.tmpTarget, hipsStiff, hipsDamp, dt, 0.46);

  uniforms.uWiggleHeadDisp.value.copy(phys.headDisp);
  uniforms.uWiggleHeadRot.value.copy(phys.headRotDisp);
  uniforms.uWiggleHipsDisp.value.copy(phys.hipsDisp);
  uniforms.uWiggleHipsRot.value.copy(phys.hipsRotDisp);

  // Duck subtle ambient breeze when real bone motion is active so physics bounce reads crisply
  const motionMag =
    phys.headDisp.length() * 8.0 +
    phys.headRotDisp.length() * 1.6 +
    phys.hipsDisp.length() * 8.0 +
    phys.hipsRotDisp.length() * 1.6;
  const targetBreeze = Math.max(0.3, 1.0 - Math.min(0.7, motionMag));
  uniforms.uWiggleBreezeScale.value += (targetBreeze - uniforms.uWiggleBreezeScale.value) * Math.min(1, dt * 8.0);
}

// ---- Dispose helpers (from viewer/core.js): origMap holds a node's original material, if any
function disposeMaterial(mat) {
  if (!mat) return;
  const texKeys = ["map", "normalMap", "roughnessMap", "metalnessMap", "emissiveMap", "aoMap"];
  for (const key of texKeys) {
    if (mat[key] && typeof mat[key].dispose === "function") {
      mat[key].dispose();
    }
  }
  if (typeof mat.dispose === "function") mat.dispose();
}

function disposeObject3D(obj, origMap) {
  if (!obj) return;
  const mats = new Set();
  obj.traverse((node) => {
    if (node.geometry && typeof node.geometry.dispose === "function") {
      node.geometry.dispose();
    }
    if (node.material) {
      if (Array.isArray(node.material)) {
        node.material.forEach((m) => mats.add(m));
      } else {
        mats.add(node.material);
      }
    }
    const orig = origMap && typeof origMap.get === "function" ? origMap.get(node) : null;
    if (orig) mats.add(orig);
  });
  mats.forEach(disposeMaterial);
}

// ---- Materials (from viewer/core.js): texture filtering, the PS1 snap / wiggle shader, material modes
function applyTextureFilterTo(tex, useNearest) {
  if (!tex) return;
  if (useNearest) {
    tex.magFilter = THREE.NearestFilter;
    tex.minFilter = THREE.NearestFilter;
    tex.generateMipmaps = false;
    tex.anisotropy = 1;
  } else {
    // Disable mipmap pyramid to prevent distant UV-gutter color spill across chart borders.
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    tex.anisotropy = 1;
  }
  tex.needsUpdate = true;
}

function attachPs1WiggleShader(mat, uniforms, extraPatchFn = null, cacheTag = "ps1_wiggle_v2") {
  if (!mat || !uniforms) return;
  mat.userData = mat.userData || {};
  if (mat.userData._ps1SnapHooked) return;
  mat.userData._ps1SnapHooked = true;
  const prevCacheKey =
    typeof mat.customProgramCacheKey === "function"
      ? mat.customProgramCacheKey.bind(mat)
      : null;
  mat.customProgramCacheKey = () =>
    (prevCacheKey ? prevCacheKey() + ":" : "") + cacheTag;
  const prevCompile = mat.onBeforeCompile;
  mat.onBeforeCompile = (shader, r) => {
    if (typeof prevCompile === "function") prevCompile.call(mat, shader, r);
    shader.uniforms.uPs1Snap = uniforms.uPs1Snap;
    shader.uniforms.uWiggleTime = uniforms.uWiggleTime;
    shader.uniforms.uWiggleActive = uniforms.uWiggleActive;
    shader.uniforms.uWiggleSway = uniforms.uWiggleSway;
    shader.uniforms.uWiggleBreezeScale = uniforms.uWiggleBreezeScale;
    shader.uniforms.uWiggleHeatmap = uniforms.uWiggleHeatmap;
    shader.uniforms.uWiggleHeadPivot = uniforms.uWiggleHeadPivot;
    shader.uniforms.uWiggleHipsPivot = uniforms.uWiggleHipsPivot;
    shader.uniforms.uWiggleHeadDisp = uniforms.uWiggleHeadDisp;
    shader.uniforms.uWiggleHeadRot = uniforms.uWiggleHeadRot;
    shader.uniforms.uWiggleHipsDisp = uniforms.uWiggleHipsDisp;
    shader.uniforms.uWiggleHipsRot = uniforms.uWiggleHipsRot;
    if (typeof extraPatchFn === "function") extraPatchFn(shader, r);

    if (!shader.vertexShader.includes("uPs1Snap")) {
      shader.vertexShader =
        "attribute vec3 _wiggle;\n" +
        "uniform float uPs1Snap;\n" +
        "uniform float uWiggleTime;\n" +
        "uniform float uWiggleActive;\n" +
        "uniform float uWiggleSway;\n" +
        "uniform float uWiggleBreezeScale;\n" +
        "uniform vec3 uWiggleHeadPivot;\n" +
        "uniform vec3 uWiggleHipsPivot;\n" +
        "uniform vec3 uWiggleHeadDisp;\n" +
        "uniform vec3 uWiggleHeadRot;\n" +
        "uniform vec3 uWiggleHipsDisp;\n" +
        "uniform vec3 uWiggleHipsRot;\n" +
        "varying float vWiggleFlex;\n" +
        shader.vertexShader.replace(
          "#include <project_vertex>",
          "vWiggleFlex = clamp(_wiggle.x, 0.0, 1.0);\n" +
            "vec4 wigWorldPos = modelMatrix * vec4(transformed, 1.0);\n" +
            "#ifdef USE_INSTANCING\n" +
            "  wigWorldPos = modelMatrix * instanceMatrix * vec4(transformed, 1.0);\n" +
            "#endif\n" +
            "if (uWiggleActive > 0.5 && vWiggleFlex > 0.001) {\n" +
            "  float wigCurve = mix(vWiggleFlex, vWiggleFlex * vWiggleFlex, 0.30);\n" +
            "  float wigSpanY = max(0.15, uWiggleHeadPivot.y - uWiggleHipsPivot.y);\n" +
            "  float wigHeadBlend = smoothstep(\n" +
            "    uWiggleHipsPivot.y + wigSpanY * 0.25,\n" +
            "    uWiggleHeadPivot.y - wigSpanY * 0.15,\n" +
            "    wigWorldPos.y\n" +
            "  );\n" +
            "  vec3 wigHeadMotion = uWiggleHeadDisp + cross(uWiggleHeadRot, wigWorldPos.xyz - uWiggleHeadPivot);\n" +
            "  vec3 wigHipsMotion = uWiggleHipsDisp + cross(uWiggleHipsRot, wigWorldPos.xyz - uWiggleHipsPivot);\n" +
            "  vec3 wigInertia = mix(wigHipsMotion, wigHeadMotion, wigHeadBlend) * wigCurve;\n" +
            "  float wigSwayAmp = max(_wiggle.y, vWiggleFlex * 0.65) * uWiggleSway * uWiggleBreezeScale;\n" +
            "  float wigPhase = _wiggle.z * 6.2831853 + wigWorldPos.y * 5.0 + wigWorldPos.x * 3.5;\n" +
            "  vec3 wigBreeze = vec3(\n" +
            "    sin(uWiggleTime * 2.4 + wigPhase) * 0.006,\n" +
            "    cos(uWiggleTime * 1.8 + wigPhase * 0.8) * 0.0028,\n" +
            "    cos(uWiggleTime * 2.1 + wigPhase * 1.15) * 0.005\n" +
            "  ) * wigSwayAmp;\n" +
            "  vec3 wigDisp = wigInertia + wigBreeze;\n" +
            "  float wigLen = length(wigDisp);\n" +
            "  if (wigLen > 0.16) {\n" +
            "    wigDisp *= (0.16 / wigLen);\n" +
            "  }\n" +
            "  wigWorldPos.xyz += wigDisp;\n" +
            "}\n" +
            "vec4 mvPosition = viewMatrix * wigWorldPos;\n" +
            "gl_Position = projectionMatrix * mvPosition;\n" +
            "if (uPs1Snap > 0.5 && gl_Position.w > 0.0001) {\n" +
            "  vec3 ps1Ndc = gl_Position.xyz / gl_Position.w;\n" +
            "  ps1Ndc.x = floor(uPs1Snap * ps1Ndc.x + 0.5) / uPs1Snap;\n" +
            "  ps1Ndc.y = floor((uPs1Snap * 0.75) * ps1Ndc.y + 0.5) / (uPs1Snap * 0.75);\n" +
            "  gl_Position.xyz = ps1Ndc * gl_Position.w;\n" +
            "}"
        );
    }

    if (!shader.fragmentShader.includes("uWiggleHeatmap")) {
      shader.fragmentShader =
        "uniform float uWiggleHeatmap;\n" +
        "varying float vWiggleFlex;\n" +
        shader.fragmentShader.replace(
          "#include <dithering_fragment>",
          "#include <dithering_fragment>\n" +
            // No wiggle (below the 0.015 "active" threshold) = plain model, no tint.
            "if (uWiggleHeatmap > 0.5 && vWiggleFlex >= 0.015) {\n" +
            "  float wf = clamp(vWiggleFlex, 0.0, 1.0);\n" +
            "  vec3 heatCol;\n" +
            "  if (wf < 0.45) {\n" +
            "    heatCol = mix(vec3(0.08, 0.72, 0.92), vec3(0.98, 0.80, 0.16), clamp((wf - 0.02) / 0.43, 0.0, 1.0));\n" +
            "  } else {\n" +
            "    heatCol = mix(vec3(0.98, 0.80, 0.16), vec3(0.98, 0.36, 0.18), (wf - 0.45) / 0.55);\n" +
            "  }\n" +
            "  float baseLum = dot(gl_FragColor.rgb, vec3(0.299, 0.587, 0.114));\n" +
            "  vec3 shadedBase = mix(gl_FragColor.rgb, vec3(baseLum), 0.55);\n" +
            "  gl_FragColor.rgb = mix(shadedBase, heatCol, 0.76);\n" +
            "}"
        );
    }
  };
  mat.needsUpdate = true;
}

function applyMeshMaterialMode(node, origMap, opts) {
  if (!node || !node.isMesh || node.userData.partsOverlay || node.userData.isOutline) return;
  let stdMat = origMap.get(node);
  if (!stdMat) {
    stdMat = Array.isArray(node.material) ? node.material[0] : node.material;
    if (!stdMat) return;
    origMap.set(node, stdMat);
  }

  stdMat.userData = stdMat.userData || {};
  if (stdMat.userData._origTransparent === undefined) {
    stdMat.userData._origTransparent = !!stdMat.transparent;
    stdMat.userData._origOpacity = stdMat.opacity !== undefined ? stdMat.opacity : 1.0;
  }
  if (stdMat.userData._origSide === undefined) {
    stdMat.userData._origSide = stdMat.side !== undefined ? stdMat.side : THREE.FrontSide;
  }

  const useNearest = !!(opts.nearestFilter || opts.ps1);
  ["map", "emissiveMap", "roughnessMap", "metalnessMap"].forEach((k) => {
    if (stdMat[k]) applyTextureFilterTo(stdMat[k], useNearest);
  });
  const hookShader = (m) => attachPs1WiggleShader(m, opts.uniforms, opts.extraPatchFn, opts.cacheTag);
  hookShader(stdMat);

  // Three.js r128 requires explicit skinning: true on materials attached to SkinnedMesh.
  const needsSkinning = !!(node.isSkinnedMesh || stdMat.skinning);
  const useUnlit = !!(opts.unlit && opts.hasRealTexture !== false);
  const useTransparent = opts.forceTransparent ? true : stdMat.userData._origTransparent;
  const useOpacity = opts.forceTransparent ? opts.forceOpacity : stdMat.userData._origOpacity;
  const hasSideOverride = opts.doubleSided === true || opts.doubleSided === false;
  const useSide = hasSideOverride
    ? (opts.doubleSided ? THREE.DoubleSide : THREE.FrontSide)
    : stdMat.userData._origSide;

  if (opts.noTexture) {
    // Plain lit clay so silhouettes, gaps and topology read clearly without the texture
    const prevMat = node.material;
    const clay = new THREE.MeshStandardMaterial({
      color: 0xb9c2d0,
      roughness: 0.82,
      metalness: 0.0,
      flatShading: true,
      wireframe: !!opts.wireframe,
      side: opts.doubleSided === false ? THREE.FrontSide : THREE.DoubleSide,
      transparent: useTransparent,
      opacity: useOpacity,
      skinning: needsSkinning,
    });
    hookShader(clay);
    node.material = clay;
    if (prevMat && prevMat !== stdMat && typeof prevMat.dispose === "function") {
      prevMat.dispose();
    }
    return;
  }

  if (useUnlit) {
    const prevMat = node.material;
    const basic = new THREE.MeshBasicMaterial({
      map: stdMat.map || null,
      color: stdMat.map
        ? 0xffffff
        : stdMat.color && typeof stdMat.color.clone === "function"
          ? stdMat.color.clone()
          : stdMat.color || 0xcbd5e1,
      vertexColors: !!stdMat.vertexColors,
      wireframe: !!opts.wireframe,
      side: useSide,
      transparent: useTransparent,
      opacity: useOpacity,
      alphaTest: stdMat.alphaTest || 0,
      skinning: needsSkinning,
    });
    if (basic.map) applyTextureFilterTo(basic.map, useNearest);
    hookShader(basic);
    node.material = basic;
    if (prevMat && prevMat !== stdMat && typeof prevMat.dispose === "function") {
      prevMat.dispose();
    }
  } else {
    if (node.material && node.material !== stdMat && typeof node.material.dispose === "function") {
      node.material.dispose();
    }
    stdMat.wireframe = !!opts.wireframe;
    if ("flatShading" in stdMat) stdMat.flatShading = !!opts.flatShading;
    if (needsSkinning) stdMat.skinning = true;
    stdMat.side = useSide;
    stdMat.transparent = useTransparent;
    stdMat.opacity = useOpacity;
    stdMat.needsUpdate = true;
    node.material = stdMat;
  }
}

// ---- glTF scenes (from viewer/loader.js): wiggle attribute, bones, inspection and loading
function ensureMeshWiggleAttribute(mesh) {
  if (!mesh || !mesh.geometry || !mesh.geometry.attributes || !mesh.geometry.attributes.position) {
    return { attr: null, activeVerts: 0 };
  }
  const posAttr = mesh.geometry.attributes.position;
  const rawWig = mesh.geometry.attributes._wiggle || mesh.geometry.attributes._WIGGLE || null;
  const wigArr = new Float32Array(posAttr.count * 3);
  let activeVerts = 0;
  if (rawWig && rawWig.array) {
    const itemSz = rawWig.itemSize || 3;
    for (let i = 0; i < posAttr.count; i++) {
      const wx = rawWig.array[i * itemSz] || 0;
      wigArr[i * 3] = wx;
      wigArr[i * 3 + 1] = itemSz > 1 ? rawWig.array[i * itemSz + 1] || 0 : 0;
      wigArr[i * 3 + 2] = itemSz > 2 ? rawWig.array[i * itemSz + 2] || 0 : 0;
      if (wx > 0.02) activeVerts++;
    }
  }
  const wigAttr = new THREE.BufferAttribute(wigArr, 3);
  mesh.geometry.setAttribute("_wiggle", wigAttr);
  return { attr: wigAttr, activeVerts };
}

function cleanBoneToken(raw) {
  return String(raw || "")
    .replace(/^.*[:|]/, "")
    .replace(/^mixamorig[:0-9_]*/i, "")
    .replace(/^j_bip_[clr]_/i, "")
    .trim();
}

function findWiggleBones(orderedBones) {
  let headBone = null;
  let hipsBone = null;
  const list = Array.isArray(orderedBones) ? orderedBones : [];
  for (const b of list) {
    const tok = cleanBoneToken(b.name);
    if (!headBone && /^head$/i.test(tok)) {
      headBone = b;
    } else if (!hipsBone && /^(hips|pelvis)$/i.test(tok)) {
      hipsBone = b;
    }
  }
  if (!headBone) {
    for (const b of list) {
      if (/^neck$/i.test(cleanBoneToken(b.name))) {
        headBone = b;
        break;
      }
    }
  }
  if (!hipsBone && list.length > 0) {
    hipsBone = list[0];
  }
  return { headBone, hipsBone };
}

function findNamedBone(bones, name) {
  const want = String(name || "").trim();
  if (!want || !Array.isArray(bones) || !bones.length) return null;
  for (const b of bones) {
    if (b && b.name === want) return b;
  }
  const wantLow = want.toLowerCase();
  for (const b of bones) {
    if (b && String(b.name || "").toLowerCase() === wantLow) return b;
  }
  const wantClean = cleanBoneToken(want).toLowerCase();
  if (wantClean) {
    for (const b of bones) {
      if (b && cleanBoneToken(b.name).toLowerCase() === wantClean) return b;
    }
  }
  return null;
}

function captureRestPose(root) {
  if (!root || typeof root.traverse !== "function") return;
  root.traverse((n) => {
    if (!n || !n.position || !n.quaternion || !n.scale) return;
    if (!n.userData) n.userData = {};
    n.userData._restPose = {
      pos: n.position.clone(),
      quat: n.quaternion.clone(),
      scale: n.scale.clone(),
    };
  });
}

function inspectGltfScene(root, origMap, opts = {}) {
  captureRestPose(root);
  let verts = 0;
  let tris = 0;
  let hasEmbeddedNearest = false;
  let hadEmbeddedMap = false;
  let activeWiggleVerts = 0;
  const boneSet = new Set();
  let primarySkeletonBones = null;

  root.traverse((n) => {
    if (n.isSkinnedMesh) {
      if (n.skeleton && Array.isArray(n.skeleton.bones)) {
        if (!primarySkeletonBones && n.skeleton.bones.length > 0) {
          primarySkeletonBones = n.skeleton.bones;
        }
        n.skeleton.bones.forEach((b) => boneSet.add(b));
      }
    } else if (n.isBone) {
      boneSet.add(n);
    }

    if (n.isMesh && n.geometry) {
      const pos = n.geometry.attributes.position;
      if (pos) verts += pos.count;
      if (n.geometry.index) {
        tris += n.geometry.index.count / 3;
      } else if (pos) {
        tris += pos.count / 3;
      }
      if (opts.ensureWiggle) {
        activeWiggleVerts += ensureMeshWiggleAttribute(n).activeVerts;
      }
      const matList = Array.isArray(n.material) ? n.material : [n.material];
      for (const m of matList) {
        if (!m) continue;
        for (const k of ["map", "emissiveMap", "roughnessMap", "metalnessMap"]) {
          const t = m[k];
          if (t && (t.magFilter === THREE.NearestFilter || t.minFilter === THREE.NearestFilter)) {
            hasEmbeddedNearest = true;
          }
        }
      }
      const mat = matList[0];
      if (mat && mat.map) {
        hadEmbeddedMap = true;
      } else {
        n.material = new THREE.MeshStandardMaterial({
          color: 0x94a3b8,
          roughness: 0.55,
          metalness: 0.08,
          skinning: !!n.isSkinnedMesh,
        });
      }
      if (origMap && typeof origMap.set === "function") origMap.set(n, n.material);
    }
  });

  const orderedBones =
    primarySkeletonBones && primarySkeletonBones.length > 0
      ? primarySkeletonBones.slice()
      : Array.from(boneSet);
  return {
    verts: Math.round(verts),
    tris: Math.round(tris),
    hasEmbeddedNearest,
    hadEmbeddedMap,
    boneCount: boneSet.size,
    orderedBones,
    activeWiggleVerts,
  };
}

async function loadGltfSource(src) {
  const loader = new THREE.GLTFLoader();
  if (typeof src === "string") {
    return new Promise((resolve, reject) => loader.load(src, resolve, undefined, reject));
  }
  let buf = src;
  if (typeof Blob !== "undefined" && src instanceof Blob) {
    buf = await src.arrayBuffer();
  } else if (ArrayBuffer.isView(src)) {
    buf = src.buffer.slice(src.byteOffset, src.byteOffset + src.byteLength);
  }
  if (buf instanceof ArrayBuffer) {
    return new Promise((resolve, reject) => loader.parse(buf, "", resolve, reject));
  }
  throw new Error("Stage3D: expected a GLB URL string or ArrayBuffer");
}

// ---- Clips
function resetSkinnedPose(group) {
  if (!group) return;
  let restoredAny = false;
  const skinned = [];
  group.traverse((n) => {
    const rp = n && n.userData && n.userData._restPose;
    if (rp) {
      if (n.position && rp.pos) n.position.copy(rp.pos);
      if (n.quaternion && rp.quat) n.quaternion.copy(rp.quat);
      if (n.scale && rp.scale) n.scale.copy(rp.scale);
      n.matrixWorldNeedsUpdate = true;
      restoredAny = true;
    }
    if (n && n.isSkinnedMesh) skinned.push(n);
  });
  if (!restoredAny) {
    for (const n of skinned) {
      if (typeof n.pose === "function") n.pose();
    }
  }
  if (typeof group.updateMatrixWorld === "function") group.updateMatrixWorld(true);
  for (const n of skinned) {
    if (n.skeleton && typeof n.skeleton.update === "function") n.skeleton.update();
    if (typeof n.updateMatrixWorld === "function") n.updateMatrixWorld(true);
  }
}

// A clip's data (the joint tracks clips.get returns) as a clip that plays on `group`, or null when nothing in it fits.
function buildClip(group, clipData) {
  if (!group || !clipData || typeof clipData !== "object") return null;
  const fps = Number(clipData.fps) > 0 ? Number(clipData.fps) : 30;
  const joints = clipData.joints && typeof clipData.joints === "object" ? clipData.joints : {};
  const rootTrack = Array.isArray(clipData.root) ? clipData.root : null;

  // Collect frame count from root or first joint track.
  let nFrames = rootTrack ? rootTrack.length : 0;
  if (!nFrames) {
    for (const k of Object.keys(joints)) {
      const tr = joints[k];
      if (tr && Array.isArray(tr.r) && tr.r.length) { nFrames = tr.r.length; break; }
      if (tr && Array.isArray(tr.t) && tr.t.length) { nFrames = tr.t.length; break; }
    }
  }
  if (nFrames < 2) return null;

  const times = new Float32Array(nFrames);
  for (let i = 0; i < nFrames; i++) times[i] = i / fps;

  // Build lookup of objects by exact name, GLTFLoader-sanitized name, bare (without mixamorig: or mixamorig), and lowercase.
  // GLTFLoader runs THREE.PropertyBinding.sanitizeNodeName on every node, turning "mixamorig:Hips" -> "mixamorigHips".
  const stripPrefix = (s) =>
    String(s || "").replace(/^.*[:|]/, "").replace(/^mixamorig[:0-9_]*/i, "");
  const sanitize = (s) =>
    typeof THREE !== "undefined" && THREE.PropertyBinding && typeof THREE.PropertyBinding.sanitizeNodeName === "function"
      ? THREE.PropertyBinding.sanitizeNodeName(String(s || ""))
      : String(s || "").replace(/\s/g, "_").replace(/[\[\].:/]/g, "");

  const byExact = new Map();
  const byBare = new Map();
  const byLower = new Map();
  let rootBone = null;
  const register = (map, key, obj) => {
    if (!key) return;
    const cur = map.get(key);
    if (!cur || (!cur.isBone && obj.isBone)) map.set(key, obj);
  };
  group.traverse((obj) => {
    if (!obj.name) return;
    register(byExact, obj.name, obj);
    const bare = stripPrefix(obj.name);
    register(byBare, bare, obj);
    register(byLower, bare.toLowerCase(), obj);
    if (!rootBone && obj.isBone && (!obj.parent || !obj.parent.isBone)) rootBone = obj;
  });
  if (!rootBone) rootBone = byExact.get("Root") || byLower.get("root") || byLower.get("hips") || null;

  const findObj = (name) => {
    const raw = String(name || "");
    if (byExact.has(raw)) return byExact.get(raw);
    const san = sanitize(raw);
    if (byExact.has(san)) return byExact.get(san);
    const bare = stripPrefix(raw);
    if (byBare.has(bare)) return byBare.get(bare);
    const bareSan = stripPrefix(san);
    if (byBare.has(bareSan)) return byBare.get(bareSan);
    return byLower.get(bare.toLowerCase()) || byLower.get(bareSan.toLowerCase()) || null;
  };

  const restOf = (obj) => {
    const rp = obj && obj.userData && obj.userData._restPose;
    return {
      pos: (rp && rp.pos) || obj.position,
      quat: (rp && rp.quat) || obj.quaternion,
      scale: (rp && rp.scale) || obj.scale,
    };
  };

  const isDelta = !clipData.space || clipData.space === "local_delta";
  const tmpRestQ = new THREE.Quaternion();
  const tmpDeltaQ = new THREE.Quaternion();
  const tracks = [];
  let rootHasPos = false;
  for (const jname of Object.keys(joints)) {
    const tr = joints[jname];
    const obj = findObj(jname);
    if (!obj || !tr) continue;
    const rp = restOf(obj);
    if (Array.isArray(tr.r) && tr.r.length >= nFrames) {
      const vals = new Float32Array(nFrames * 4);
      tmpRestQ.copy(rp.quat);
      for (let i = 0; i < nFrames; i++) {
        const q = tr.r[i] || [0, 0, 0, 1];
        tmpDeltaQ.set(
          Number(q[0]) || 0,
          Number(q[1]) || 0,
          Number(q[2]) || 0,
          q[3] === undefined ? 1 : Number(q[3]),
        );
        if (isDelta) tmpDeltaQ.premultiply(tmpRestQ);
        vals[i * 4] = tmpDeltaQ.x;
        vals[i * 4 + 1] = tmpDeltaQ.y;
        vals[i * 4 + 2] = tmpDeltaQ.z;
        vals[i * 4 + 3] = tmpDeltaQ.w;
      }
      tracks.push(new THREE.QuaternionKeyframeTrack(obj.name + ".quaternion", times, vals));
    }
    if (Array.isArray(tr.t) && tr.t.length >= nFrames) {
      const rest = rp.pos;
      const vals = new Float32Array(nFrames * 3);
      for (let i = 0; i < nFrames; i++) {
        const d = tr.t[i] || [0, 0, 0];
        vals[i * 3] = rest.x + (Number(d[0]) || 0);
        vals[i * 3 + 1] = rest.y + (Number(d[1]) || 0);
        vals[i * 3 + 2] = rest.z + (Number(d[2]) || 0);
      }
      if (obj === rootBone) rootHasPos = true;
      tracks.push(new THREE.VectorKeyframeTrack(obj.name + ".position", times, vals));
    }
    if (Array.isArray(tr.s) && tr.s.length >= nFrames) {
      const rest = rp.scale;
      const vals = new Float32Array(nFrames * 3);
      for (let i = 0; i < nFrames; i++) {
        const d = tr.s[i] || [1, 1, 1];
        vals[i * 3] = rest.x * (d[0] === undefined ? 1 : Number(d[0]));
        vals[i * 3 + 1] = rest.y * (d[1] === undefined ? 1 : Number(d[1]));
        vals[i * 3 + 2] = rest.z * (d[2] === undefined ? 1 : Number(d[2]));
      }
      tracks.push(new THREE.VectorKeyframeTrack(obj.name + ".scale", times, vals));
    }
  }
  if (!rootHasPos && rootBone && rootTrack && rootTrack.length >= nFrames) {
    const rest = restOf(rootBone).pos;
    const inPlace = !!clipData.in_place;
    const r0 = rootTrack[0] || [0, 0, 0];
    const vals = new Float32Array(nFrames * 3);
    for (let i = 0; i < nFrames; i++) {
      const d = rootTrack[i] || [0, 0, 0];
      vals[i * 3] = rest.x + (inPlace ? (Number(r0[0]) || 0) : (Number(d[0]) || 0));
      vals[i * 3 + 1] = rest.y + (Number(d[1]) || 0);
      vals[i * 3 + 2] = rest.z + (inPlace ? (Number(r0[2]) || 0) : (Number(d[2]) || 0));
    }
    tracks.push(new THREE.VectorKeyframeTrack(rootBone.name + ".position", times, vals));
  }
  if (!tracks.length) return null;
  return new THREE.AnimationClip(String(clipData.name || "__preview__"), (nFrames - 1) / fps, tracks);
}

function seekClipAction(mixerInst, action, t) {
  if (!mixerInst || !action) return null;
  const dur = action.getClip().duration || 0;
  const time = Math.max(0, Math.min(dur, Number(t) || 0));
  if (Array.isArray(mixerInst._actions)) {
    mixerInst._actions.forEach((a) => {
      if (a !== action) a.stop();
    });
  }
  action.stopFading();
  action.stopWarping();
  action.enabled = true;
  action.setEffectiveWeight(1);
  action.paused = false;
  if (!action.isRunning()) action.play();
  action.time = time;
  mixerInst.update(0);
  return time;
}

// ---- Camera sync, orbit stepping & hotkeys (shared by LiteViewer, Stage3D, and 3D plugin frames)
function syncOrtho(orthoCamera, perspCamera, controls, aspect) {
  if (!orthoCamera || !perspCamera) return null;
  const target =
    controls && controls.target
      ? controls.target
      : new THREE.Vector3(0, 0, 0);
  const asp =
    Number.isFinite(Number(aspect)) && Number(aspect) > 0
      ? Number(aspect)
      : Number.isFinite(perspCamera.aspect) && perspCamera.aspect > 0
        ? perspCamera.aspect
        : 1;
  const dx = perspCamera.position.x - target.x;
  const dy = perspCamera.position.y - target.y;
  const dz = perspCamera.position.z - target.z;
  const dist = Math.max(1e-3, Math.hypot(dx, dy, dz));
  const fovDeg = Number.isFinite(perspCamera.fov) && perspCamera.fov > 0 ? perspCamera.fov : 42;
  const halfH = Math.max(1e-3, dist * Math.tan(((fovDeg * Math.PI) / 180) * 0.5));
  orthoCamera.position.copy(perspCamera.position);
  if (perspCamera.up && orthoCamera.up && typeof orthoCamera.up.copy === "function") {
    orthoCamera.up.copy(perspCamera.up);
  }
  orthoCamera.top = halfH;
  orthoCamera.bottom = -halfH;
  orthoCamera.left = -halfH * asp;
  orthoCamera.right = halfH * asp;
  orthoCamera.zoom = 1;
  orthoCamera.near = -Math.max(50, dist * 20);
  orthoCamera.far = Math.max(200, dist * 50);
  if (typeof orthoCamera.updateProjectionMatrix === "function") {
    orthoCamera.updateProjectionMatrix();
  }
  if (typeof orthoCamera.lookAt === "function") {
    orthoCamera.lookAt(target);
  }
  return orthoCamera;
}

function orbitStep(controls, dYawRad, dPitchRad) {
  const cam = controls && controls.object;
  const target = controls && controls.target;
  if (!cam || !target || !cam.position) return false;
  const dx = cam.position.x - target.x;
  const dy = cam.position.y - target.y;
  const dz = cam.position.z - target.z;
  const r = Math.hypot(dx, dy, dz);
  if (r < 1e-5) return false;
  const dYaw = Number(dYawRad) || 0;
  const dPitch = Number(dPitchRad) || 0;
  const minPhi = Math.max(0.01, Number.isFinite(controls.minPolarAngle) ? controls.minPolarAngle : 0.01);
  const maxPhi = Math.min(Math.PI - 0.01, Number.isFinite(controls.maxPolarAngle) ? controls.maxPolarAngle : Math.PI - 0.01);
  const theta = Math.atan2(dx, dz) + dYaw;
  const curPhi = Math.acos(Math.max(-1, Math.min(1, dy / r)));
  const phi = Math.max(minPhi, Math.min(maxPhi, curPhi - dPitch));
  const sinPhi = Math.sin(phi);
  cam.position.set(
    target.x + r * sinPhi * Math.sin(theta),
    target.y + r * Math.cos(phi),
    target.z + r * sinPhi * Math.cos(theta)
  );
  if (typeof cam.lookAt === "function") cam.lookAt(target);
  if (typeof controls.update === "function") controls.update();
  return true;
}

function bindCameraHotkeys(targetEl, handlers = {}) {
  if (!targetEl || typeof targetEl.addEventListener !== "function") return () => {};
  const h = handlers && typeof handlers === "object" ? handlers : {};
  const NON_TEXT_INPUTS = new Set(["button", "submit", "reset", "checkbox", "radio", "range", "color", "file"]);

  function isEditableTarget(node) {
    if (!node || node === targetEl) return false;
    if (node.isContentEditable) return true;
    const tag = String(node.tagName || "").toUpperCase();
    if (tag === "TEXTAREA" || tag === "SELECT") return true;
    if (tag === "INPUT") {
      const type = String(node.type || "text").toLowerCase();
      return !NON_TEXT_INPUTS.has(type);
    }
    return false;
  }

  function invoke(fn, e, ...args) {
    if (typeof fn !== "function") return false;
    if (typeof e.preventDefault === "function") e.preventDefault();
    fn(...args, e);
    return true;
  }

  function callView(name, yaw, pitch, e) {
    if (typeof h[name] === "function") {
      if (typeof e.preventDefault === "function") e.preventDefault();
      h[name](e);
      return true;
    }
    if (typeof h.setView === "function") {
      if (typeof e.preventDefault === "function") e.preventDefault();
      h.setView(name, { yaw, pitch }, e);
      return true;
    }
    if (typeof h.view === "function") {
      if (typeof e.preventDefault === "function") e.preventDefault();
      h.view(name, { yaw, pitch }, e);
      return true;
    }
    return false;
  }

  const onKeyDown = (e) => {
    if (!e || e.defaultPrevented || e.altKey || e.metaKey) return;
    if (typeof h.enabled === "function" && !h.enabled(e)) return;
    if (isEditableTarget(e.target)) return;

    const code = String(e.code || "");
    const key = String(e.key || "");
    const low = key.toLowerCase();
    const numpadOnly = !!h.numpadOnly;
    const opp = !!(e.ctrlKey || e.shiftKey);

    if (code === "Numpad1" || (!numpadOnly && (key === "1" || code === "Digit1"))) {
      callView(opp ? "back" : "front", opp ? 180 : 0, 0, e);
      return;
    }
    if (code === "Numpad3" || (!numpadOnly && (key === "3" || code === "Digit3"))) {
      callView(opp ? "left" : "right", opp ? 270 : 90, 0, e);
      return;
    }
    if (code === "Numpad7" || (!numpadOnly && (key === "7" || code === "Digit7"))) {
      callView(opp ? "bottom" : "top", opp ? 180 : 0, opp ? -89.9 : 89.9, e);
      return;
    }
    if (e.ctrlKey) return;

    if (code === "Numpad5" || (!numpadOnly && (key === "5" || code === "Digit5"))) {
      invoke(h.toggleOrtho || h.ortho, e);
      return;
    }
    if (code === "Numpad0" || (!numpadOnly && (key === "0" || code === "Digit0"))) {
      invoke(h.camera || h.home || h.reset || h.fit, e);
      return;
    }
    if (low === "f" || code === "KeyF" || code === "NumpadDecimal" || key === "Home" || code === "Home") {
      invoke(h.fit || h.frame || h.reset, e);
      return;
    }
    if (low === "r" || code === "KeyR") {
      invoke(h.reset || h.fit, e);
      return;
    }
    if (code === "Numpad9") {
      invoke(h.flip, e);
      return;
    }
    if (typeof h.orbitStep === "function") {
      const step = Math.PI / 12;
      if (code === "Numpad4") { invoke(h.orbitStep, e, -step, 0); return; }
      if (code === "Numpad6") { invoke(h.orbitStep, e, step, 0); return; }
      if (code === "Numpad8") { invoke(h.orbitStep, e, 0, step); return; }
      if (code === "Numpad2") { invoke(h.orbitStep, e, 0, -step); return; }
    }
  };

  let bound = true;
  targetEl.addEventListener("keydown", onKeyDown);
  return function unbind() {
    if (!bound) return;
    bound = false;
    if (typeof targetEl.removeEventListener === "function") {
      targetEl.removeEventListener("keydown", onKeyDown);
    }
  };
}

// ---- Reusable 3D Transform Gizmo (translate / rotate / scale, axis + plane + center handles)
function createGizmo(targetScene, opts = {}) {
  const VALID_MODES = new Set(["translate", "rotate", "scale"]);
  const AXES = [
    { id: "x", dir: [1, 0, 0], color: 0xe5484d },
    { id: "y", dir: [0, 1, 0], color: 0x9bd66f },
    { id: "z", dir: [0, 0, 1], color: 0x3e8bff },
  ];
  const PLANES = [
    { id: "xy", normal: [0, 0, 1], pos: [0.26, 0.26, 0], rot: [0, 0, 0], color: 0x3e8bff },
    { id: "xz", normal: [0, 1, 0], pos: [0.26, 0, 0.26], rot: [-Math.PI * 0.5, 0, 0], color: 0x9bd66f },
    { id: "yz", normal: [1, 0, 0], pos: [0, 0.26, 0.26], rot: [0, Math.PI * 0.5, 0], color: 0xe5484d },
  ];

  const baseSize = Number(opts.size) > 0 ? Number(opts.size) : 1;
  const space = opts.space === "local" ? "local" : "world";
  const highlightHex = opts.highlightColor !== undefined ? opts.highlightColor : 0xffc94a;
  const renderOrder = Number.isFinite(Number(opts.renderOrder)) ? Number(opts.renderOrder) : 1000;
  let mode = VALID_MODES.has(opts.mode) ? opts.mode : "translate";
  let target = null;
  let hoveredAxis = null;
  let dragState = null;
  let disposed = false;

  const group = new THREE.Group();
  group.name = opts.name || "viewkit:gizmo";
  group.scale.setScalar(baseSize);
  group.visible = !!opts.visible;

  const modeGroups = {
    translate: new THREE.Group(),
    rotate: new THREE.Group(),
    scale: new THREE.Group(),
  };
  const pickablesByMode = { translate: [], rotate: [], scale: [] };
  const visualsByMode = { translate: [], rotate: [], scale: [] };

  const makeMat = (hex, opacity = 0.96, side = THREE.FrontSide) =>
    new THREE.MeshBasicMaterial({
      color: hex,
      depthTest: false,
      depthWrite: false,
      transparent: true,
      opacity,
      side,
    });
  const makeHitMat = () => new THREE.MeshBasicMaterial({ visible: false });

  function makeBox(w, h, d) {
    return typeof THREE.BoxGeometry === "function" ? new THREE.BoxGeometry(w, h, d) : new THREE.BufferGeometry();
  }
  function makeCyl(rt, rb, h) {
    return typeof THREE.CylinderGeometry === "function" ? new THREE.CylinderGeometry(rt, rb, h, 8) : makeBox(rt * 2, h, rt * 2);
  }
  function makeCone(r, h) {
    return typeof THREE.ConeGeometry === "function" ? new THREE.ConeGeometry(r, h, 10) : makeBox(r * 2, h, r * 2);
  }
  function makeTorus(r, tube, segs) {
    return typeof THREE.TorusGeometry === "function" ? new THREE.TorusGeometry(r, tube, 8, segs) : makeBox(r * 2, tube * 2, r * 2);
  }
  function makePlane(w, h) {
    return typeof THREE.PlaneGeometry === "function" ? new THREE.PlaneGeometry(w, h) : makeBox(w, h, 0.01);
  }

  function registerHandle(mName, mesh, axis, kind, baseColor, isHit) {
    mesh.userData = {
      gizmoHandle: true,
      mode: mName,
      axis,
      kind,
      baseColor,
      isHit: !!isHit,
    };
    mesh.renderOrder = isHit ? renderOrder : renderOrder + 1;
    pickablesByMode[mName].push(mesh);
    if (!isHit) visualsByMode[mName].push(mesh);
    modeGroups[mName].add(mesh);
    return mesh;
  }

  // Translate handles: X/Y/Z arrows + XY/XZ/YZ plane squares + center free cube
  AXES.forEach((a) => {
    const [dx, dy, dz] = a.dir;
    const shaft = new THREE.Mesh(makeCyl(0.025, 0.025, 0.78), makeMat(a.color));
    shaft.position.set(dx * 0.41, dy * 0.41, dz * 0.41);
    if (a.id === "x") shaft.rotation.z = -Math.PI * 0.5;
    if (a.id === "z") shaft.rotation.x = Math.PI * 0.5;
    registerHandle("translate", shaft, a.id, "axis", a.color, false);

    const head = new THREE.Mesh(makeCone(0.075, 0.22), makeMat(a.color));
    head.position.set(dx * 0.9, dy * 0.9, dz * 0.9);
    if (a.id === "x") head.rotation.z = -Math.PI * 0.5;
    if (a.id === "z") head.rotation.x = Math.PI * 0.5;
    registerHandle("translate", head, a.id, "axis", a.color, false);

    const hit = new THREE.Mesh(
      makeBox(a.id === "x" ? 1.0 : 0.16, a.id === "y" ? 1.0 : 0.16, a.id === "z" ? 1.0 : 0.16),
      makeHitMat()
    );
    hit.position.set(dx * 0.55, dy * 0.55, dz * 0.55);
    registerHandle("translate", hit, a.id, "axis", a.color, true);
  });
  PLANES.forEach((p) => {
    const quad = new THREE.Mesh(makePlane(0.24, 0.24), makeMat(p.color, 0.28, THREE.DoubleSide));
    quad.position.set(p.pos[0], p.pos[1], p.pos[2]);
    quad.rotation.set(p.rot[0], p.rot[1], p.rot[2]);
    registerHandle("translate", quad, p.id, "plane", p.color, false);
  });
  const trCenter = new THREE.Mesh(makeBox(0.15, 0.15, 0.15), makeMat(0xf6ead8));
  registerHandle("translate", trCenter, "xyz", "center", 0xf6ead8, false);

  // Rotate handles: X/Y/Z torus rings + wider hit proxies
  AXES.forEach((a) => {
    const ring = new THREE.Mesh(makeTorus(0.75, 0.025, 40), makeMat(a.color));
    const hit = new THREE.Mesh(makeTorus(0.75, 0.075, 24), makeHitMat());
    if (a.id === "x") {
      ring.rotation.y = Math.PI * 0.5;
      hit.rotation.y = Math.PI * 0.5;
    } else if (a.id === "y") {
      ring.rotation.x = Math.PI * 0.5;
      hit.rotation.x = Math.PI * 0.5;
    }
    registerHandle("rotate", ring, a.id, "ring", a.color, false);
    registerHandle("rotate", hit, a.id, "ring", a.color, true);
  });

  // Scale handles: X/Y/Z stems + tip cubes + center uniform cube
  AXES.forEach((a) => {
    const [dx, dy, dz] = a.dir;
    const stem = new THREE.Mesh(makeCyl(0.022, 0.022, 0.78), makeMat(a.color));
    stem.position.set(dx * 0.41, dy * 0.41, dz * 0.41);
    if (a.id === "x") stem.rotation.z = -Math.PI * 0.5;
    if (a.id === "z") stem.rotation.x = Math.PI * 0.5;
    registerHandle("scale", stem, a.id, "axis", a.color, false);

    const tip = new THREE.Mesh(makeBox(0.14, 0.14, 0.14), makeMat(a.color));
    tip.position.set(dx * 0.86, dy * 0.86, dz * 0.86);
    registerHandle("scale", tip, a.id, "axis", a.color, false);

    const hit = new THREE.Mesh(
      makeBox(a.id === "x" ? 0.96 : 0.16, a.id === "y" ? 0.96 : 0.16, a.id === "z" ? 0.96 : 0.16),
      makeHitMat()
    );
    hit.position.set(dx * 0.52, dy * 0.52, dz * 0.52);
    registerHandle("scale", hit, a.id, "axis", a.color, true);
  });
  const scCenter = new THREE.Mesh(makeBox(0.18, 0.18, 0.18), makeMat(0xfbbf24));
  registerHandle("scale", scCenter, "xyz", "center", 0xfbbf24, false);

  for (const mName of Object.keys(modeGroups)) {
    modeGroups[mName].name = `viewkit:gizmo:${mName}`;
    modeGroups[mName].visible = mName === mode;
    group.add(modeGroups[mName]);
  }
  if (targetScene && typeof targetScene.add === "function") {
    targetScene.add(group);
  }

  function axisVector(axisId) {
    if (axisId === "x") return new THREE.Vector3(1, 0, 0);
    if (axisId === "y") return new THREE.Vector3(0, 1, 0);
    if (axisId === "z") return new THREE.Vector3(0, 0, 1);
    return null;
  }

  function planeNormalVector(axisId) {
    if (axisId === "xy") return new THREE.Vector3(0, 0, 1);
    if (axisId === "xz") return new THREE.Vector3(0, 1, 0);
    if (axisId === "yz") return new THREE.Vector3(1, 0, 0);
    return null;
  }

  function resolveRay(rayOrCaster) {
    if (!rayOrCaster) return null;
    const r = rayOrCaster.ray ? rayOrCaster.ray : rayOrCaster;
    return r && typeof r.intersectPlane === "function" ? r : null;
  }

  function setHighlight(axis) {
    const next = axis || null;
    hoveredAxis = next;
    for (const mName of Object.keys(visualsByMode)) {
      for (const mesh of visualsByMode[mName]) {
        if (!mesh.material || !mesh.material.color) continue;
        const hot = next && mName === mode && mesh.userData.axis === next;
        if (typeof mesh.material.color.setHex === "function") {
          mesh.material.color.setHex(hot ? highlightHex : mesh.userData.baseColor);
        }
        if (mesh.userData.kind === "plane") {
          mesh.material.opacity = hot ? 0.55 : 0.28;
        }
      }
    }
  }

  function syncToTarget() {
    if (!target) return;
    if (typeof target.updateMatrixWorld === "function") target.updateMatrixWorld(true);
    if (typeof target.getWorldPosition === "function") {
      target.getWorldPosition(group.position);
    } else if (target.position) {
      group.position.copy(target.position);
    }
    if (space === "local") {
      if (typeof target.getWorldQuaternion === "function") {
        target.getWorldQuaternion(group.quaternion);
      } else if (target.quaternion) {
        group.quaternion.copy(target.quaternion);
      }
    } else if (group.quaternion && typeof group.quaternion.set === "function") {
      group.quaternion.set(0, 0, 0, 1);
    }
    if (typeof group.updateMatrixWorld === "function") group.updateMatrixWorld(true);
  }

  function worldDeltaToParentLocal(deltaWorld, parentInv) {
    if (!parentInv) return deltaWorld.clone();
    const o = new THREE.Vector3(0, 0, 0).applyMatrix4(parentInv);
    return deltaWorld.clone().applyMatrix4(parentInv).sub(o);
  }

  function setTarget(obj) {
    if (disposed) return;
    if (dragState) endDrag();
    target = obj || null;
    if (target) {
      syncToTarget();
      if (opts.autoVisible !== false) group.visible = true;
    } else if (opts.autoVisible !== false) {
      group.visible = false;
    }
  }

  function setMode(nextMode) {
    if (disposed || !VALID_MODES.has(nextMode)) return mode;
    if (dragState) endDrag();
    mode = nextMode;
    for (const mName of Object.keys(modeGroups)) {
      modeGroups[mName].visible = mName === mode;
    }
    setHighlight(null);
    return mode;
  }

  function setVisible(bool) {
    if (disposed) return false;
    group.visible = !!bool;
    if (!group.visible && dragState) endDrag();
    return group.visible;
  }

  function raycast(rc) {
    if (disposed || !group.visible || !rc || typeof rc.intersectObjects !== "function") return null;
    if (target && !dragState) syncToTarget();
    if (typeof group.updateMatrixWorld === "function") group.updateMatrixWorld(true);
    const hits = rc.intersectObjects(pickablesByMode[mode] || [], false) || [];
    for (let i = 0; i < hits.length; i++) {
      const h = hits[i];
      const ud = h && h.object && h.object.userData;
      if (!ud || !ud.gizmoHandle) continue;
      setHighlight(ud.axis);
      return {
        axis: ud.axis,
        mode: ud.mode,
        kind: ud.kind,
        object: h.object,
        point: h.point && typeof h.point.clone === "function" ? h.point.clone() : null,
        distance: Number.isFinite(h.distance) ? h.distance : 0,
      };
    }
    if (!dragState) setHighlight(null);
    return null;
  }

  function beginDrag(hit, rayOrCaster) {
    if (disposed || !hit || typeof hit.axis !== "string") return false;
    const rayObj = resolveRay(rayOrCaster);
    if (!rayObj) return false;
    if (target) syncToTarget();

    const dragMode = VALID_MODES.has(hit.mode) ? hit.mode : mode;
    const axisId = hit.axis;
    const originWorld = group.position.clone();
    const frameQ =
      space === "local" && group.quaternion && typeof group.quaternion.clone === "function"
        ? group.quaternion.clone()
        : new THREE.Quaternion();
    const viewDir =
      rayObj.direction && typeof rayObj.direction.clone === "function"
        ? rayObj.direction.clone().normalize()
        : new THREE.Vector3(0, 0, -1);

    let axisLocal = axisVector(axisId);
    let axisWorld = axisLocal ? axisLocal.clone().applyQuaternion(frameQ).normalize() : null;
    let plane = null;

    if (dragMode === "rotate") {
      if (!axisLocal) {
        axisLocal = new THREE.Vector3(0, 1, 0);
        axisWorld = axisLocal.clone().applyQuaternion(frameQ).normalize();
      }
      plane = new THREE.Plane().setFromNormalAndCoplanarPoint(axisWorld, originWorld);
    } else if (axisWorld) {
      const side = new THREE.Vector3().crossVectors(viewDir, axisWorld);
      let n = new THREE.Vector3().crossVectors(axisWorld, side);
      if (n.lengthSq() < 1e-8) {
        const fb = Math.abs(axisWorld.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
        n = new THREE.Vector3().crossVectors(axisWorld, new THREE.Vector3().crossVectors(fb, axisWorld));
      }
      plane = new THREE.Plane().setFromNormalAndCoplanarPoint(n.normalize(), originWorld);
    } else {
      const pNorm = planeNormalVector(axisId);
      const nWorld = pNorm ? pNorm.clone().applyQuaternion(frameQ).normalize() : viewDir.clone();
      plane = new THREE.Plane().setFromNormalAndCoplanarPoint(nWorld, originWorld);
    }

    const startHit = new THREE.Vector3();
    if (!rayObj.intersectPlane(plane, startHit)) {
      if (hit.point && typeof hit.point.clone === "function") startHit.copy(hit.point);
      else return false;
    }

    let parentInv = null;
    if (target && target.parent && target.parent.matrixWorld && typeof THREE.Matrix4 === "function") {
      if (typeof target.parent.updateMatrixWorld === "function") target.parent.updateMatrixWorld(true);
      parentInv = new THREE.Matrix4().copy(target.parent.matrixWorld).invert();
    }

    dragState = {
      mode: dragMode,
      axis: axisId,
      originWorld,
      frameQ,
      axisLocal,
      axisWorld,
      plane,
      startHit,
      startPos: target && target.position ? target.position.clone() : originWorld.clone(),
      startQuat: target && target.quaternion ? target.quaternion.clone() : new THREE.Quaternion(),
      startScale: target && target.scale ? target.scale.clone() : new THREE.Vector3(1, 1, 1),
      parentInv,
      changed: false,
    };
    setHighlight(axisId);
    return true;
  }

  function drag(rayOrCaster) {
    if (disposed || !dragState) return null;
    const rayObj = resolveRay(rayOrCaster);
    if (!rayObj) return null;
    const curHit = new THREE.Vector3();
    if (!rayObj.intersectPlane(dragState.plane, curHit)) return null;

    let result = null;
    if (dragState.mode === "translate") {
      let deltaWorld = curHit.clone().sub(dragState.startHit);
      if (dragState.axisWorld) {
        deltaWorld = dragState.axisWorld.clone().multiplyScalar(deltaWorld.dot(dragState.axisWorld));
      }
      if (target && target.position) {
        const deltaLocal = worldDeltaToParentLocal(deltaWorld, dragState.parentInv);
        target.position.copy(dragState.startPos).add(deltaLocal);
        if (typeof target.updateMatrixWorld === "function") target.updateMatrixWorld(true);
      }
      group.position.copy(dragState.originWorld).add(deltaWorld);
      if (typeof group.updateMatrixWorld === "function") group.updateMatrixWorld(true);
      result = {
        mode: "translate",
        axis: dragState.axis,
        delta: deltaWorld,
        position: target && target.position ? target.position.clone() : group.position.clone(),
      };
    } else if (dragState.mode === "rotate") {
      const v0 = dragState.startHit.clone().sub(dragState.originWorld);
      const v1 = curHit.clone().sub(dragState.originWorld);
      let angle = 0;
      if (v0.lengthSq() > 1e-10 && v1.lengthSq() > 1e-10) {
        angle = Math.atan2(new THREE.Vector3().crossVectors(v0, v1).dot(dragState.axisWorld), v0.dot(v1));
      }
      const dq = new THREE.Quaternion().setFromAxisAngle(
        space === "local" ? dragState.axisLocal : dragState.axisWorld,
        angle
      );
      if (target && target.quaternion) {
        if (space === "local") {
          target.quaternion.copy(dragState.startQuat).multiply(dq);
        } else {
          target.quaternion.copy(dq).multiply(dragState.startQuat);
        }
        if (typeof target.updateMatrixWorld === "function") target.updateMatrixWorld(true);
        if (space === "local") syncToTarget();
      }
      result = {
        mode: "rotate",
        axis: dragState.axis,
        angle,
        quaternion: target && target.quaternion ? target.quaternion.clone() : dq,
      };
    } else if (dragState.mode === "scale") {
      const refDist = Math.max(0.25, dragState.startHit.distanceTo(dragState.originWorld), baseSize * 0.5);
      let factor = 1;
      if (dragState.axisWorld) {
        const proj = curHit.clone().sub(dragState.startHit).dot(dragState.axisWorld);
        factor = 1 + proj / refDist;
      } else {
        const d0 = dragState.startHit.distanceTo(dragState.originWorld);
        const d1 = curHit.distanceTo(dragState.originWorld);
        if (d0 > 1e-4) {
          factor = d1 / d0;
        } else {
          const d = curHit.clone().sub(dragState.startHit);
          factor = 1 + (d.x + d.y + d.z) / refDist;
        }
      }
      factor = Math.max(0.05, Math.min(20, factor));
      const ax = dragState.axis;
      const sx = ax === "x" || ax === "xy" || ax === "xz" || ax === "xyz" ? factor : 1;
      const sy = ax === "y" || ax === "xy" || ax === "yz" || ax === "xyz" ? factor : 1;
      const sz = ax === "z" || ax === "xz" || ax === "yz" || ax === "xyz" ? factor : 1;
      const scaleVec = new THREE.Vector3(dragState.startScale.x * sx, dragState.startScale.y * sy, dragState.startScale.z * sz);
      if (target && target.scale) {
        target.scale.copy(scaleVec);
        if (typeof target.updateMatrixWorld === "function") target.updateMatrixWorld(true);
      }
      result = {
        mode: "scale",
        axis: dragState.axis,
        factor,
        scale: target && target.scale ? target.scale.clone() : scaleVec,
      };
    }

    if (result) {
      dragState.changed = true;
      if (typeof opts.onChange === "function") opts.onChange(result);
    }
    return result;
  }

  function endDrag() {
    if (!dragState) return null;
    const summary = {
      mode: dragState.mode,
      axis: dragState.axis,
      changed: dragState.changed,
    };
    dragState = null;
    setHighlight(null);
    if (typeof opts.onEnd === "function") opts.onEnd(summary);
    return summary;
  }

  function dispose() {
    if (disposed) return;
    endDrag();
    disposed = true;
    target = null;
    if (group.parent && typeof group.parent.remove === "function") {
      group.parent.remove(group);
    }
    disposeObject3D(group, null);
  }

  return {
    group,
    setTarget,
    setMode,
    setVisible,
    setHighlight,
    getMode: () => mode,
    getTarget: () => target,
    getHoveredAxis: () => hoveredAxis,
    sync: syncToTarget,
    raycast,
    beginDrag,
    drag,
    endDrag,
    dispose,
  };
}

// ---- Surface hit math (static & posed SkinnedMesh): barycentric weights, posed normal, nearest vertex
function computeSurfaceHit(hit, actorId = null) {
  if (!hit || !hit.object || !hit.point) return null;
  const obj = hit.object;
  const geom = obj.geometry;
  const pos = geom && geom.attributes ? geom.attributes.position : null;
  const idx = geom && geom.index ? geom.index : null;

  let a = -1;
  let b = -1;
  let c = -1;
  if (hit.face && Number.isInteger(hit.face.a) && Number.isInteger(hit.face.b) && Number.isInteger(hit.face.c)) {
    a = hit.face.a;
    b = hit.face.b;
    c = hit.face.c;
  } else if (Number.isInteger(hit.faceIndex) && hit.faceIndex >= 0) {
    const base = hit.faceIndex * 3;
    if (idx && idx.array && base + 2 < idx.count) {
      a = idx.array[base];
      b = idx.array[base + 1];
      c = idx.array[base + 2];
    } else if (pos && base + 2 < pos.count) {
      a = base;
      b = base + 1;
      c = base + 2;
    }
  }

  let barycentric = null;
  let vertexIndex = null;
  let posedNormal = null;

  if (pos && a >= 0 && b >= 0 && c >= 0 && a < pos.count && b < pos.count && c < pos.count) {
    const vA = new THREE.Vector3().fromBufferAttribute(pos, a);
    const vB = new THREE.Vector3().fromBufferAttribute(pos, b);
    const vC = new THREE.Vector3().fromBufferAttribute(pos, c);
    if (obj.isSkinnedMesh && typeof obj.boneTransform === "function") {
      obj.boneTransform(a, vA);
      obj.boneTransform(b, vB);
      obj.boneTransform(c, vC);
    }
    if (obj.matrixWorld) {
      vA.applyMatrix4(obj.matrixWorld);
      vB.applyMatrix4(obj.matrixWorld);
      vC.applyMatrix4(obj.matrixWorld);
    }

    // Barycentric coordinates of hit.point in world-space triangle (vA, vB, vC).
    const e0 = new THREE.Vector3().subVectors(vB, vA);
    const e1 = new THREE.Vector3().subVectors(vC, vA);
    const e2 = new THREE.Vector3().subVectors(hit.point, vA);
    const d00 = e0.dot(e0);
    const d01 = e0.dot(e1);
    const d11 = e1.dot(e1);
    const d20 = e2.dot(e0);
    const d21 = e2.dot(e1);
    const denom = d00 * d11 - d01 * d01;
    if (Math.abs(denom) > 1e-12) {
      const wB = (d11 * d20 - d01 * d21) / denom;
      const wC = (d00 * d21 - d01 * d20) / denom;
      const wA = 1 - wB - wC;
      barycentric = [wA, wB, wC];
    }

    const da = hit.point.distanceToSquared(vA);
    const db = hit.point.distanceToSquared(vB);
    const dc = hit.point.distanceToSquared(vC);
    vertexIndex = da <= db && da <= dc ? a : db <= dc ? b : c;

    const triN = new THREE.Vector3().crossVectors(e0, e1);
    if (triN.lengthSq() > 1e-12) {
      posedNormal = triN.normalize();
    }
  }

  let normalVec = null;
  if (obj.isSkinnedMesh && posedNormal) {
    normalVec = posedNormal;
  } else if (hit.face && hit.face.normal && typeof hit.face.normal.clone === "function") {
    normalVec = hit.face.normal.clone();
    if (obj.matrixWorld && typeof normalVec.transformDirection === "function") {
      normalVec.transformDirection(obj.matrixWorld).normalize();
    }
  } else if (hit.normal && typeof hit.normal.clone === "function") {
    normalVec = hit.normal.clone().normalize();
  } else if (posedNormal) {
    normalVec = posedNormal;
  } else {
    normalVec = new THREE.Vector3(0, 1, 0);
  }

  const uv =
    hit.uv && Number.isFinite(hit.uv.x) && Number.isFinite(hit.uv.y)
      ? [hit.uv.x, hit.uv.y]
      : null;

  return {
    actorId: actorId !== undefined ? actorId : null,
    object: obj,
    point: [hit.point.x, hit.point.y, hit.point.z],
    normal: [normalVec.x, normalVec.y, normalVec.z],
    faceIndex: Number.isInteger(hit.faceIndex) ? hit.faceIndex : null,
    uv,
    barycentric,
    vertexIndex,
    distance: Number.isFinite(hit.distance) ? hit.distance : 0,
  };
}

const ViewKit = Object.freeze({
  BACKDROP_PRESETS,
  resolveBackdropLook,
  linColor,
  createStudioLights,
  disposeFloorGroup,
  computeBoundsFloorSize,
  buildFloorInto,
  createContactShadow,
  fitContactShadow,
  paintCamDir,
  createWiggleRig,
  resetWiggleRig,
  stepWiggleRig,
  disposeMaterial,
  disposeObject3D,
  applyTextureFilterTo,
  attachPs1WiggleShader,
  applyMeshMaterialMode,
  ensureMeshWiggleAttribute,
  cleanBoneToken,
  findWiggleBones,
  findNamedBone,
  captureRestPose,
  inspectGltfScene,
  loadGltfSource,
  resetSkinnedPose,
  buildClip,
  seekClipAction,
  syncOrtho,
  orbitStep,
  bindCameraHotkeys,
  createGizmo,
  computeSurfaceHit,
});
if (typeof window !== "undefined") window.ViewKit = ViewKit;
/* ==== /VIEW-KIT ==== */
