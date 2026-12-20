  // --- Editable Paint Canvas + Weld-Aware Sculpt Cluster Builder ---

  function initEditModel(group, root, initialHasRealTexture = false) {
    if (typeof document === "undefined" || typeof document.createElement !== "function") {
      return null;
    }

    const savedRotY = group.rotation.y;
    group.rotation.y = 0;
    group.updateMatrixWorld(true);

    const meshRecords = [];
    let totalVerts = 0;
    let primaryStdMat = null;

    root.traverse((n) => {
      if (!n.isMesh || n.userData?.isOutline || !n.geometry || !n.geometry.attributes || !n.geometry.attributes.position) {
        return;
      }
      const posAttr = n.geometry.attributes.position;
      const wigAttr = ensureMeshWiggleAttribute(n).attr;

      const stdMat = originalMaterials.get(n) || (Array.isArray(n.material) ? n.material[0] : n.material);
      if (!primaryStdMat && stdMat) primaryStdMat = stdMat;

      const matWorld = n.matrixWorld.clone();
      const invMatWorld = new THREE.Matrix4().copy(matWorld).invert();
      const normalMat = new THREE.Matrix3().getNormalMatrix(matWorld);
      const invNormalMat = new THREE.Matrix3().getNormalMatrix(invMatWorld);

      meshRecords.push({
        mesh: n,
        stdMat,
        posAttr,
        wigAttr,
        normAttr: n.geometry.attributes.normal || null,
        uvAttr: n.geometry.attributes.uv || null,
        index: n.geometry.index || null,
        vertexOffset: totalVerts,
        vertexCount: posAttr.count,
        matWorld,
        invMatWorld,
        normalMat,
        invNormalMat,
      });
      totalVerts += posAttr.count;
    });

    // Setup mutable CanvasTexture for 3D brush painting & eyedropper
    let paintCanvas = null;
    let paintCtx = null;
    let paintTexture = null;
    let initialImageData = null;
    let liveImageData = null;
    let texWidth = 0;
    let texHeight = 0;

    if (primaryStdMat) {
      const origMap = primaryStdMat.map || null;
      const origImg = origMap ? origMap.image : null;
      texWidth = (origImg && (origImg.width || origImg.naturalWidth)) || 1024;
      texHeight = (origImg && (origImg.height || origImg.naturalHeight)) || 1024;

      paintCanvas = document.createElement("canvas");
      paintCanvas.width = texWidth;
      paintCanvas.height = texHeight;
      paintCtx = paintCanvas.getContext
        ? paintCanvas.getContext("2d", { willReadFrequently: true }) || paintCanvas.getContext("2d")
        : null;

      if (paintCtx) {
        if (origImg) {
          paintCtx.drawImage(origImg, 0, 0, texWidth, texHeight);
        } else {
          const fillHex =
            primaryStdMat.color && typeof primaryStdMat.color.getHexString === "function"
              ? "#" + primaryStdMat.color.getHexString()
              : "#94a3b8";
          paintCtx.fillStyle = fillHex;
          paintCtx.fillRect(0, 0, texWidth, texHeight);
          if (primaryStdMat.color && typeof primaryStdMat.color.setHex === "function") {
            primaryStdMat.color.setHex(0xffffff);
          }
        }
        initialImageData = paintCtx.getImageData(0, 0, texWidth, texHeight);
        liveImageData = new ImageData(
          new Uint8ClampedArray(initialImageData.data),
          texWidth,
          texHeight
        );
      }

      if (typeof THREE.CanvasTexture === "function") {
        paintTexture = new THREE.CanvasTexture(paintCanvas);
        paintTexture.flipY = origMap ? !!origMap.flipY : false;
        paintTexture.encoding =
          origMap && origMap.encoding ? origMap.encoding : THREE.sRGBEncoding;
        if (origMap) {
          paintTexture.wrapS = origMap.wrapS;
          paintTexture.wrapT = origMap.wrapT;
        }
        applyTextureFilter(paintTexture);

        const swappedOld = new Set();
        for (const rec of meshRecords) {
          const m = rec.stdMat;
          if (!m) continue;
          if (m.map && m.map !== paintTexture) swappedOld.add(m.map);
          m.map = paintTexture;
          m.needsUpdate = true;
        }
        swappedOld.forEach((oldTex) => {
          if (typeof oldTex.dispose === "function") oldTex.dispose();
        });
      }
    }

    // Build concatenated world-space bind positions, wiggle attributes, and welded vertex clusters
    const worldPositions = new Float32Array(totalVerts * 3);
    const wiggleValues = new Float32Array(totalVerts * 3);
    const tmpV = new THREE.Vector3();
    for (const rec of meshRecords) {
      const pArr = rec.posAttr.array;
      const wArr = rec.wigAttr ? rec.wigAttr.array : null;
      for (let i = 0; i < rec.vertexCount; i++) {
        tmpV.set(pArr[i * 3], pArr[i * 3 + 1], pArr[i * 3 + 2]).applyMatrix4(rec.matWorld);
        const dst = (rec.vertexOffset + i) * 3;
        worldPositions[dst] = tmpV.x;
        worldPositions[dst + 1] = tmpV.y;
        worldPositions[dst + 2] = tmpV.z;
        if (wArr) {
          wiggleValues[dst] = wArr[i * 3];
          wiggleValues[dst + 1] = wArr[i * 3 + 1];
          wiggleValues[dst + 2] = wArr[i * 3 + 2];
        }
      }
    }
    const initialWorldPositions = new Float32Array(worldPositions);

    const clusterMap = new Map();
    const vertToCluster = new Int32Array(totalVerts);
    const clusterMembersList = [];
    const clusterCenterList = [];

    for (let v = 0; v < totalVerts; v++) {
      const x = worldPositions[v * 3];
      const y = worldPositions[v * 3 + 1];
      const z = worldPositions[v * 3 + 2];
      const key = `${Math.round(x * 1e5)}_${Math.round(y * 1e5)}_${Math.round(z * 1e5)}`;
      let cid = clusterMap.get(key);
      if (cid === undefined) {
        cid = clusterMembersList.length;
        clusterMap.set(key, cid);
        clusterMembersList.push([v]);
        clusterCenterList.push(x, y, z);
      } else {
        clusterMembersList[cid].push(v);
      }
      vertToCluster[v] = cid;
    }

    const clusterCount = clusterMembersList.length;
    const clusterCenters = new Float32Array(clusterCenterList);
    const clusterNormals = new Float32Array(clusterCount * 3);
    const clusterAdjSets = Array.from({ length: clusterCount }, () => new Set());
    const triData = [];

    for (const rec of meshRecords) {
      const idxArr = rec.index ? rec.index.array : null;
      const triCount = idxArr ? Math.floor(idxArr.length / 3) : Math.floor(rec.vertexCount / 3);
      const uvArr = rec.uvAttr ? rec.uvAttr.array : null;
      const flipY = paintTexture ? !!paintTexture.flipY : false;

      for (let t = 0; t < triCount; t++) {
        const li0 = idxArr ? idxArr[t * 3] : t * 3;
        const li1 = idxArr ? idxArr[t * 3 + 1] : t * 3 + 1;
        const li2 = idxArr ? idxArr[t * 3 + 2] : t * 3 + 2;
        const gv0 = rec.vertexOffset + li0;
        const gv1 = rec.vertexOffset + li1;
        const gv2 = rec.vertexOffset + li2;

        const c0 = vertToCluster[gv0];
        const c1 = vertToCluster[gv1];
        const c2 = vertToCluster[gv2];
        if (c0 !== c1) {
          clusterAdjSets[c0].add(c1);
          clusterAdjSets[c1].add(c0);
        }
        if (c1 !== c2) {
          clusterAdjSets[c1].add(c2);
          clusterAdjSets[c2].add(c1);
        }
        if (c2 !== c0) {
          clusterAdjSets[c2].add(c0);
          clusterAdjSets[c0].add(c2);
        }

        let u0 = 0,
          v0 = 0,
          u1 = 0,
          v1 = 0,
          u2 = 0,
          v2 = 0;
        let hasUV = false;
        if (uvArr && texWidth > 0 && texHeight > 0) {
          hasUV = true;
          u0 = uvArr[li0 * 2] * texWidth;
          v0 = (flipY ? 1 - uvArr[li0 * 2 + 1] : uvArr[li0 * 2 + 1]) * texHeight;
          u1 = uvArr[li1 * 2] * texWidth;
          v1 = (flipY ? 1 - uvArr[li1 * 2 + 1] : uvArr[li1 * 2 + 1]) * texHeight;
          u2 = uvArr[li2 * 2] * texWidth;
          v2 = (flipY ? 1 - uvArr[li2 * 2 + 1] : uvArr[li2 * 2 + 1]) * texHeight;
        }

        triData.push({
          gv0,
          gv1,
          gv2,
          c0,
          c1,
          c2,
          hasUV,
          u0,
          v0,
          u1,
          v1,
          u2,
          v2,
          uvMinX: Math.floor(Math.min(u0, u1, u2)) - 2,
          uvMaxX: Math.ceil(Math.max(u0, u1, u2)) + 2,
          uvMinY: Math.floor(Math.min(v0, v1, v2)) - 2,
          uvMaxY: Math.ceil(Math.max(v0, v1, v2)) + 2,
          nx: 0,
          ny: 0,
          nz: 0,
          minX: 0,
          maxX: 0,
          minY: 0,
          maxY: 0,
          minZ: 0,
          maxZ: 0,
        });
      }
    }

    const clusterAdj = clusterAdjSets.map((s) => Array.from(s));
    const clusterWiggle = new Float32Array(clusterCount * 3);
    for (let c = 0; c < clusterCount; c++) {
      const members = clusterMembersList[c];
      let fx = 0,
        fy = 0,
        fz = 0;
      for (let k = 0; k < members.length; k++) {
        const src = members[k] * 3;
        fx += wiggleValues[src];
        fy += wiggleValues[src + 1];
        fz += wiggleValues[src + 2];
      }
      const inv = members.length > 0 ? 1 / members.length : 0;
      clusterWiggle[c * 3] = fx * inv;
      clusterWiggle[c * 3 + 1] = fy * inv;
      clusterWiggle[c * 3 + 2] = fz * inv;
    }

    group.rotation.y = savedRotY;
    group.updateMatrixWorld(true);

    const model = {
      meshRecords,
      totalVerts,
      paintCanvas,
      paintCtx,
      paintTexture,
      texWidth,
      texHeight,
      initialImageData,
      liveImageData,
      strokeWeights: texWidth * texHeight > 0 ? new Float32Array(texWidth * texHeight) : null,
      worldPositions,
      initialWorldPositions,
      sculptBasePositions: null,
      wiggleValues,
      initialWiggleValues: new Float32Array(wiggleValues),
      clusterWiggle,
      activeWiggleVerts: 0,
      vertToCluster,
      clusterCount,
      clusterMembersList,
      clusterCenters,
      clusterNormals,
      clusterAdj,
      triData,
      undoStack: [],
      redoStack: [],
      permanentlyDirtyPaint: false,
      permanentlyDirtyGeom: false,
      permanentlyDirtyWiggle: false,
      permanentlyDirtyJoints: false,
      initialHasRealTexture: !!initialHasRealTexture,
      hasRealTexture: !!initialHasRealTexture,
      bucketCache: null,
      paletteCache: null,
      paletteDirty: true,
      cutoutOn: null, // PAINT-ALPHA: alpha cutout material on (set by syncCutoutMaterial)
    };

    writeClustersToWiggle(model);
    model.initialWiggleValues = new Float32Array(model.wiggleValues);
    refreshTriangleCache(model);
    computeModelPalette(model);
    return model;
  }

  function refreshTriangleCache(model, overridePos = null) {
    if (!model) return;
    const pos = overridePos || model.worldPositions;
    const tris = model.triData;
    for (let i = 0; i < tris.length; i++) {
      const t = tris[i];
      const i0 = t.gv0 * 3;
      const i1 = t.gv1 * 3;
      const i2 = t.gv2 * 3;
      const ax = pos[i0],
        ay = pos[i0 + 1],
        az = pos[i0 + 2];
      const bx = pos[i1],
        by = pos[i1 + 1],
        bz = pos[i1 + 2];
      const cx = pos[i2],
        cy = pos[i2 + 1],
        cz = pos[i2 + 2];

      const abx = bx - ax,
        aby = by - ay,
        abz = bz - az;
      const acx = cx - ax,
        acy = cy - ay,
        acz = cz - az;
      let nx = aby * acz - abz * acy;
      let ny = abz * acx - abx * acz;
      let nz = abx * acy - aby * acx;
      const len = Math.hypot(nx, ny, nz);
      if (len > 1e-10) {
        nx /= len;
        ny /= len;
        nz /= len;
      } else {
        nx = 0;
        ny = 1;
        nz = 0;
      }
      t.nx = nx;
      t.ny = ny;
      t.nz = nz;
      t.minX = Math.min(ax, bx, cx);
      t.maxX = Math.max(ax, bx, cx);
      t.minY = Math.min(ay, by, cy);
      t.maxY = Math.max(ay, by, cy);
      t.minZ = Math.min(az, bz, cz);
      t.maxZ = Math.max(az, bz, cz);
    }
  }

  function syncMeshGeometryAndNormals(model, recomputeNormals = true, overridePos = null) {
    if (!model) return;
    const pos = overridePos || model.worldPositions;
    const cNormals = model.clusterNormals;
    const tris = model.triData;

    if (recomputeNormals) {
      cNormals.fill(0);
      for (let i = 0; i < tris.length; i++) {
        const t = tris[i];
        const i0 = t.gv0 * 3;
        const i1 = t.gv1 * 3;
        const i2 = t.gv2 * 3;
        const abx = pos[i1] - pos[i0],
          aby = pos[i1 + 1] - pos[i0 + 1],
          abz = pos[i1 + 2] - pos[i0 + 2];
        const acx = pos[i2] - pos[i0],
          acy = pos[i2 + 1] - pos[i0 + 1],
          acz = pos[i2 + 2] - pos[i0 + 2];
        // Area-weighted face normal
        const nx = aby * acz - abz * acy;
        const ny = abz * acx - abx * acz;
        const nz = abx * acy - aby * acx;

        const c0 = t.c0 * 3,
          c1 = t.c1 * 3,
          c2 = t.c2 * 3;
        cNormals[c0] += nx;
        cNormals[c0 + 1] += ny;
        cNormals[c0 + 2] += nz;
        cNormals[c1] += nx;
        cNormals[c1 + 1] += ny;
        cNormals[c1 + 2] += nz;
        cNormals[c2] += nx;
        cNormals[c2 + 1] += ny;
        cNormals[c2 + 2] += nz;
      }
      for (let c = 0; c < model.clusterCount; c++) {
        const b = c * 3;
        const len = Math.hypot(cNormals[b], cNormals[b + 1], cNormals[b + 2]);
        if (len > 1e-10) {
          cNormals[b] /= len;
          cNormals[b + 1] /= len;
          cNormals[b + 2] /= len;
        } else {
          cNormals[b] = 0;
          cNormals[b + 1] = 1;
          cNormals[b + 2] = 0;
        }
      }
    }

    const tmpV = new THREE.Vector3();
    const tmpN = new THREE.Vector3();
    for (const rec of model.meshRecords) {
      const pArr = rec.posAttr.array;
      const nArr = rec.normAttr ? rec.normAttr.array : null;
      for (let i = 0; i < rec.vertexCount; i++) {
        const gv = rec.vertexOffset + i;
        const src = gv * 3;
        tmpV.set(pos[src], pos[src + 1], pos[src + 2]).applyMatrix4(rec.invMatWorld);
        pArr[i * 3] = tmpV.x;
        pArr[i * 3 + 1] = tmpV.y;
        pArr[i * 3 + 2] = tmpV.z;
        if (nArr && recomputeNormals) {
          const cb = model.vertToCluster[gv] * 3;
          tmpN
            .set(cNormals[cb], cNormals[cb + 1], cNormals[cb + 2])
            .applyMatrix3(rec.invNormalMat)
            .normalize();
          nArr[i * 3] = tmpN.x;
          nArr[i * 3 + 1] = tmpN.y;
          nArr[i * 3 + 2] = tmpN.z;
        }
      }
      rec.posAttr.needsUpdate = true;
      if (rec.normAttr && recomputeNormals) rec.normAttr.needsUpdate = true;
      rec.mesh.geometry.computeBoundingBox();
      rec.mesh.geometry.computeBoundingSphere();
    }
  }

  function writeClustersToWorldPositions(model) {
    for (let c = 0; c < model.clusterCount; c++) {
      const cx = model.clusterCenters[c * 3];
      const cy = model.clusterCenters[c * 3 + 1];
      const cz = model.clusterCenters[c * 3 + 2];
      const members = model.clusterMembersList[c];
      for (let k = 0; k < members.length; k++) {
        const dst = members[k] * 3;
        model.worldPositions[dst] = cx;
        model.worldPositions[dst + 1] = cy;
        model.worldPositions[dst + 2] = cz;
      }
    }
  }

  function rebuildClusterCentersFromWorld(model) {
    for (let c = 0; c < model.clusterCount; c++) {
      const v0 = model.clusterMembersList[c][0] * 3;
      model.clusterCenters[c * 3] = model.worldPositions[v0];
      model.clusterCenters[c * 3 + 1] = model.worldPositions[v0 + 1];
      model.clusterCenters[c * 3 + 2] = model.worldPositions[v0 + 2];
    }
  }

  function writeClustersToWiggle(model) {
    if (!model || !model.clusterWiggle || !model.wiggleValues) return;
    let activeCount = 0;
    for (let c = 0; c < model.clusterCount; c++) {
      const wx = model.clusterWiggle[c * 3];
      const wy = model.clusterWiggle[c * 3 + 1];
      const wz = model.clusterWiggle[c * 3 + 2];
      const members = model.clusterMembersList[c];
      if (wx > 0.02) activeCount += members.length;
      for (let k = 0; k < members.length; k++) {
        const dst = members[k] * 3;
        model.wiggleValues[dst] = wx;
        model.wiggleValues[dst + 1] = wy;
        model.wiggleValues[dst + 2] = wz;
      }
    }
    model.activeWiggleVerts = activeCount;
    for (const rec of model.meshRecords) {
      if (!rec.wigAttr) continue;
      const wArr = rec.wigAttr.array;
      for (let i = 0; i < rec.vertexCount; i++) {
        const src = (rec.vertexOffset + i) * 3;
        wArr[i * 3] = model.wiggleValues[src];
        wArr[i * 3 + 1] = model.wiggleValues[src + 1];
        wArr[i * 3 + 2] = model.wiggleValues[src + 2];
      }
      rec.wigAttr.needsUpdate = true;
    }
  }

  function rebuildClusterWiggleFromValues(model) {
    if (!model || !model.clusterWiggle || !model.wiggleValues) return;
    for (let c = 0; c < model.clusterCount; c++) {
      const v0 = model.clusterMembersList[c][0] * 3;
      model.clusterWiggle[c * 3] = model.wiggleValues[v0];
      model.clusterWiggle[c * 3 + 1] = model.wiggleValues[v0 + 1];
      model.clusterWiggle[c * 3 + 2] = model.wiggleValues[v0 + 2];
    }
  }

  // --- GLB Loading & Ghost Overlay ---

  function loadGLB(url, preserveCamera = false) {
    const token = ++modelLoadToken;
    if (!url) {
      clearCurrentModel();
      const emptyInfo = {
        verts: 0,
        tris: 0,
        faces: 0,
        vertices: 0,
        hasRig: false,
        boneCount: 0,
        animations: [],
        hasWiggle: false,
        wiggleVerts: 0,
      };
      if (typeof LiteViewer.onModelLoaded === "function") LiteViewer.onModelLoaded(emptyInfo);
      return Promise.resolve(emptyInfo);
    }

    return new Promise((resolve, reject) => {

      const loader = new THREE.GLTFLoader();
      loadEditorGltf(loader,
        url,
        (gltf) => {
          if (token !== modelLoadToken) {
            disposeObject3D(gltf.scene, originalMaterials);
            resolve({ superseded: true }); // BUGBASH-F2: settle, so awaiting callers (and busy) never hang
            return;
          }

          clearCurrentModel();

          const root = gltf.scene;
          const group = new THREE.Group();
          group.add(root);

          const parsed = inspectGltfScene(root, originalMaterials);
          const { verts, tris, hasEmbeddedNearest, hadEmbeddedMap, boneCount, orderedBones } = parsed;
          const clips = Array.isArray(gltf.animations) ? gltf.animations : [];

          if (!state.nearestFilterPinned) {
            state.nearestFilter = !!(state.ps1 || hasEmbeddedNearest);
          }
          const nearestBtn = document.getElementById("hud-nearest");
          if (nearestBtn && nearestBtn.classList) {
            nearestBtn.classList.toggle("active", state.nearestFilter);
          }
          if (typeof window.syncViewControls === "function") {
            window.syncViewControls();
          }

          currentGroup = group;
          if (ghostGroup) group.rotation.y = ghostGroup.rotation.y;
          scene.add(group);
          captureMirrorReferenceWidth();
          syncFloorToModel();
          syncMirrorPlaneGuide(true);
          refreshMirrorAdjust();

          editModel = initEditModel(group, root, hadEmbeddedMap);
          stampAttachModel(); // STAMP-LAYERS: every layer's heat on the new mesh
          overlayAttachModel(); // TEXTURE-OVERLAY: the previous model's overlays go
          wpAttachModel(editModel); // WEIGHT-PAINT: skin rows, bones, heat of the new mesh
          attachProjectionBase();
          hfAttachModel(); // HIDDEN-FILL
          if (editModel) syncCutoutMaterial(editModel); // PAINT-ALPHA: atlas saved with transparent texels
          applyMaterialState();
          if (typeof syncTriWire === "function") syncTriWire();
          if (typeof rebuildOutlineMeshes === "function") rebuildOutlineMeshes();

          if (boneCount > 0) {
            skeletonHelper = new THREE.SkeletonHelper(root);
            if (skeletonHelper.bones && skeletonHelper.bones.length > 0) {
              skeletonHelper.visible = state.skeletonVisible && brush.tool !== "joints";
              skeletonHelper.renderOrder = 999;
              if (skeletonHelper.material) {
                skeletonHelper.material.depthTest = false;
                skeletonHelper.material.depthWrite = false;
                skeletonHelper.material.transparent = true;
                skeletonHelper.material.opacity = 0.92;
              }
              scene.add(skeletonHelper);
            } else {
              skeletonHelper.geometry.dispose();
              skeletonHelper.material.dispose();
              skeletonHelper = null;
            }
            const wigBones = findWiggleBones(orderedBones);
            wigglePhys.headBone = wigBones.headBone;
            wigglePhys.hipsBone = wigBones.hipsBone;
            seedFallbackJointsFromSkeleton(group, orderedBones);
          }

          currentClips = clips;
          if (clips.length > 0 || boneCount > 0 || root.children.length > 0) {
            mixer = new THREE.AnimationMixer(root);
            mixer.timeScale = state.animSpeed;
          }

          if (!preserveCamera) resetCamera();

          notifyEditStateChanged();
          partsAfterLoad(); // PROPS-PARTS: re-apply part highlight / gizmo on the new model
          if (typeof vsAfterLoad === "function") vsAfterLoad();

          const wiggleVerts = editModel ? editModel.activeWiggleVerts || 0 : 0;
          const info = {
            verts,
            tris,
            faces: tris,
            vertices: verts,
            hasRig: boneCount > 0,
            boneCount,
            animations: clips.map((c) => c.name),
            hasWiggle: wiggleVerts > 0,
            wiggleVerts,
          };
          if (typeof LiteViewer.onModelLoaded === "function") LiteViewer.onModelLoaded(info);
          resolve(info);
        },
        undefined,
        (err) => {
          if (token !== modelLoadToken) return resolve({ superseded: true }); // BUGBASH-F2
          reject(err);
        }
      );
    });
  }

  const VALID_REF_STYLES = new Set(["textured", "clay", "xray", "wireframe"]);
  let layeredLoadSeq = 0;

  function normalizeRefStyle(style, fallback = "textured") {
    const s = String(style || "").toLowerCase();
    return VALID_REF_STYLES.has(s) ? s : fallback;
  }

  function resolveRefOpacity(style, opacity) {
    if (opacity !== undefined && opacity !== null && Number.isFinite(Number(opacity))) {
      return Math.max(0.05, Math.min(1.0, Number(opacity)));
    }
    if (style === "xray") return 0.35;
    if (style === "wireframe") return 0.32;
    return 1.0;
  }

  function sceneHasSkinnedMesh(root) {
    let found = false;
    if (root) {
      root.traverse((n) => {
        if (n.isSkinnedMesh) found = true;
      });
    }
    return found;
  }

  function applyRefLayerStyle(group, origMap, style, opacity) {
    if (!group) return;
    const s = normalizeRefStyle(style, "textured");
    const op = resolveRefOpacity(s, opacity);
    const useNearest = !!(state.nearestFilter || state.ps1);

    group.traverse((node) => {
      if (!node.isMesh) return;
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
        stdMat.userData._origAlphaTest = stdMat.alphaTest || 0;
        stdMat.userData._origSide = stdMat.side !== undefined ? stdMat.side : THREE.FrontSide;
      }

      const needsSkinning = !!(node.isSkinnedMesh || stdMat.skinning);
      const prevMat = node.material;
      let nextMat = null;

      if (s === "wireframe") {
        nextMat = new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          wireframe: true,
          transparent: true,
          opacity: op,
          depthWrite: false,
          skinning: needsSkinning,
        });
      } else if (s === "xray") {
        nextMat = new THREE.MeshStandardMaterial({
          color: 0x67d4f8,
          emissive: 0x164e63,
          emissiveIntensity: 0.45,
          roughness: 0.72,
          metalness: 0.0,
          transparent: true,
          opacity: op,
          depthWrite: false,
          side: THREE.FrontSide,
          skinning: needsSkinning,
        });
      } else if (s === "clay" || !stdMat.map) {
        const useTrans = op < 0.999;
        nextMat = new THREE.MeshStandardMaterial({
          color: 0xb9c2d0,
          roughness: 0.82,
          metalness: 0.0,
          flatShading: true,
          wireframe: false,
          side: THREE.DoubleSide,
          transparent: useTrans,
          opacity: op,
          depthWrite: !useTrans,
          skinning: needsSkinning,
        });
      } else {
        // "textured"
        applyTextureFilterTo(stdMat.map, useNearest);
        const useTrans = op < 0.999 || stdMat.userData._origTransparent;
        const finalOp = op < 0.999 ? op : stdMat.userData._origOpacity;
        if (state.unlit) {
          nextMat = new THREE.MeshBasicMaterial({
            map: stdMat.map,
            color: 0xffffff,
            vertexColors: !!stdMat.vertexColors,
            side: stdMat.userData._origSide,
            transparent: useTrans,
            opacity: finalOp,
            depthWrite: op >= 0.999,
            alphaTest: stdMat.userData._origAlphaTest,
            skinning: needsSkinning,
          });
          applyTextureFilterTo(nextMat.map, useNearest);
          lightPatchRefMaterial(nextMat);
        } else {
          stdMat.wireframe = false;
          if ("flatShading" in stdMat) stdMat.flatShading = !!state.flatShading;
          if (needsSkinning) stdMat.skinning = true;
          stdMat.transparent = useTrans;
          stdMat.opacity = finalOp;
          stdMat.depthWrite = op >= 0.999;
          stdMat.side = stdMat.userData._origSide;
          stdMat.needsUpdate = true;
          nextMat = stdMat;
        }
      }

      node.material = nextMat;
      if (prevMat && prevMat !== stdMat && prevMat !== nextMat && typeof prevMat.dispose === "function") {
        prevMat.dispose();
      }
    });
  }

  function syncRefLayerToPlayback(layer) {
    if (!layer || !layer.group) return;
    const name = state.currentAnimation || "bind";
    if (name === "bind" || !layer.mixer) {
      if (layer.mixer) layer.mixer.stopAllAction();
      layer.action = null;
      if (typeof resetSkinnedPose === "function") resetSkinnedPose(layer.group);
      return;
    }
    const ownClips = Array.isArray(layer.clips) ? layer.clips : [];
    const clip =
      ownClips.find((c) => c.name === name) ||
      THREE.AnimationClip.findByName(ownClips, name) ||
      currentClips.find((c) => c.name === name) ||
      THREE.AnimationClip.findByName(currentClips, name);
    if (!clip) {
      layer.mixer.stopAllAction();
      layer.action = null;
      if (typeof resetSkinnedPose === "function") resetSkinnedPose(layer.group);
      return;
    }
    const nextAction = layer.mixer.clipAction(clip);
    layer.mixer.stopAllAction();
    nextAction.reset();
    nextAction.setLoop(state.animLoop ? THREE.LoopRepeat : THREE.LoopOnce, Infinity);
    nextAction.clampWhenFinished = true;
    nextAction.enabled = true;
    layer.mixer.timeScale = state.animSpeed;
    nextAction.play();
    layer.action = nextAction;
    if (activeAction && typeof seekClipAction === "function") {
      seekClipAction(layer.mixer, nextAction, activeAction.time);
    } else {
      layer.mixer.update(0);
    }
  }

  function setBaseOverlay(url, opts = {}) {
    const style = normalizeRefStyle(opts && opts.style, "textured");
    const opacity = resolveRefOpacity(style, opts && opts.opacity);
    if (!url) {
      ghostLoadToken += 1;
      removeGhostGroup();
      return Promise.resolve(false);
    }

    if (url === baseOverlayState.url) {
      baseOverlayState.style = style;
      baseOverlayState.opacity = opacity;
      if (ghostGroup) {
        applyRefLayerStyle(ghostGroup, baseOverlayState.origMats, style, opacity);
        return Promise.resolve(true);
      }
      if (baseOverlayState.promise) return baseOverlayState.promise;
    }

    const token = ++ghostLoadToken;
    removeGhostGroup();
    baseOverlayState.url = url;
    baseOverlayState.style = style;
    baseOverlayState.opacity = opacity;

    const p = new Promise((resolve, reject) => {
      const loader = new THREE.GLTFLoader();
      loadEditorGltf(loader,
        url,
        (gltf) => {
          if (token !== ghostLoadToken) {
            disposeObject3D(gltf.scene, originalMaterials);
            resolve(false);
            return;
          }

          const origMats = new WeakMap();
          inspectGltfScene(gltf.scene, origMats);
          baseOverlayState.origMats = origMats;
          baseOverlayState.clips = Array.isArray(gltf.animations) ? gltf.animations : [];

          const group = new THREE.Group();
          group.name = "__base_overlay__";
          group.add(gltf.scene);
          if (currentGroup) group.rotation.y = currentGroup.rotation.y;
          applyRefLayerStyle(group, origMats, baseOverlayState.style, baseOverlayState.opacity);

          ghostGroup = group;
          baseOverlayState.group = group;
          if (scene) scene.add(ghostGroup);

          if (sceneHasSkinnedMesh(gltf.scene) || baseOverlayState.clips.length > 0) {
            baseOverlayState.mixer = new THREE.AnimationMixer(gltf.scene);
            baseOverlayState.mixer.timeScale = state.animSpeed;
            syncRefLayerToPlayback(baseOverlayState);
          }

          baseOverlayState.promise = null;
          resolve(true);
        },
        undefined,
        (err) => {
          if (token !== ghostLoadToken) return resolve(false);
          baseOverlayState.url = null;
          baseOverlayState.promise = null;
          reject(err);
        }
      );
    });
    baseOverlayState.promise = p;
    return p;
  }

  function setLayeredOutfits(items) {
    const list = Array.isArray(items) ? items : [];
    const desired = new Map();
    for (const item of list) {
      if (item && item.id && item.url) desired.set(String(item.id), item);
    }

    Array.from(layeredOutfits.keys()).forEach((id) => {
      if (!desired.has(id)) removeLayeredOutfit(id);
    });

    const promises = [];
    desired.forEach((item, id) => {
      const style = normalizeRefStyle(item.style, "textured");
      const opacity = resolveRefOpacity(style, item.opacity);
      const existing = layeredOutfits.get(id);
      if (existing && existing.url === item.url) {
        existing.style = style;
        existing.opacity = opacity;
        if (existing.group) {
          applyRefLayerStyle(existing.group, existing.origMats, style, opacity);
          promises.push(Promise.resolve(true));
        } else if (existing.promise) {
          promises.push(existing.promise);
        }
        return;
      }

      if (existing) removeLayeredOutfit(id);

      const loadToken = ++layeredLoadSeq;
      const entry = {
        id,
        url: item.url,
        style,
        opacity,
        group: null,
        origMats: new WeakMap(),
        clips: [],
        mixer: null,
        action: null,
        loadToken,
        promise: null,
      };
      layeredOutfits.set(id, entry);

      const p = new Promise((resolve, reject) => {
        const loader = new THREE.GLTFLoader();
        loadEditorGltf(loader,
          item.url,
          (gltf) => {
            const cur = layeredOutfits.get(id);
            if (!cur || cur !== entry || cur.loadToken !== loadToken) {
              disposeObject3D(gltf.scene);
              resolve(false);
              return;
            }
            inspectGltfScene(gltf.scene, entry.origMats);
            entry.clips = Array.isArray(gltf.animations) ? gltf.animations : [];

            const group = new THREE.Group();
            group.name = `__layered_outfit_${id}__`;
            group.add(gltf.scene);
            if (currentGroup) group.rotation.y = currentGroup.rotation.y;
            else if (ghostGroup) group.rotation.y = ghostGroup.rotation.y;
            applyRefLayerStyle(group, entry.origMats, entry.style, entry.opacity);

            entry.group = group;
            if (scene) scene.add(group);

            if (sceneHasSkinnedMesh(gltf.scene) || entry.clips.length > 0) {
              entry.mixer = new THREE.AnimationMixer(gltf.scene);
              entry.mixer.timeScale = state.animSpeed;
              syncRefLayerToPlayback(entry);
            }

            entry.promise = null;
            resolve(true);
          },
          undefined,
          (err) => {
            const cur = layeredOutfits.get(id);
            if (!cur || cur !== entry || cur.loadToken !== loadToken) return resolve(false);
            layeredOutfits.delete(id);
            reject(err);
          }
        );
      });
      entry.promise = p;
      promises.push(p);
    });

    return Promise.all(promises);
  }

  function refreshRefLayersStyle() {
    if (ghostGroup) applyRefLayerStyle(ghostGroup, baseOverlayState.origMats, baseOverlayState.style, baseOverlayState.opacity);
    layeredOutfits.forEach((entry) => {
      if (entry && entry.group) applyRefLayerStyle(entry.group, entry.origMats, entry.style, entry.opacity);
    });
  }

  function setGhostGLB(url) {
    return setBaseOverlay(url, { style: "wireframe", opacity: 0.28 });
  }


function loadEditorGltf(loader, url, loaded, progress, failed) {
  ps.assets.bytes(url).then(bytes => loader.parse(bytes, "", loaded, failed)).catch(failed);
}
