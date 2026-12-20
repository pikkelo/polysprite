"""An adjustable mirror plane reflects positions in bind space and vectors about the X axis."""
import json
import struct
from harness import E2ETest, Suite, api, http, ws_import, ws_save


def _resize_to_double_height(tc, rigged):
    if rigged:
        from harness import ws_rig
        ws_rig()
        tc.editor_js("async () => applySessionSnapshot(null,true)")
        tc.wait_mesh_loaded()
        ws_save("mirror_center")
        tc.editor_js("async () => applySessionSnapshot(null,false)")
        tc.wait_idle()
    tc.editor_js("() => changeMirrorCenter(0.2)")
    before=tc.editor_js("LiteViewer.getBrushOptions()")
    old_height=tc.editor_js("LiteViewer.getMirrorResizeBounds().height")
    old_width=tc.editor_js("mirrorBindBounds().getSize(new THREE.Vector3()).x")
    old_stage=tc.editor_js("uiState.loadedMeshUrl.split('?')[0]")
    tc.assertAlmostEqual(before["mirrorCenter"],0.2)
    tc.assertAlmostEqual(before["mirrorPlaneX"],before["mirrorReferenceWidth"]*0.2)
    # Use the same Fit to Height action artists invoke, including its rig removal confirmation.
    tc.editor_js("""height => {
        document.getElementById('mesh-height').value=String(height);
        window.__mirrorFitDone=false;
        alignActiveMesh().finally(()=>{window.__mirrorFitDone=true;});
    }""",old_height*2)
    if rigged:
        tc.wait_choice('Fit to height?')
        tc.choose('Fit to Height')
    tc.wait_editor("window.__mirrorFitDone",60,"actual mesh resize")
    tc.wait_mesh_loaded()
    after=tc.editor_js("LiteViewer.getBrushOptions()")
    new_stage=tc.editor_js("uiState.loadedMeshUrl.split('?')[0]")
    tc.assertAlmostEqual(tc.editor_js("LiteViewer.getMirrorResizeBounds().height"),old_height*2,places=5)
    tc.assertAlmostEqual(tc.editor_js("mirrorBindBounds().getSize(new THREE.Vector3()).x"),old_width*2,places=5)
    tc.assertAlmostEqual(after["mirrorCenter"],0.2)
    tc.assertAlmostEqual(after["mirrorReferenceWidth"],before["mirrorReferenceWidth"]*2,places=5)
    tc.assertAlmostEqual(after["mirrorPlaneX"],before["mirrorPlaneX"]*2,places=5)
    tc.assertEqual(tc.editor_js("LiteViewer.getUnsavedEditCount().count"),0,"resize scaling adds no pending mirror edit")
    if rigged:
        tc.assertTrue(old_stage.endswith('/rigged_mesh.glb'),old_stage)
        tc.assertTrue(new_stage.endswith(('/uv_mesh.glb','/base_mesh.glb')),new_stage)
    else:
        tc.assertEqual(new_stage,old_stage,"unrigged resize retains its existing stage")
    tc.editor_js("() => syncMirrorCenterControls()")
    tc.assertEqual(tc.editor.locator('#mirror-center-position').input_value(),'0.2')
    # Saving the intentional mesh resize leaves further mirror setting changes clean.
    ws_save("mirror_center")
    tc.editor_js("() => changeMirrorCenter(0.25)")
    tc.assertEqual(tc.editor_js("LiteViewer.getUnsavedEditCount().count"),0)


class MirrorCenter(E2ETest):
    viewport = {"width":1366,"height":768}

    def prepare(self):
        ws_import()
        ws_save("mirror_center")

    def open_model(self):
        self.goto_3d()

    def test_default_zero_and_setting_center_do_not_create_edits(self):
        self.open_model()
        initial=self.editor_js("LiteViewer.getBrushOptions()")
        self.assertEqual(initial["mirrorCenter"],0)
        self.assertEqual(initial["mirrorPlaneX"],0)
        self.assertGreater(initial["mirrorReferenceWidth"],0)
        before=self.editor_js("LiteViewer.getUnsavedEditCount()")
        result=self.editor_js("() => LiteViewer.setBrushOptions({mirrorX:true,mirrorCenter:0.2})")
        self.assertAlmostEqual(result["mirrorCenter"],0.2)
        self.assertAlmostEqual(result["mirrorPlaneX"],0.2*initial["mirrorReferenceWidth"])
        self.assertEqual(self.editor_js("LiteViewer.getUnsavedEditCount()"),before)
        self.editor_js("() => LiteViewer.setBrushOptions({mirrorCenter:0})")
        self.assertEqual(self.editor_js("LiteViewer.getUnsavedEditCount()"),before)

    def test_stamp_layers_reflect_stamps_and_deduplicate_at_the_chosen_seam(self):
        # Density (a weighted layer) and a mask layer like a plugin's share the stamp registry's stroke loop
        self.open_model()
        results=self.editor_js("""() => {
          const saved={...brush}, detail=getDetailStamps('mesh');
          stampLayer({id:'test:mask',onStroke:()=>{}});
          const density=stampLayerOf('detail:mesh'), mask=stampLayerOf('test:mask');
          const out=[];
          try {
            brush.mirrorX=true; brush.strength=1;
            for(const plane of [0,0.2]) {
              brush.mirrorPlaneX=plane;
              stampSet('detail:mesh',[]);stampSet('test:mask',[]);
              const p=new THREE.Vector3(0.6,0.4,0.1);
              stampDab(stampBeginStroke(density,null,'add'),p,0.04);
              stampDab(stampBeginStroke(mask,null),p,0.04);
              const added={detail:stampGet('detail:mesh').map(s=>s.slice(0,3)),mask:stampGet('test:mask').map(s=>s.slice(0,3))};
              stampDab(stampBeginStroke(density,null,'erase'),p,0.04);
              stampDab(stampBeginStroke(mask,{ctrlKey:true}),p,0.04);
              const erased=[stampGet('detail:mesh').length,stampGet('test:mask').length];
              const seam=new THREE.Vector3(plane,0.4,0.1);
              stampDab(stampBeginStroke(density,null,'add'),seam,0.04);
              stampDab(stampBeginStroke(mask,null),seam,0.04);
              out.push({plane,added,erased,seam:[stampGet('detail:mesh').length,stampGet('test:mask').length]});
            }
            return out;
          } finally {Object.assign(brush,saved);setDetailStamps(detail,'mesh');stampDropLayer('test:mask');}
        }""")
        for result,mirror_x in zip(results,[-0.6,-0.2]):
            for tool in ("detail","mask"):
                stamps=result["added"][tool]
                self.assertEqual(len(stamps),2)
                for actual,expected in zip(stamps[0],[0.6,0.4,0.1]):self.assertAlmostEqual(actual,expected)
                for actual,expected in zip(stamps[1],[mirror_x,0.4,0.1]):self.assertAlmostEqual(actual,expected)
            self.assertEqual(result["erased"],[0,0])
            self.assertEqual(result["seam"],[1,1])

    def test_paint_and_fill_pass_reflected_points_but_only_flip_normal_x(self):
        self.open_model()
        results=self.editor_js("""() => {
          const saved={...brush}, stamp=stampPaintAt, lookup=findClosestSurfaceUV;
          const oldModel=editModel, oldGroup=currentGroup, oldHidden={...hiddenFill};
          const out=[];
          try {
            brush.mirrorX=true;
            const p=new THREE.Vector3(0.6,0.4,0.1),n=new THREE.Vector3(0.3,0.4,0.5).normalize();
            for(const plane of [0,0.2]) {
              brush.mirrorPlaneX=plane;
              const calls=[];
              stampPaintAt=(_m,_s,p,n)=>{calls.push({point:p.toArray(),normal:n.toArray()});return false;};
              paintDab({}, {},p,n,0.04);
              const paint=calls.splice(0);
              // No valid texels: exercise the actual fill's reflected surface lookup without making a paint undo entry.
              const empty={paintCtx:{},liveImageData:{data:new Uint8ClampedArray(4)},texWidth:1,texHeight:1,
                bucketCache:{uvValidMask:new Uint8Array(1),seamNeighbors:new Map()}};
              findClosestSurfaceUV=(_m,p,n)=>{calls.push({point:p.toArray(),normal:n.toArray()});return null;};
              applyBucketFill(empty,null,{px:0,py:0,pLocal:p,nLocal:n});
              const fill=calls.splice(0);
              // Two independent hidden regions make the mirrored region an observable second result.
              const m={texWidth:2,texHeight:1,paintTexture:{flipY:false},meshRecords:[]};
              editModel=m;currentGroup=new THREE.Group();
              const regions={labels:new Int32Array([0,1]),order:new Int32Array([0,1]),offsets:new Int32Array([0,1,2])};
              Object.assign(hiddenFill,{status:'ready',part:regions,all:regions,forModel:m});
              findClosestSurfaceUV=(_m,p,n)=>{calls.push({point:p.toArray(),normal:n.toArray()});return {px:1,py:0};};
              const object=new THREE.Object3D();object.updateMatrixWorld(true);
              const hidden=hfTargets(m,{uv:{x:0.1,y:0.5},point:p,object,face:{normal:n}},'part');
              out.push({plane,paint,fill,hidden:calls.splice(0),regions:hidden.pixels.map(a=>Array.from(a))});
            }
            return out;
          } finally {
            stampPaintAt=stamp;findClosestSurfaceUV=lookup;editModel=oldModel;currentGroup=oldGroup;
            Object.assign(hiddenFill,oldHidden);Object.assign(brush,saved);
          }
        }""")
        normal=[0.3/(0.5**0.5),0.4/(0.5**0.5),0.5/(0.5**0.5)]
        for result,mirror_x in zip(results,[-0.6,-0.2]):
            self.assertEqual(len(result["paint"]),2)
            for tool in ("paint","fill","hidden"):
                reflected=result[tool][-1]
                for actual,expected in zip(reflected["point"],[mirror_x,0.4,0.1]):self.assertAlmostEqual(actual,expected)
                for actual,expected in zip(reflected["normal"],[-normal[0],normal[1],normal[2]]):self.assertAlmostEqual(actual,expected)
            self.assertEqual(result["regions"],[[0],[1]])

    def test_weights_parts_hover_and_sculpt_use_the_shifted_center(self):
        self.open_model()
        result=self.editor_js("""() => {
          const saved={...brush},oldModel=editModel,oldGroup=currentGroup,oldWp={...wpState};
          try {
            Object.assign(brush,{mirrorX:true,mirrorPlaneX:0.2,strength:1,softness:0,tool:'weights'});
            const P=new Float32Array([0.6,0,0,-0.2,0,0,-0.6,0,0]);
            const m={clusterCount:3,clusterCenters:new Float32Array(P),clusterMembersList:[[0],[1],[2]],
              clusterAdj:[[],[],[]],meshRecords:[],wp:{
                bones:[{idx:0,mirror:0,parent:-1},{idx:1,mirror:2,parent:0},{idx:2,mirror:1,parent:0}],
                locked:new Set(),paintable:new Uint8Array([1,1,1]),recs:[],
                J:new Uint16Array(12),W:new Float32Array([1,0,0,0,1,0,0,0,1,0,0,0])}};
            editModel=m;currentGroup=new THREE.Group();
            const p=new THREE.Vector3(0.6,0,0),radius=0.05;
            wpDab(m,{bone:1},p,radius,'add');
            const weights=[0,1,2].map(c=>Array.from(wpReadDense(m,c,new Float32Array(3))));
            const parts=wpPartJobs(m,p,radius,1).map(([selection,bone])=>({clusters:selection.clusters,bone}));
            Object.assign(wpState,{mode:'part',sel:1,partKey:''});
            const object=new THREE.Object3D();object.updateMatrixWorld(true);
            const hit={point:p,object,distance:1,face:{normal:new THREE.Vector3(0,0,1)}};
            wpPartPreview(hit);const keyA=wpState.partKey;
            brush.mirrorPlaneX=0;wpPartPreview(hit);const keyB=wpState.partKey;
            brush.mirrorPlaneX=0.2;
            const PS=new Float32Array([0.6,0,0,-0.2,0,0,-0.6,0,0,0,1,0]);
            const ms={clusterCount:4,clusterCenters:new Float32Array(PS),clusterAdj:[[3],[3],[3],[]]};
            applySculptSmoothStep(ms,p,radius);
            return {weights,parts,keyA,keyB,before:Array.from(PS),after:Array.from(ms.clusterCenters)};
          } finally {editModel=oldModel;currentGroup=oldGroup;Object.assign(brush,saved);Object.assign(wpState,oldWp);}
        }""")
        self.assertGreater(result["weights"][0][1],0)
        self.assertGreater(result["weights"][1][2],0)
        self.assertEqual(result["weights"][2],[1,0,0],"the old X=0 partner stays unchanged")
        self.assertEqual(result["parts"],[{"clusters":[0],"bone":1},{"clusters":[1],"bone":2}])
        self.assertNotEqual(result["keyA"],result["keyB"],"changing the plane invalidates the Part hover cache")
        self.assertLess(result["after"][0],result["before"][0])
        self.assertGreater(result["after"][3],result["before"][3],"the mirrored cluster smooths toward the anchor too")
        self.assertEqual(result["after"][6:],result["before"][6:])

    def test_animated_hits_keep_the_same_bind_space_mirror_coordinates(self):
        self.open_model()
        result=self.editor_js("""() => {
          const oldModel=editModel,oldGroup=currentGroup,saved={...brush},stamp=stampPaintAt;
          const geometry=new THREE.BufferGeometry();
          const positions=new Float32Array([0.5,0,0,0.7,0,0,0.5,0.2,0]);
          geometry.setAttribute('position',new THREE.BufferAttribute(positions,3));
          geometry.setAttribute('skinIndex',new THREE.Uint16BufferAttribute(new Uint16Array(12),4));
          geometry.setAttribute('skinWeight',new THREE.Float32BufferAttribute([1,0,0,0,1,0,0,0,1,0,0,0],4));
          const material=new THREE.MeshBasicMaterial({skinning:true});
          const mesh=new THREE.SkinnedMesh(geometry,material),bone=new THREE.Bone();
          mesh.add(bone);mesh.bind(new THREE.Skeleton([bone]));
          const group=new THREE.Group();group.add(mesh);group.position.set(2,3,4);group.rotation.y=0.3;
          const out=[];
          try {
            editModel={worldPositions:positions,meshRecords:[{mesh,vertexOffset:0}]};currentGroup=group;
            Object.assign(brush,{mirrorX:true,mirrorPlaneX:0.2});
            for(const angle of [0,0.7]) {
              bone.rotation.y=angle;bone.position.x=angle ? 0.15 : 0;
              group.updateMatrixWorld(true);mesh.skeleton.update();
              const point=new THREE.Vector3();
              for(const [i,w] of [[0,0.2],[1,0.3],[2,0.5]]) {
                const v=new THREE.Vector3().fromBufferAttribute(geometry.attributes.position,i);
                mesh.boneTransform(i,v);point.addScaledVector(v,w);
              }
              point.applyMatrix4(mesh.matrixWorld);
              const hit=hitToGlbSpace({object:mesh,point,face:{a:0,b:1,c:2,normal:new THREE.Vector3(0,0,1)}});
              const dabs=[];stampPaintAt=(_m,_s,p,n)=>dabs.push({point:p.toArray(),normal:n.toArray()});
              paintDab({}, {},hit.pLocal,hit.nLocal,0.02);
              out.push({bind:hit.pLocal.toArray(),scene:point.toArray(),dabs});
            }
            return out;
          } finally {
            editModel=oldModel;currentGroup=oldGroup;stampPaintAt=stamp;Object.assign(brush,saved);
            geometry.dispose();material.dispose();
          }
        }""")
        self.assertNotEqual(result[0]["scene"],result[1]["scene"],"the synthetic bone actually moved the visible hit")
        for pose in result:
            for actual,expected in zip(pose["bind"],[0.56,0.1,0]):self.assertAlmostEqual(actual,expected,places=6)
            for actual,expected in zip(pose["dabs"][1]["point"],[-0.16,0.1,0]):self.assertAlmostEqual(actual,expected,places=6)
            for actual,expected in zip(pose["dabs"][1]["normal"],[0,0,1]):self.assertAlmostEqual(actual,expected,places=6)


    def test_handle_drag_angles_escape_precision_and_reload(self):
        from pathlib import Path
        from harness import ARTIFACTS_DIR
        self.open_model()
        self.editor_js("() => { LiteViewer.setCameraView(0,0); setActiveEditTool('paint'); }")
        self.editor.locator('#btn-mirror-menu').click()
        self.editor.locator('#mirror-center-adjust').click()
        self.wait_editor("LiteViewer.getMirrorAdjustState().adjusting && !document.getElementById('mirror-center-handle').hidden")
        self.assertTrue(self.editor_js("LiteViewer.getBrushOptions().mirrorX"))
        self.assertEqual(self.editor_js("uiState.editTool"),'paint')
        camera_before=self.editor_js("LiteViewer.getViewAngles()")
        viewport=self.editor.locator('#viewport canvas').bounding_box()
        x,y=viewport['x']+viewport['width']/2,viewport['y']+viewport['height']/2
        self.page.mouse.move(x,y);self.page.mouse.down();self.page.mouse.move(x+45,y+12,steps=6);self.page.mouse.up()
        self.assertNotEqual(self.editor_js("LiteViewer.getViewAngles()"),camera_before,"adjustment permits orbit instead of painting")
        self.assertEqual(self.editor_js("LiteViewer.getUnsavedEditCount().count"),0)
        self.editor_js("() => LiteViewer.setCameraView(0,0)")
        handle=self.editor.locator('#mirror-center-handle')
        def drag(dx,dy=0,cancel=False):
            r=handle.bounding_box();x,y=r['x']+r['width']/2,r['y']+r['height']/2
            self.page.mouse.move(x,y);self.page.mouse.down()
            self.page.mouse.move(x+dx,y+dy,steps=6)
            if cancel:self.page.keyboard.press('Escape')
            self.page.mouse.up()
        drag(30)
        center=self.editor_js("LiteViewer.getBrushOptions().mirrorCenter")
        self.assertGreater(center,0.03)
        drag(20,cancel=True)
        self.assertAlmostEqual(self.editor_js("LiteViewer.getBrushOptions().mirrorCenter"),center)
        handle.focus();self.page.keyboard.press('ArrowRight')
        self.assertAlmostEqual(self.editor_js("LiteViewer.getBrushOptions().mirrorCenter"),center+0.01)
        self.page.keyboard.press('Escape')
        self.wait_editor("!LiteViewer.getMirrorAdjustState().adjusting")
        self.editor_js("() => { LiteViewer.setCameraView(18,35); LiteViewer.setMirrorAdjusting(true); }")
        self.wait_editor("LiteViewer.getMirrorAdjustState().draggable")
        before=self.editor_js("LiteViewer.getBrushOptions().mirrorCenter")
        drag(18,-3)
        self.assertNotAlmostEqual(self.editor_js("LiteViewer.getBrushOptions().mirrorCenter"),before)
        folder=Path(ARTIFACTS_DIR)/'mirror-center';folder.mkdir(parents=True,exist_ok=True)
        self.page.screenshot(path=str(folder/'angled-1366.png'))
        self.editor_js("() => LiteViewer.setCameraView(0,90)")
        self.wait_editor("!LiteViewer.getMirrorAdjustState().draggable && document.getElementById('mirror-center-menu').open")
        self.assertFalse(handle.is_visible())
        self.editor.locator('#mirror-center-position').fill('0.2')
        self.assertAlmostEqual(self.editor_js("LiteViewer.getBrushOptions().mirrorCenter"),0.2)
        self.editor.locator('#mirror-center-increase').click()
        self.assertAlmostEqual(self.editor_js("uiState.mirrorCenter"),0.21)
        self.page.screenshot(path=str(folder/'side-1366.png'))
        self.editor.locator('#mirror-center-adjust').click()
        self.assertFalse(self.editor_js("LiteViewer.getMirrorAdjustState().adjusting"))
        self.assertEqual(self.editor_js("LiteViewer.getUnsavedEditCount().count"),0)
        self.editor_js("async () => applySessionSnapshot(null, true)")
        self.assertAlmostEqual(self.editor_js("LiteViewer.getBrushOptions().mirrorCenter"),0.21)
        self.editor_js("async () => applySessionSnapshot(await ps.call('outfits.create',{name:'Other',outfit_prompt:'',outfit_negative:''}))")
        self.assertEqual(self.editor_js("LiteViewer.getBrushOptions().mirrorCenter"),0)
        self.assertFalse(self.editor_js("LiteViewer.getMirrorAdjustState().adjusting"))


    def test_adjustment_respects_dialog_escape_and_leaving_the_3d_screen(self):
        self.open_model()
        self.editor_js("() => { changeMirrorCenter(0.2); LiteViewer.setMirrorAdjusting(true); askChoice({title:'Mirror modal',choices:[CHOICE_CANCEL]}); }")
        self.wait_choice('Mirror modal')
        self.page.keyboard.press('Escape')
        self.wait_overlay('#choice-modal-overlay',False)
        self.assertTrue(self.editor_js("LiteViewer.getMirrorAdjustState().adjusting"),"modal handles its own Escape")
        self.js("() => setStudioMode('concept')")
        self.assertFalse(self.editor_js("LiteViewer.getMirrorAdjustState().adjusting"))
        self.assertAlmostEqual(self.editor_js("LiteViewer.getBrushOptions().mirrorCenter"),0.2)
        self.js("() => setStudioMode('3d')")
        self.assertFalse(self.editor_js("LiteViewer.getMirrorAdjustState().adjusting"))
        self.assertAlmostEqual(self.editor_js("LiteViewer.getBrushOptions().mirrorCenter"),0.2)


    def test_precision_row_fits_with_reserved_gutter_at_windows_scale_factors(self):
        from pathlib import Path
        from harness import ARTIFACTS_DIR, Suite
        for dpr in [1,1.25,1.5]:
            with Suite.browser().new_context(viewport=self.viewport,device_scale_factor=dpr) as context:
                context.add_init_script("try { localStorage.setItem('polysprite.guideSeen','1'); localStorage.setItem('polysprite.studioMode','3d'); } catch (e) {}")
                page=context.new_page()
                page.goto(Suite.base(),wait_until='domcontentloaded')
                page.wait_for_function("() => typeof uiState === 'object' && !document.body.classList.contains('session-loading') && !uiState.busy && uiState.setupStatus !== null && document.getElementById('startup-restore').hidden")
                if page.locator('#btn-close-models').is_visible():page.locator('#btn-close-models').click()
                page.wait_for_function("() => !!document.getElementById('mode-tab-3d')")
                page.locator('#mode-tab-3d').click()
                page.locator('#mode-tab-3d.active').wait_for(state='visible')
                frame=page.locator('iframe[data-page=editor3d]').element_handle().content_frame()
                frame.wait_for_function("() => typeof uiState !== 'undefined' && Boolean(uiState.loadedMeshUrl) && !uiState.busy")
                frame.locator('#btn-mirror-menu').wait_for(state='visible')
                # Chromium OOPIF mouse hit-testing scales off-by-DPR inside cross-origin frames; DOM click opens the <summary>.
                frame.locator('#btn-mirror-menu').evaluate('el => el.click()')
                pop=frame.locator('.mirror-center-pop')
                pop.wait_for(state='visible')
                for value in ['0','-0.2','0.25','123.45']:
                    frame.locator('#mirror-center-position').fill(value)
                    self.assertTrue(frame.locator('#mirror-center-position').evaluate('e => e.validity.valid'))
                    self.assertAlmostEqual(frame.evaluate('LiteViewer.getBrushOptions().mirrorCenter'),float(value))
                    sizes=pop.evaluate("""el => {
                      const p=el.getBoundingClientRect(),row=el.querySelector('.mirror-center-number');
                      return {scroll:el.scrollWidth,client:el.clientWidth,right:p.right,
                        columns:row.children.length,
                        fields:[...row.querySelectorAll('input,button')].map(x=>{const r=x.getBoundingClientRect();return [r.left,r.right];})};
                    }""")
                    self.assertLessEqual(sizes['scroll'],sizes['client'],(dpr,value,sizes))
                    self.assertEqual(sizes['columns'],3,"unitless row has minus, input and plus")
                    for left,right in sizes['fields']:
                        self.assertLess(left,right)
                        self.assertLessEqual(right,sizes['right']-8,(dpr,value,sizes))
                folder=Path(ARTIFACTS_DIR)/'mirror-center';folder.mkdir(parents=True,exist_ok=True)
                page.screenshot(path=str(folder/f'precision-dpr-{dpr}.png'))


    def test_explicit_unrigged_resize_scales_frozen_reference_and_plane(self):
        self.open_model()
        _resize_to_double_height(self, False)

    def test_off_center_real_fit_preserves_the_mirrored_feature_through_translation(self):
        from pathlib import Path
        from harness import Suite
        self.open_model()
        initial=self.editor_js("LiteViewer.getBrushOptions()")
        sandbox=Path(Suite.sandbox).resolve()
        data=(sandbox/'projects'/api('/state')['project']['path']).resolve()  # the open project's folder
        self.assertTrue(data.is_relative_to(sandbox))
        folder=data/'variants'/'default'/'lowpoly'
        loaded=self.editor_js("new URL(uiState.loadedMeshUrl, location.href).pathname.split('/').pop()")
        self.assertIn(loaded, ('uv_mesh.glb', 'base_mesh.glb'))
        self.assertTrue((folder/loaded).is_file(), "the visible LP is present in the open project")
        for path in (folder/'base_mesh.glb', folder/'uv_mesh.glb'):
            self.assertTrue(path.resolve().is_relative_to(data), "fixture writes must stay in the test sandbox")
            if path.is_file():
                path.write_bytes(_widen_glb(path.read_bytes(),1,translation_x=0.45))
        self.editor_js("async () => applySessionSnapshot(null,true)")
        reloaded=self.editor_js("LiteViewer.getBrushOptions()")
        self.assertAlmostEqual(reloaded['mirrorReferenceWidth'],initial['mirrorReferenceWidth'])
        self.assertAlmostEqual(reloaded['mirrorReferenceOriginX'],initial['mirrorReferenceOriginX'])
        old_bounds=self.editor_js("LiteViewer.getMirrorResizeBounds()")
        self.assertGreater(old_bounds['centerX'],0.4,"the actual backend mesh is now off center")
        feature=self.editor_js("Array.from(editModel.worldPositions.slice(0,3))")
        ratio=(feature[0]-reloaded['mirrorReferenceOriginX'])/reloaded['mirrorReferenceWidth']
        self.editor_js("ratio => changeMirrorCenter(ratio)",ratio)
        before=self.editor_js("LiteViewer.getBrushOptions()")
        self.assertAlmostEqual(before['mirrorPlaneX'],feature[0])
        self.assertEqual(self.editor_js("LiteViewer.getUnsavedEditCount().count"),0)
        self.editor_js("""height => {
            document.getElementById('mesh-height').value=String(height);
            window.__mirrorFitDone=false;
            alignActiveMesh().finally(()=>{window.__mirrorFitDone=true;});
        }""",old_bounds['height']*2)
        self.wait_editor("window.__mirrorFitDone",60,"off-center real Fit to Height")
        self.wait_mesh_loaded()
        new_bounds=self.editor_js("LiteViewer.getMirrorResizeBounds()")
        scale=new_bounds['height']/old_bounds['height']
        translation=new_bounds['centerX']-scale*old_bounds['centerX']
        after=self.editor_js("LiteViewer.getBrushOptions()")
        fitted_feature=self.editor_js("Array.from(editModel.worldPositions.slice(0,3))")
        self.assertAlmostEqual(scale,2,places=5)
        self.assertGreater(abs(translation),0.8,"Fit must actually recenter the shifted fixture")
        self.assertAlmostEqual(after['mirrorCenter'],ratio)
        self.assertAlmostEqual(after['mirrorReferenceWidth'],before['mirrorReferenceWidth']*scale,places=5)
        self.assertAlmostEqual(after['mirrorReferenceOriginX'],before['mirrorReferenceOriginX']*scale+translation,places=5)
        self.assertAlmostEqual(after['mirrorPlaneX'],feature[0]*scale+translation,places=5)
        self.assertAlmostEqual(after['mirrorPlaneX'],fitted_feature[0],places=5,
            msg="the mirror plane follows the same actual vertex after scale and recenter")
        self.assertEqual(self.editor_js("LiteViewer.getUnsavedEditCount().count"),0)

    def test_remesh_width_and_stage_changes_keep_the_frozen_reference(self):
        self.open_model()
        self.editor_js("() => changeMirrorCenter(0.2)")
        before=self.editor_js("LiteViewer.getBrushOptions()")
        width=self.editor_js("mirrorBindBounds().getSize(new THREE.Vector3()).x")
        original=http(Suite.base(), self.editor_js('uiState.loadedMeshUrl')).body
        widened=_widen_glb(original,2)
        self.page.route('**/api/plugins/lowpoly/asset/variant/*_mesh.glb?*',lambda route:route.fulfill(
            status=200,content_type='model/gltf-binary',body=widened))
        self.editor_js("async () => applySessionSnapshot(null,true)")
        self.assertAlmostEqual(self.editor_js("mirrorBindBounds().getSize(new THREE.Vector3()).x"),width*2,places=5)
        same_stage=self.editor_js("LiteViewer.getBrushOptions()")
        # Ordinary remeshing replaced geometry, not the explicit reference scale.
        for key in ('mirrorCenter','mirrorPlaneX','mirrorReferenceWidth','mirrorReferenceOriginX'):
            self.assertAlmostEqual(same_stage[key],before[key],msg=key)
        wider=_widen_glb(original,3)
        self.page.route('**/api/plugins/lowpoly/asset/variant/hp_mesh.glb?*',lambda route:route.fulfill(
            status=200,content_type='model/gltf-binary',body=wider))
        self.editor_js("""async () => {
            const state=await editorState();
            for(const outfit of state.variants) if(outfit.id===state.active_variant) {
                outfit.has_rigged_mesh=false;outfit.has_final_mesh=false;outfit.has_lp_mesh=false;
            }
            state.has_rigged_mesh=false;state.has_final_mesh=false;state.has_lp_mesh=false;
            await applySessionSnapshot(state,true);
        }""")
        self.assertIn('/hp_mesh.glb?',self.editor_js('uiState.loadedMeshUrl'))
        self.assertAlmostEqual(self.editor_js("mirrorBindBounds().getSize(new THREE.Vector3()).x"),width*3,places=5)
        changed_stage=self.editor_js("LiteViewer.getBrushOptions()")
        for key in ('mirrorCenter','mirrorPlaneX','mirrorReferenceWidth','mirrorReferenceOriginX'):
            self.assertAlmostEqual(changed_stage[key],before[key],msg=key)
        self.assertEqual(self.editor_js("LiteViewer.getUnsavedEditCount().count"),0)



class MirrorCenterProp(E2ETest):
    kind = "prop"
    viewport = {"width":1366,"height":768}

    def prepare(self):
        ws_import("prop.glb")
        ws_save("mirror_center_prop")

    def test_prop_front_size_scales_reference_without_changing_ratio(self):
        self.goto_3d()
        if self.editor.locator("#card-step-mesh").evaluate("el => el.classList.contains('is-collapsed')"):
            self.editor.click("#card-step-mesh > .stage-head")
        self.editor_js("() => changeMirrorCenter(0.2)")
        before=self.editor_js("LiteViewer.getBrushOptions()")
        height=self.editor_js("LiteViewer.getMirrorResizeBounds().height")
        self.editor.select_option('#prop-size-dim','height')
        self.editor.fill('#prop-size-m',str(height*2))
        self.editor.press('#prop-size-m','Enter')
        self.wait_until(lambda:abs(self.editor_js("LiteViewer.getMirrorResizeBounds().height")-height*2)<1e-5,30,"prop doubled in height")
        self.wait_editor("!uiState.busy", 60)
        self.wait_mesh_loaded()
        after=self.editor_js("LiteViewer.getBrushOptions()")
        self.assertAlmostEqual(after['mirrorCenter'],0.2)
        self.assertAlmostEqual(after['mirrorReferenceWidth'],before['mirrorReferenceWidth']*2,places=5)
        self.assertAlmostEqual(after['mirrorPlaneX'],before['mirrorPlaneX']*2,places=5)
        self.assertEqual(self.editor_js("LiteViewer.getUnsavedEditCount().count"),0)
        ws_save('mirror_center_prop')
        self.editor_js("() => changeMirrorCenter(0.25)")
        self.assertEqual(self.editor_js("LiteViewer.getUnsavedEditCount().count"),0)


class MirrorCenterRigged(E2ETest):
    cpu_rig = True
    viewport = {"width": 1366, "height": 768}

    def prepare(self):
        ws_import()
        ws_save("mirror_center")

    def open_model(self):
        self.goto_3d()

    def test_explicit_rigged_resize_keeps_ratio_across_stage_drop(self):
        self.open_model()
        _resize_to_double_height(self, True)


def _widen_glb(data, factor, translation_x=0):
    """Transform fixture vertex X coordinates for actual changed-width/off-center loader regressions."""
    json_size,json_kind=struct.unpack_from('<II',data,12)
    assert json_kind==0x4e4f534a
    doc=json.loads(data[20:20+json_size])
    binary_offset=20+json_size
    binary_size,binary_kind=struct.unpack_from('<II',data,binary_offset)
    assert binary_kind==0x004e4942
    binary=bytearray(data[binary_offset+8:binary_offset+8+binary_size])
    accessors={primitive['attributes']['POSITION'] for mesh in doc['meshes'] for primitive in mesh['primitives']}
    for index in accessors:
        accessor=doc['accessors'][index]
        assert accessor['componentType']==5126 and accessor['type']=='VEC3'
        view=doc['bufferViews'][accessor['bufferView']]
        offset=view.get('byteOffset',0)+accessor.get('byteOffset',0)
        stride=view.get('byteStride',12)
        for vertex in range(accessor['count']):
            at=offset+vertex*stride
            struct.pack_into('<f',binary,at,struct.unpack_from('<f',binary,at)[0]*factor+translation_x)
        for bound in ('min','max'):
            if bound in accessor:accessor[bound][0]=accessor[bound][0]*factor+translation_x
    encoded=json.dumps(doc,separators=(',',':')).encode()
    encoded+=b' '*((-len(encoded))%4)
    payload=struct.pack('<II',len(encoded),json_kind)+encoded+struct.pack('<II',len(binary),binary_kind)+binary
    return struct.pack('<III',0x46546c67,2,12+len(payload))+payload
