//! Plugin runtime (A4): reload staging and atomic swap, failure isolation, limits (heap, `long`
//! budget, wait limit), Stop, problems that fail a call but never turn a plugin off, error codes,
//! and blob handles across calls. Every test runs real QuickJS plugins through `PluginManager`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::{engine::general_purpose::STANDARD, Engine as _};
use polysprite_studio_kernel::blobs::{BlobHandle, BlobStore};
use polysprite_studio_kernel::errors::{ErrorCode, KernelError};
use polysprite_studio_kernel::plugins::loader::PluginLimits;
use polysprite_studio_kernel::plugins::host::CallEnv;
use polysprite_studio_kernel::plugins::CallScope;
use polysprite_studio_kernel::registry::Effect;
use polysprite_studio_kernel::project::{write_doc, ProjectDoc};
use polysprite_studio_kernel::{KernelRuntime, KernelRuntimeConfig};
use serde_json::{json, Value};

fn workspace(tag: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("ps_a4_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("plugins")).unwrap();
    fs::create_dir_all(dir.join("app/ui/js/frame")).unwrap();
    fs::create_dir_all(dir.join("app/ui/css")).unwrap();
    fs::create_dir_all(dir.join("data/models")).unwrap();
    dir
}

fn write_plugin(root: &Path, name: &str, extra_toml: &str, js: &str) {
    write_plugin_in(&root.join("plugins"), name, extra_toml, js);
}

fn write_plugin_in(folder: &Path, name: &str, extra_toml: &str, js: &str) {
    let dir = folder.join(name);
    fs::create_dir_all(dir.join("ui")).unwrap();
    fs::write(dir.join("ui/panel.js"), "// panel").unwrap();
    fs::write(
        dir.join("plugin.toml"),
        format!(
            "api = \"1\"\ndefault = \"on\"\nname = \"{name}\"\ntitle = \"{name} title\"\nversion = \"0.1.0\"\nmain = \"index.js\"\n{extra_toml}\n"
        ),
    )
    .unwrap();
    fs::write(dir.join("index.js"), js).unwrap();
}

fn runtime(root: &Path) -> Arc<KernelRuntime> {
    KernelRuntime::new(
        KernelRuntimeConfig::from_root(root.to_path_buf()),
        None,
        tokio::runtime::Handle::current(),
    )
}

fn handler(rt: &KernelRuntime, action: &str) -> (String, String) {
    let reg = rt.state.registry.read().unwrap();
    let a = reg.actions.get(action).unwrap_or_else(|| panic!("no action {action}"));
    (a.owner.clone(), a.handler_fn.clone().unwrap())
}

async fn call(rt: &KernelRuntime, action: &str, args: Value) -> Result<Value, KernelError> {
    call_with(rt, action, args, Arc::new(AtomicBool::new(false))).await
}

async fn call_with(
    rt: &KernelRuntime,
    action: &str,
    args: Value,
    cancel: Arc<AtomicBool>,
) -> Result<Value, KernelError> {
    let (owner, fn_ref) = handler(rt, action);
    rt.plugins
        .invoke_fn(&owner, &fn_ref, vec![args], Vec::new(), CallEnv::top(Effect::Global, None), 0, cancel, None)
        .await
        .map(|(v, _)| v)
}

fn info<'a>(list: &'a [polysprite_studio_kernel::plugins::PluginInfo], name: &str) -> &'a polysprite_studio_kernel::plugins::PluginInfo {
    list.iter().find(|p| p.name == name).unwrap()
}

const PAGE_TOML: &str = r#"
[[pages]]
id = "alpha.panel"
title = "Alpha Panel"
slot = "alpha.slot"
kit = "core"
scripts = ["panel.js"]
"#;

#[tokio::test]
async fn nd_handles_round_trip_through_kernels_images_and_blobs() {
    let root = workspace("nd_interop");
    write_plugin(&root, "arrays", "", r#"
      definePlugin({actions: {
        "arrays.roundtrip": {effect:"read", run(ctx) {
          const nd = ctx.nd, k = ctx.kernels;
          const pixels = nd.array([[[11,22,33,255],[44,55,66,255]],[[77,88,99,255],[1,2,3,255]]], "uint8");
          const raw = pixels.toBlob();
          pixels.set("0,0,0", 190);
          const restored = nd.fromBlob(raw, "uint8", [2,2,4]);
          const reversed = restored.get(":,::-1");
          const png = k.image_encode_rgba_nd({tensor:reversed}).blob;
          const packed = k.image_decode_rgba_nd({image:png}, {nd:true});
          const old = k.image_decode_rgba_nd({image:png});
          const oldInput = k.image_encode_rgba_nd({tensor:nd("uint8", old.$nd.shape, old.data)}).blob;
          const jpeg = nd.fromImage(restored.toImage({format:"jpeg",quality:95}));
          const archive = k.npz_write({arrays:{a:restored,b:restored}}).blob;
          const pngAgain = nd.fromImage(reversed.toImage());
          return {copy:restored.get("0,0,0").item(), mutated:pixels.get("0,0,0").item(),
                  native:packed.toList(), legacy:old.$nd, shape:jpeg.shape,
                  png:pngAgain.arrayEqual(packed) && nd.fromImage(oldInput).arrayEqual(packed), archive:ctx.blobs.size(archive)};
        }},
      }});
    "#);
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let result = call(&rt, "arrays.roundtrip", json!({})).await.unwrap();
    assert_eq!(result["copy"], 11);
    assert_eq!(result["mutated"], 190);
    assert_eq!(result["native"], json!([[[44,55,66,255],[11,22,33,255]],[[1,2,3,255],[77,88,99,255]]]));
    assert_eq!(result["legacy"], json!({"dtype":"uint8","shape":[2,2,4]}));
    assert_eq!(result["shape"], json!([2,2,4]));
    assert_eq!(result["png"], true);
    assert!(result["archive"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn nd_reads_every_npz_member_as_a_native_array() {
    let root = workspace("nd_npz");
    write_plugin(&root, "arrays", "", r#"
      definePlugin({actions: {
        "arrays.npz": {effect:"read", run(ctx, {fixture, unsupported}) {
          const nd = ctx.nd, k = ctx.kernels;
          const blob = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c => c.charCodeAt(0)));
          const input = blob(fixture);
          const native = k.npz_read({data:input}, {nd:true});
          const loaded = nd.load(input);
          const saved = nd.savez(loaded);
          const roundTrip = nd.load(saved);
          const contents = {};
          for (const [name, array] of Object.entries(native)) {
            if (!array.arrayEqual(loaded[name]) || !array.arrayEqual(roundTrip[name])) {
              throw new Error(`Array ${name} changed.`);
            }
            const member = archive => ctx.blobs.read(k.zip_read({data:archive, name:name + ".npy"}).blob);
            const original = new Uint8Array(member(input));
            const actual = new Uint8Array(member(saved));
            if (original.length !== actual.length || !original.every((v, i) => v === actual[i])) {
              throw new Error(`NPY member ${name} changed bytes.`);
            }
            contents[name] = [array.dtype, array.shape];
          }
          let error = null;
          try { nd.load(blob(unsupported)); } catch (e) { error = [e.name, e.message]; }
          return {contents, error};
        }},
      }});
    "#);
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let fixture = STANDARD.encode(include_bytes!(concat!("../../../../tests/nd/", "numpy_roundtrip.npz")));
    let unsupported = STANDARD.encode(include_bytes!(concat!("../../../../tests/nd/", "numpy_unsupported.npz")));
    let result = call(&rt, "arrays.npz", json!({ "fixture": fixture, "unsupported": unsupported })).await.unwrap();
    assert_eq!(result["contents"], json!({
        "bool":["bool",[2]], "uint8":["uint8",[2]], "int8":["int8",[2]], "uint16":["uint16",[2]],
        "int16":["int16",[2]], "uint32":["uint32",[2]], "int32":["int32",[2]], "int64":["int64",[2]],
        "float16":["float16",[2]], "float32":["float32",[2]], "float64":["float64",[2]],
        "scalar":["int32",[]], "empty":["float32",[2,0,3]]
    }));
    assert_eq!(result["error"], json!(["Error", "Cannot load NPZ array \"unknown\" with dtype <u8 into ctx.nd."]));
}

#[tokio::test]
async fn part_transform_keeps_the_saved_document_bytes() {
    let root = workspace("parts_transform");
    write_plugin(&root, "parts", "", r#"
      import { transformParts } from "./part_transform.js";
      definePlugin({actions: {
        "parts.transform": {effect:"read", run(ctx, {doc, matrix}) {
          const k = ctx.kernels;
          const normalized = k.geometry_component_document({doc}).doc;
          const once = transformParts(normalized, matrix);
          const twice = transformParts(once, matrix);
          const hash = doc => k.hash_sha256({data: k.geometry_component_document({doc, serialize:true}).blob}).sha256;
          return {once:hash(once),twice:hash(twice)};
        }},
      }});
    "#);
    fs::write(root.join("plugins/parts/part_transform.js"),
        include_str!("../../../../plugins/lowpoly/lib/part_transform.js")).unwrap();
    let doc = json!({
        "mesh_sig":{"verts":8,"faces":12,"components":2,"bbox":[[-2,-1,-3],[5,7,9]]},
        "root":"a","clips":["idle"],
        "parts":[
            {"id":"a","name":"Root","role":"body","parent":null,"pivot":[0.5,1.125,-0.000005],
             "axis":[0,0,0],"anchors":[[0.5,-1.25,3],[7,0,0]],
             "stats":{"bbox":[[-2,-1,-3],[5,7,9]],"center":[0.5,1.125,-0.4],"long_axis":[0,0,1],"thin_axis":[1,0,0]}},
            {"id":"b","name":"Arm","role":"hinge","parent":"a","pivot":[-4.5,7.25,1.125],
             "axis":[0.1,0.02,0],"auto":{"pivot":[1,2,3],"axis":[0,1,0]},
             "stats":{"bbox":[[-5,6,1],[-4,8,2]],"center":[-4.5,7,1.5],"long_axis":[0,1,0]}}
        ]
    });
    let matrix = [[0.0, -2.0, 0.0, 7.125], [1.5, 0.125, -0.25, -2.5],
                  [0.0, -0.5, 3.0, 1.484], [0.0, 0.0, 0.0, 1.0]];
    use polysprite_kernels::parts3d::{transform_doc, PartsDoc};
    use polysprite_kernels::rig_api::parts_save;
    use sha2::{Digest, Sha256};
    let original: PartsDoc = serde_json::from_value(doc.clone()).unwrap();
    let once = transform_doc(&original, &matrix);
    let twice = transform_doc(&once, &matrix);
    let hash = |doc| format!("{:x}", Sha256::digest(parts_save(json!(doc)).unwrap()));
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let actual = call(&rt, "parts.transform", json!({"doc":doc,"matrix":matrix})).await.unwrap();
    assert_eq!(actual["once"], hash(once));
    assert_eq!(actual["twice"], hash(twice));
}

#[tokio::test]
async fn mesh_position_copies_keep_texture_and_require_matching_geometry() {
    use polysprite_kernels::{glb_io, glb_patch};
    let root = workspace("mesh_position_copies");
    write_plugin(&root, "arrays", "", r#"
      import { meshPositionCopies } from "./mesh_positions.js";
      definePlugin({actions: {
        "arrays.copy": {effect:"read", run(ctx, {target, source, mismatch, smaller}) {
          const blob = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c => c.charCodeAt(0)));
          const hash = data => ctx.kernels.hash_sha256({data}).sha256;
          const mesh = blob(target), moved = blob(source), other = blob(mismatch);
          let missing = null;
          try { meshPositionCopies(ctx); } catch (error) { missing = error.message; }
          const changed = meshPositionCopies(ctx, moved)(mesh);
          const skipped = meshPositionCopies(ctx, other)(mesh);
          const wrongCount = meshPositionCopies(ctx, blob(smaller))(mesh);
          return {changed:hash(changed), kept:hash(skipped || mesh), rejected:skipped === null,
                  rejectedCount:wrongCount === null, missing};
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/mesh_positions.js"),
        include_str!("../../../../plugins/lowpoly/lib/mesh_positions.js")).unwrap();
    let texture = include_bytes!("../../../../tests/fixtures/kernels_texture/baked_raw.glb");
    let mesh = glb_io::read_glb_bytes(texture).unwrap();
    let target = glb_io::write_glb_bytes(&mesh).unwrap();
    let mut moved = mesh.clone();
    for point in &mut moved.positions { point[2] += 0.25; }
    let source = glb_io::write_glb_bytes(&moved).unwrap();
    let expected = glb_patch::apply_model_edits(&target, None, Some(&moved.positions), None).unwrap();
    assert!(glb_patch::read_base_texture_png(&expected).unwrap().is_some());
    let surface = glb_patch::read_surface(&expected).unwrap();
    assert_eq!(surface.positions, moved.positions);
    moved.indices.truncate(moved.indices.len() - 3);
    let mismatch = glb_io::write_glb_bytes(&moved).unwrap();
    let smaller = glb_io::write_glb_bytes(&glb_io::MeshData {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        indices: vec![0, 1, 2],
        ..Default::default()
    }).unwrap();
    use sha2::{Digest, Sha256};
    let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let result = call(&rt, "arrays.copy", json!({
        "target":STANDARD.encode(&target), "source":STANDARD.encode(source),
        "mismatch":STANDARD.encode(mismatch), "smaller":STANDARD.encode(smaller),
    })).await.unwrap();
    assert_eq!(result["changed"], sha(&expected));
    assert_eq!(result["kept"], sha(&target));
    assert_eq!(result["rejected"], true);
    assert_eq!(result["rejectedCount"], true);
    assert_eq!(result["missing"], "Missing required field 'from'.");
}

#[tokio::test]
async fn glue_removed_layer_keeps_archive_and_mesh_bytes() {
    use polysprite_kernels::{glb_io, glb_patch, outfit_ops, sculpt_layer};
    let mesh = glb_io::write_glb_bytes(&glb_io::MeshData {
        positions: vec![[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[4.,0.,0.],[5.,0.,0.],[4.,1.,0.]],
        indices: vec![0,1,2,3,4,5],
        ..Default::default()
    }).unwrap();
    let surface = glb_patch::read_surface(&mesh).unwrap();
    let keep = [false, false, false, true, true, true];
    let previous = sculpt_layer::encode_removed_layer(&[[10., 11., 12.]]).unwrap();
    let expected_carry = sculpt_layer::encode_removed_layer(&surface.positions[3..]).unwrap();
    let expected_saved = sculpt_layer::record_removed_layer_bytes(Some(&previous), &surface.positions[3..]).unwrap();
    let (trimmed, _) = glb_patch::remove_model_triangles(&mesh, Some(&keep), None, 1e-5).unwrap();
    let (expected_pruned, _) = outfit_ops::compact_glb_mesh(&trimmed).unwrap();
    let (expected_carried, dropped) = sculpt_layer::apply_removed_carry_bytes(&mesh, Some(&expected_carry)).unwrap();
    let root = workspace("removed_layer");
    write_plugin(&root, "arrays", "", r#"
      import { carryRemoved, pruneVertices } from "./removed_layer.js";
      definePlugin({actions: {
        "arrays.removed": {effect:"read", run(ctx, {source, old}) {
          const blob = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c => c.charCodeAt(0)));
          const mesh = blob(source), previous = blob(old);
          const mask = ctx.blobs.create(Uint8Array.of(0,0,0,255,255,255));
          const hash = data => ctx.kernels.hash_sha256({data}).sha256;
          const result = pruneVertices(ctx, mesh, mask, previous);
          const next = carryRemoved(ctx, mesh, result.carry);
          return { archive:hash(result.layer), carry:hash(result.carry), pruned:hash(result.blob),
                   carried:hash(next.blob), dropped:next.dropped };
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/removed_layer.js"),
        include_str!("../../../../plugins/lowpoly/lib/removed_layer.js")).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let result = call(&rt, "arrays.removed", json!({
        "source":STANDARD.encode(mesh), "old":STANDARD.encode(previous)
    })).await.unwrap();
    use sha2::{Digest, Sha256};
    let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    assert_eq!(result["archive"], sha(&expected_saved));
    assert_eq!(result["carry"], sha(&expected_carry));
    assert_eq!(result["pruned"], sha(&expected_pruned));
    assert_eq!(result["carried"], sha(&expected_carried));
    assert_eq!(result["dropped"], dropped);
}

#[tokio::test]
async fn glue_layer_transform_keeps_paint_and_sculpt_archive_bytes() {
    use polysprite_kernels::{paint_layer, sculpt_layer};
    let paint = include_bytes!("../../../../tests/fixtures/kernels_texture/paint_layer.npz");
    let sculpt = sculpt_layer::encode_sculpt(&sculpt_layer::SculptLayer {
        pos: vec![[0.5, -1.0, 2.33]], disp: vec![[0.2, 0.3, 0.4]], nrm: vec![[0.1, -0.2, 1.0]],
        cur_base: vec![[1.0, -2.0, 3.0], [0.5, 1.0, -7.0]],
        cur_disp: vec![[0.1, 0.0, -0.3], [0.0, 0.2, 0.0]],
    }).unwrap();
    let matrices = [
        [2.0, 0.0, 0.0, 0.5, 0.25, 0.0, 2.5, 2.0, 0.0, 3.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0, -0.5, 0.0, 0.0, 2.0, 2.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    ];
    let paint_layer = paint_layer::layer_from_npz_bytes(paint).unwrap();
    let root = workspace("layer_transform");
    write_plugin(&root, "arrays", "", r#"
      import { currentSculptBase, transformLayer } from "./layer_transform.js";
      definePlugin({actions: {
        "arrays.layer": {effect:"read", run(ctx, {paint, sculpt, matrices}) {
          const blob = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c => c.charCodeAt(0)));
          const layers = {paint:blob(paint),sculpt:blob(sculpt)};
          const hash = data => ctx.kernels.hash_sha256({data}).sha256;
          const output = matrices.flatMap(matrix => Object.entries(layers).map(([kind, layer]) =>
            hash(transformLayer(ctx, layer, matrix, kind))));
          return {output,base:hash(currentSculptBase(ctx,layers.sculpt)),missing:currentSculptBase(ctx,layers.paint)};
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/layer_transform.js"),
        include_str!("../../../../plugins/lowpoly/lib/layer_transform.js")).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let actual = call(&rt, "arrays.layer", json!({
        "paint":STANDARD.encode(paint), "sculpt":STANDARD.encode(&sculpt), "matrices":matrices,
    })).await.unwrap();
    use sha2::{Digest, Sha256};
    let sha = |bytes| format!("{:x}", Sha256::digest(bytes));
    let expected: Vec<_> = matrices.iter().flat_map(|m| [
        sha(paint_layer::layer_to_npz_bytes(&paint_layer::transform_layer(&paint_layer, m)).unwrap()),
        sha(sculpt_layer::transform_sculpt_bytes(&sculpt, m).unwrap()),
    ]).collect();
    assert_eq!(actual["output"], json!(expected));
    let base: Vec<u8> = [1.0f32,-2.0,3.0,0.5,1.0,-7.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(actual["base"], sha(base));
    assert!(actual["missing"].is_null());
}

#[tokio::test]
async fn image_preparation_keeps_png_bytes_and_size_guards() {
    use image::{DynamicImage, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
    use sha2::{Digest, Sha256};
    use std::io::Cursor;

    let png = |img: &DynamicImage| {
        let mut bytes = Cursor::new(Vec::new());
        img.write_to(&mut bytes, ImageFormat::Png).unwrap();
        bytes.into_inner()
    };
    let mut cutout = RgbaImage::from_pixel(17, 13, Rgba([0, 0, 0, 0]));
    for y in 1..8 {
        for x in 3..16 {
            cutout.put_pixel(x, y, Rgba([58, 31, 81, [24, 25, 249, 255][(x % 4) as usize]]));
        }
    }
    let mut strip = RgbaImage::from_pixel(8000, 1, Rgba([9, 9, 9, 255]));
    strip.put_pixel(0, 0, Rgba([0, 0, 0, 0]));
    let dot = DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 1, Rgb([9, 9, 9])));
    let root = workspace("image_prepare");
    write_plugin(&root, "arrays", "", r#"
      import { prepareFor3d } from "./image_prepare.js";
      definePlugin({actions: {
        "arrays.prepare": {effect:"read", run(ctx, {items}) {
          return items.map(({image, ...args}) => {
            const blob = ctx.blobs.create(Uint8Array.from(atob(image), c => c.charCodeAt(0)));
            try {
              const {width, height, blob: output} = prepareFor3d(ctx, blob, args);
              return {width, height, hash: ctx.kernels.hash_sha256({data: output}).sha256};
            } catch (e) {
              return {error: e.message};
            }
          });
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/image_prepare.js"),
        include_str!("../../../../plugins/lowpoly/lib/image_prepare.js")).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let cases: [(DynamicImage, u32, f64); 4] = [
        (dot.clone(), 64, 0.1),
        (DynamicImage::ImageRgba8(cutout.clone()), 0, 0.0),
        (DynamicImage::ImageRgba8(cutout), 64, 0.15),
        (DynamicImage::ImageRgba8(RgbaImage::from_pixel(10, 8, Rgba([1, 2, 3, 24]))), 12, 0.4),
    ];
    let mut items = cases.iter().map(|(img, min, border)| json!({
        "image": STANDARD.encode(png(img)), "min_side": min, "border_ratio": border,
    })).collect::<Vec<_>>();
    let dot = STANDARD.encode(png(&dot));
    let strip = STANDARD.encode(png(&DynamicImage::ImageRgba8(strip)));
    items.extend([
        json!({"image": dot, "min_side": 16385, "border_ratio": 0.1}),
        json!({"image": dot, "min_side": u32::MAX as u64 + 64, "border_ratio": 0.1}),
        json!({"image": dot, "min_side": 64, "border_ratio": 0.41}),
        json!({"image": dot, "min_side": 64, "border_ratio": -0.01}),
        json!({"image": dot, "border_ratio": 0.1}),
        json!({"image": dot, "min_side": 64}),
        json!({"image": dot, "min_side": 16384, "border_ratio": 0.1}),
        json!({"image": strip, "min_side": 0, "border_ratio": 0.4}),
    ]);
    let result = call(&rt, "arrays.prepare", json!({"items":items})).await.unwrap();
    for (i, (img, min, border)) in cases.iter().enumerate() {
        let old = polysprite_kernels::pixel_post::prepare_for_3d(img, *min, *border as f32, |_, _| Ok(())).unwrap();
        let hash = format!("{:x}", Sha256::digest(png(&DynamicImage::ImageRgb8(old.clone()))));
        assert_eq!(result[i], json!({"width":old.width(), "height":old.height(), "hash":hash}));
    }
    for (i, expected) in [
        "min_side must be at most", "min_side must be at most",
        "border_ratio must be 0 to 0.4", "border_ratio must be 0 to 0.4",
        "Missing required field 'min_side'", "Missing required field 'border_ratio'",
        "pixels a side", "The prepared picture",
    ].iter().enumerate() {
        let error = &result[cases.len() + i]["error"];
        assert!(error.as_str().is_some_and(|error| error.contains(expected)), "{error}");
    }
}

#[tokio::test]
async fn rig_geometry_keeps_ordered_digests_and_tolerance() {
    use polysprite_kernels::{glb_io, rig_api};
    let make = |shift: f32, count: u32| {
        glb_io::write_glb_bytes(&glb_io::MeshData {
            positions: (0..count).flat_map(|i| {
                let x = (i % 32) as f32;
                let y = (i / 32) as f32;
                [[x, y, shift], [x + 0.25, y, 1.0], [x, y + 0.25, 1.0]]
            }).collect(),
            indices: (0..count * 3).collect(),
            ..Default::default()
        }).unwrap()
    };
    let mesh = make(0.0, 4096);
    let shifted = make(0.0000005, 4096);
    let shorter = make(0.0, 1);
    let root = workspace("rig_geometry");
    write_plugin(&root, "arrays", "", r#"
      import { fingerprint, samePositions } from "./rig_geometry.js";
      definePlugin({actions: {
        "arrays.geometry": {effect:"read", run(ctx, {model, term, shorter}) {
          const blob = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c => c.charCodeAt(0)));
          const mesh = blob(model), other = blob(term), small = blob(shorter);
          let missing;
          try { samePositions(ctx, mesh, other); } catch (err) { missing = err.message; }
          return {
            fingerprint: fingerprint(ctx, mesh),
            near: samePositions(ctx, mesh, other, 1e-6),
            exact: samePositions(ctx, mesh, other, 0),
            differentLength: samePositions(ctx, mesh, small, 1),
            missing,
          };
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/rig_geometry.js"),
        include_str!("../../../../plugins/lowpoly/lib/rig_geometry.js")).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let result = call(&rt, "arrays.geometry", json!({
        "model": STANDARD.encode(&mesh), "term": STANDARD.encode(&shifted), "shorter": STANDARD.encode(&shorter),
    })).await.unwrap();
    let (fingerprint, positions) = rig_api::geometry_fingerprint(&mesh).unwrap();
    assert_eq!(result["fingerprint"], json!({
        "fingerprint": fingerprint, "positions": positions, "vertex_count": 12288
    }));
    assert_eq!(result["near"], rig_api::same_positions(&mesh, &shifted, 1e-6).unwrap());
    assert_eq!(result["exact"], rig_api::same_positions(&mesh, &shifted, 0.0).unwrap());
    assert_eq!(result["differentLength"], false);
    assert!(result["missing"].as_str().is_some_and(|s| s.contains("tolerance")));
}

#[tokio::test]
async fn wiggle_transfer_keeps_glb_bytes_and_source_priority() {
    use polysprite_kernels::{glb_io, glb_patch, paint_layer};
    use sha2::{Digest, Sha256};
    let make = |x: f32| {
        glb_io::write_glb_bytes(&glb_io::MeshData {
            positions: vec![[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]],
            indices: vec![0, 1, 2],
            ..Default::default()
        }).unwrap()
    };
    let mesh = make(0.125);
    let zero = glb_patch::apply_model_edits(&mesh, None, None, Some(&[[0.0; 3]; 3])).unwrap();
    let src = glb_patch::apply_model_edits(&make(0.0), None, None, Some(&[
        [0.1, 0.2, 0.3], [0.0, 0.0, 0.0], [0.5, 0.6, 0.7],
    ])).unwrap();
    let other = glb_patch::apply_model_edits(&mesh, None, None, Some(&[[0.95; 3]; 3])).unwrap();
    let src_surface = glb_patch::read_surface(&src).unwrap();
    let dst = glb_patch::read_surface(&mesh).unwrap();
    let values = paint_layer::transfer_wiggle(&src_surface.positions, &src_surface.wiggle.unwrap(), &dst.positions);
    let expected = glb_patch::apply_model_edits(&mesh, None, None, Some(&values)).unwrap();
    let root = workspace("wiggle");
    write_plugin(&root, "arrays", "", r#"
      import { carryWiggleFrom } from "./wiggle.js";
      definePlugin({actions: {
        "arrays.wiggle": {effect:"read", run(ctx, {inputs}) {
          const blobs = inputs.map(bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c => c.charCodeAt(0))));
          const [mesh, zero, source, later, invalid] = blobs;
          const hash = data => ctx.kernels.hash_sha256({data}).sha256;
          return [
            hash(carryWiggleFrom(ctx, mesh, [invalid, source, later])),
            hash(carryWiggleFrom(ctx, zero, [source])),
            hash(carryWiggleFrom(ctx, mesh, [invalid, zero, source])),
            hash(carryWiggleFrom(ctx, mesh, [invalid])),
          ];
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/wiggle.js"),
        include_str!("../../../../plugins/lowpoly/lib/wiggle.js")).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let inputs: Vec<_> = [&mesh[..], &zero, &src, &other, b"invalid"].iter().map(|bytes| STANDARD.encode(bytes)).collect();
    let result = call(&rt, "arrays.wiggle", json!({"inputs":inputs})).await.unwrap();
    let hashes: Vec<_> = [&expected, &zero, &zero, &mesh].iter().map(|bytes| format!("{:x}", Sha256::digest(bytes))).collect();
    assert_eq!(result, json!(hashes));
}

#[tokio::test]
async fn rig_fixes_keeps_reports_and_model_bytes() {
    use polysprite_kernels::{glb_io, rig3d, rig_api, weight_paint};
    use sha2::{Digest, Sha256};
    let positions = vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let source = glb_io::write_glb_bytes(&glb_io::MeshData {
        positions: positions.clone(), indices: vec![0, 1, 2], ..Default::default()
    }).unwrap();
    let binding = rig3d::RigBinding {
        bones: vec!["base".into(), "tip".into()], parents: vec![-1, 0],
        joint_positions: vec![[0.125, 0.25, 0.125], [0.125, 1.25, 0.125]],
        joints: vec![[0, 1, 0, 0]; 3], weights: vec![[1., 0., 0., 0.]; 3],
    };
    let (model, info) = rig3d::assemble_rig_glb(
        &source, &binding, "free", false, None, None, &[], false,
    ).unwrap();
    let info = json!(info);
    let edits = weight_paint::encode_fixes(&weight_paint::WeightFixes {
        vidx: vec![0], pos: vec![positions[0]], bones: binding.bones,
        j: vec![[0, 1, 0, 0]], w: vec![[0.5, 0.5, 0., 0.]], vcount: 3,
        ..Default::default()
    }).unwrap();
    let empty = weight_paint::encode_fixes(&Default::default()).unwrap();
    let entries = [None, Some(b"invalid".as_slice()), Some(empty.as_slice()), Some(edits.as_slice())];
    let root = workspace("rig_fixes");
    write_plugin(&root, "arrays", "", r#"
      import { withWeightFixes } from "./rig_fixes.js";
      definePlugin({actions: {
        "arrays.fixes": {effect:"read", run(ctx, {model, unskinned, info, inputs}) {
          const blob = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c => c.charCodeAt(0)));
          const meshes = [blob(model), blob(unskinned)];
          return meshes.flatMap(mesh => inputs.map(bytes => {
            const fixes = bytes === null ? null : blob(bytes);
            const result = withWeightFixes(ctx, {blob: mesh, info}, fixes);
            return {info:result.info, hash:ctx.kernels.hash_sha256({data: result.blob}).sha256};
          }));
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/rig_fixes.js"),
        include_str!("../../../../plugins/lowpoly/lib/rig_fixes.js")).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let result = call(&rt, "arrays.fixes", json!({
        "model": STANDARD.encode(&model), "unskinned": STANDARD.encode(&source), "info": info,
        "inputs":entries.map(|bytes| bytes.map(|b| STANDARD.encode(b))),
    })).await.unwrap();
    let expected: Vec<_> = [model, source].iter().flat_map(|mesh| entries.map(|bytes| {
        let (out, info) = rig_api::fixes_after_rig(mesh.clone(), info.clone(), bytes).unwrap();
        json!({ "info": info, "hash": format!("{:x}", Sha256::digest(out)) })
    })).collect();
    assert_eq!(result, json!(expected));
}

/// A clip's motion. How it plays is kept with the project's clip settings, not in the clip.
fn clip_motion(clip: Value) -> Value {
    let mut clip = json!(serde_json::from_value::<polysprite_kernels::anim3d::UnifiedClip>(clip).unwrap());
    for setting in ["stepped_fps", "play", "loop", "in_place"] {
        clip.as_object_mut().unwrap().remove(setting);
    }
    clip
}

#[tokio::test]
async fn clip_archive_keeps_the_motion_and_reads_imported_tracks() {
    use polysprite_kernels::{anim3d, rig_api};
    let clip = json!({
        "id": "step", "name": "Step", "fps": 29.97,
        "root": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.25, 0.125, 0.0]],
        "joints": {
            "Spine": {"r":[[0.1, 0.2, 0.3, 1.0]], "s":[[1.2, 1.0, 0.8]]},
            "Hips": {"t":[[0.1, 0.2, 0.3], [0.0, -0.2, 0.0]]}
        },
        "meta": { "editor": { "take": 3, "speed": 0.875 } }
    });
    let unified = rig_api::clip_encode(clip.clone()).unwrap();
    let imported = anim3d::encode_custom_clip_npz(&anim3d::AnimClip {
        id: "imported".into(), name: "Walk é".into(), times: vec![0.0, 0.5, 1.0],
        frames: 3, duration: 1.0, rotations: [(0, vec![[0.1, 0.2, 0.3, 1.0]; 3])].into_iter().collect(),
        hips_offset: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
    }).unwrap();
    let root = workspace("clip_archive");
    write_plugin(&root, "arrays", "", r#"
      import { decodeClip, encodeClip } from "./clip_archive.js";
      definePlugin({actions: {
        "arrays.clip": {effect:"read", run(ctx, {clip, prior, imported}) {
          const fromBase64 = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c => c.charCodeAt(0)));
          return {saved: decodeClip(ctx, "step", encodeClip(ctx, clip)),
                  prior: decodeClip(ctx, "step", fromBase64(prior)),
                  imported: decodeClip(ctx, "imported", fromBase64(imported))};
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/clip_archive.js"),
        include_str!("../../../../plugins/lowpoly/lib/clip_archive.js")).unwrap();
    fs::write(root.join("plugins/arrays/common.js"), "export function glbParts() {}").unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let actual = call(&rt, "arrays.clip", json!({
        "clip": clip, "prior": STANDARD.encode(&unified), "imported": STANDARD.encode(&imported),
    })).await.unwrap();
    let native = clip_motion(rig_api::clip_decode(&unified, "step").unwrap());
    assert_eq!(clip_motion(actual["saved"].clone()), native);
    assert_eq!(clip_motion(actual["prior"].clone()), native);
    assert_eq!(clip_motion(actual["imported"].clone()), clip_motion(rig_api::clip_decode(&imported, "imported").unwrap()));
}

#[tokio::test]
async fn knife_archive_keeps_half_precision_and_cut_metadata_bytes() {
    use polysprite_kernels::knife3d::{self, KnifeSource};
    use sha2::{Digest, Sha256};
    let matrix = [1.,0.,0.,0., 0.,1.,0.,0., 0.,0.,1.,0., 0.,0.,0.,1.];
    let moved = [2.,0.,0.,0.125, 0.,2.,0.,0., 0.,0.,2.,0., 0.,0.,0.,1.];
    let cuts = json!([{"kind":"box", "center":[0.0,0.0,0.0], "half":[0.5,0.75,0.25], "mirror_x":true},
        {"eye":[0.0,0.0,1.0], "r0":[-1.0,0.0,0.0], "r1":[1.0,0.0,0.0], "dmin":0.0, "dmax":1.0, "gap":0.012, "enabled":false}]);
    let values: Vec<f32> = (0..128).map(|i| i as f32 / 7.0).collect();
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let initial = knife3d::encode_source(&KnifeSource {
        latents: values, latent_shape: vec![1,2,64], octree:64,
        to_aligned:matrix, cuts:vec![], shape_model:"hy3d".into(),
    }).unwrap();
    let mut expected = knife3d::decode_source(&initial).unwrap();
    expected.cuts = serde_json::from_value(cuts.clone()).unwrap();
    let planned = knife3d::encode_source(&expected).unwrap();
    let transformed = knife3d::compose_transform_bytes(&planned, &moved).unwrap();
    let root = workspace("knife_archive");
    write_plugin(&root, "arrays", "", r#"
      import { createLatentSource, knifeArchiveState, moveKnifeArchive, planKnifeCut } from "./knife_archive.js";
      definePlugin({actions: {
        "arrays.knife": {effect:"read", run(ctx, {raw, matrix, moved, cuts}) {
          const latents = ctx.blobs.create(Uint8Array.from(atob(raw), c => c.charCodeAt(0)));
          const hash = data => ctx.kernels.hash_sha256({data}).sha256;
          const archive = createLatentSource(ctx, latents, matrix, 64, "hy3d");
          const plan = planKnifeCut(ctx, archive, cuts);
          const transformed = moveKnifeArchive(ctx, plan.source, moved);
          return {initial:hash(archive), planned:hash(plan.source), moved:hash(transformed),
                  state:knifeArchiveState(ctx,transformed), cuts:plan.cuts_raw.length, samples:ctx.blobs.size(plan.latents)};
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/knife_archive.js"),
        include_str!("../../../../plugins/lowpoly/lib/knife_archive.js")).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let actual = call(&rt, "arrays.knife", json!({
        "raw": STANDARD.encode(raw), "matrix": matrix, "moved": moved, "cuts": cuts,
    })).await.unwrap();
    let digest = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    assert_eq!(actual["initial"], digest(&initial));
    assert_eq!(actual["planned"], digest(&planned));
    assert_eq!(actual["moved"], digest(&transformed));
    assert_eq!(actual["state"]["knife_applied"], 2);
    let active: Vec<_> = expected.cuts.into_iter().filter(|region| region.enabled()).collect();
    assert_eq!(actual["cuts"], knife3d::cuts_to_raw(&active, &matrix).unwrap().len());
    assert_eq!(actual["samples"], 512);
}

#[tokio::test]
async fn component_document_and_export_match_native_parts_workflow() {
    use polysprite_kernels::{glb_io, parts3d, rig_api};
    use sha2::{Digest, Sha256};

    let mesh = glb_io::write_glb_bytes(&glb_io::MeshData {
        positions: vec![[0.0,0.0,0.0], [1.0,0.0,0.0], [0.0,1.0,0.0],
            [2.0,0.0,0.5], [3.0,0.0,0.0], [2.0,1.0,0.0]],
        indices: vec![0,1,2,3,4,5],
        ..Default::default()
    }).unwrap();
    let context = parts3d::MeshContext::from_glb_bytes(&mesh, 0.02, 0.04).unwrap();
    let original = parts3d::detect_parts(&context, "Chest", None, Some(true));
    assert!(original.parts.len() >= 2);
    let next = original.parts.iter().find(|p| p.id != original.root).unwrap().id.clone();
    let updates = json!([{"id": original.root, "role":"lid", "axis":[0.1,0.2,0.7], "pivot":[0.0625,0.125,-0.125],
        "name":"12 edited + hinge", "limits":{"min":80,"max":-100,"rpm":0.000000125},"chain":9}]);
    let mut old = original.clone();
    parts3d::set_root(&mut old, &next).unwrap();
    let touched = parts3d::apply_updates(&mut old, &serde_json::from_value::<Vec<_>>(updates.clone()).unwrap()).unwrap();
    let archive = rig_api::parts_save(json!(old)).unwrap();
    let fixture_info = json!({"animations":["Open","Close"],"notes":["Keep this note."]});
    let expected = parts3d::parts_txt(&old, &context, "nodes", Some(&fixture_info), "Chest é");
    let root = workspace("component_document");
    write_plugin(&root, "arrays", "", r#"
      import { choices, encodePartsDocument, partsPayload, setPartsRoot, updatePartsDocument } from "./parts_metadata.js";
      import { propPresetClip, decodeClip, encodeClip } from "./clip_archive.js";
      import { suggestPartNames } from "./part_names.js";
      import { renderPartsText } from "./parts_text.js";
      definePlugin({actions: {
        "arrays.prop_preset": {effect:"read", run(ctx, {mesh,doc}) {
          const source = ctx.blobs.create(Uint8Array.from(atob(mesh), c=>c.charCodeAt(0)));
          const params = {mesh:source,band_frac:0.02,tiny_frac:0.04};
          const clip = propPresetClip(ctx, params, doc, "idle");
          return {clip, saved: decodeClip(ctx, "idle", encodeClip(ctx, clip))};
        }},
        "arrays.names": {effect:"read", run(ctx, {mesh,doc}) {
          const source = ctx.blobs.create(Uint8Array.from(atob(mesh), c=>c.charCodeAt(0)));
          const params = {mesh:source,band_frac:0.02,tiny_frac:0.04};
          return suggestPartNames(ctx, params, doc);
        }},
        "arrays.parts": {effect:"read", run(ctx, {mesh, doc, next, updates, info, objectName}) {
          const source = ctx.blobs.create(Uint8Array.from(atob(mesh), c=>c.charCodeAt(0)));
          const params = {mesh:source,band_frac:0.02,tiny_frac:0.04};
          setPartsRoot(doc,next);
          const { touched } = updatePartsDocument(doc,updates);
          const layout = ctx.kernels.geometry_component_layout({...params,doc,ungrouped:true});
          const archive = encodePartsDocument(ctx,doc);
          return {touched, text:renderPartsText(doc,layout,"nodes",info,objectName), choices,
                  payload:partsPayload(doc,layout), archive:ctx.kernels.hash_sha256({data:archive}).sha256};
        }},
      }});
    "#);
    for (name, source) in [
        ("parts_metadata.js", include_str!("../../../../plugins/lowpoly/lib/parts_metadata.js")),
        ("clip_archive.js", include_str!("../../../../plugins/lowpoly/lib/clip_archive.js")),
        ("common.js", "export function glbParts() {}"),
        ("part_names.js", include_str!("../../../../plugins/lowpoly/lib/part_names.js")),
        ("parts_text.js", include_str!("../../../../plugins/lowpoly/lib/parts_text.js")),
    ] {
        fs::write(root.join("plugins/arrays").join(name), source).unwrap();
    }
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let result = call(&rt, "arrays.parts", json!({
        "mesh": STANDARD.encode(&mesh), "doc": original, "next": next, "updates": updates,
        "info": fixture_info, "objectName": "Chest é"
    })).await.unwrap();
    let names = call(&rt, "arrays.names", json!({"mesh": STANDARD.encode(&mesh), "doc": old})).await.unwrap();
    assert_eq!(names, json!(parts3d::suggest_part_names(&old, &context).unwrap()));
    let preset = call(&rt, "arrays.prop_preset", json!({
        "mesh": STANDARD.encode(&mesh), "doc": old,
    })).await.unwrap();
    let native_clip = parts3d::build_prop_preset_unified_clip(&old, &context, "idle").unwrap();
    let native_clip = clip_motion(json!(native_clip));
    assert_eq!(clip_motion(preset["clip"].clone()), native_clip);
    assert_eq!(clip_motion(preset["saved"].clone()), native_clip);
    assert_eq!(result["touched"], json!(touched));
    assert_eq!(result["archive"], format!("{:x}", Sha256::digest(archive)));
    assert_eq!(result["text"], expected);
    fn normalize(v: &Value) -> Value {
        match v {
            Value::Number(n) => json!(n.as_f64()),
            Value::Array(a) => json!(a.iter().map(normalize).collect::<Vec<_>>()),
            Value::Object(o) => Value::Object(o.iter().map(|(k,v)| (k.clone(), normalize(v))).collect()),
            v => v.clone(),
        }
    }
    assert_eq!(normalize(&result["choices"]), normalize(&json!(parts3d::parts_choices())));
    assert_eq!(normalize(&result["payload"]), normalize(&json!(parts3d::parts_doc_payload(&old, &context))));
}

#[tokio::test]
async fn weight_archive_workflow_matches_saved_rows_and_model_bytes() {
    use polysprite_kernels::{glb_io, rig3d, rig_api, weight_paint};
    use sha2::{Digest, Sha256};
    let source = glb_io::write_glb_bytes(&glb_io::MeshData {
        positions: vec![[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]], indices: vec![0,1,2],
        ..Default::default()
    }).unwrap();
    let binding = rig3d::RigBinding {
        bones: vec!["Base".into(), "LeftArm".into()], parents: vec![-1, 0],
        joint_positions: vec![[0.125,0.25,0.125], [0.125,1.25,0.125]],
        joints: vec![[0,1,0,0]; 3], weights: vec![[1.,0.,0.,0.]; 3],
    };
    let (mesh, _) = rig3d::assemble_rig_glb(&source, &binding, "free", false, None, None, &[], false).unwrap();
    let names = weight_paint::read_skin(&mesh).unwrap().bones;
    let joints = [0u16,1,0,0];
    let weights = [0.125f32,0.875,0.,0.];
    let (written, _) = rig_api::skin_commit(&mesh, None, 3, &names, &[1], &[joints], &[weights]).unwrap();
    let matrix = [[0.0,-1.0,0.0,0.125], [1.0,0.0,0.0,0.5], [0.0,0.0,2.0,0.75], [0.0,0.0,0.0,1.0]];
    let moved = rig_api::fixes_transform(&written.fixes, &matrix).unwrap().unwrap();
    let root = workspace("weight_archive");
    write_plugin(&root, "arrays", "", r#"
      import { applyWeightArchive, readWeights, transformWeightArchive } from "./weight_archive.js";
      definePlugin({actions: {
        "arrays.weights": {effect:"read", run(ctx, {model, names, matrix}) {
          const mesh = ctx.blobs.create(Uint8Array.from(atob(model), c=>c.charCodeAt(0)));
          const args = {mesh,fixes:null,vertex_count:3,bones:names,
            vidx:new Uint8Array(Int32Array.of(1).buffer),
            joints:new Uint8Array(Uint16Array.of(0,1,0,0).buffer),
            weights:new Uint8Array(Float32Array.of(0.125,0.875,0,0).buffer)};
          const plan = ctx.kernels.geometry_prepare_weight_rows(args);
          const result = applyWeightArchive(ctx,mesh,plan);
          const moved = transformWeightArchive(ctx,result.fixes,matrix);
          const hash = data => ctx.kernels.hash_sha256({data}).sha256;
          return {mesh:hash(result.blob),fixes:hash(result.fixes),moved:hash(moved),
                  report:result.report,status:readWeights(ctx,result.blob,result.fixes)};
        }},
      }});
    "#);
    for (name, body) in [
        ("weight_archive.js", include_str!("../../../../plugins/lowpoly/lib/weight_archive.js")),
        ("layer_transform.js", include_str!("../../../../plugins/lowpoly/lib/layer_transform.js")),
    ] {
        fs::write(root.join("plugins/arrays").join(name), body).unwrap();
    }
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let actual = call(&rt, "arrays.weights", json!({
        "model": STANDARD.encode(&mesh), "names":names, "matrix":matrix,
    })).await.unwrap();
    let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    assert_eq!(actual["mesh"], sha(&written.mesh));
    assert_eq!(actual["fixes"], sha(&written.fixes));
    assert_eq!(actual["moved"], sha(&moved));
    assert_eq!(actual["report"], json!(written.report));
    assert_eq!(actual["status"], rig_api::skin_info(&written.mesh, Some(&written.fixes)).unwrap());
}

#[tokio::test]
async fn scaffold_and_binding_produce_the_same_models() {
    use polysprite_kernels::{glb_io, rig3d, rig_api};
    use sha2::{Digest, Sha256};
    let mesh = glb_io::write_glb_bytes(&glb_io::MeshData {
        positions: vec![[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]], indices: vec![0,1,2], ..Default::default()
    }).unwrap();
    let binding = rig3d::RigBinding {
        bones: vec!["base".into(), "tip".into()], parents: vec![-1, 0],
        joint_positions: vec![[0.125,0.25,0.125], [0.125,1.25,0.125]],
        joints: vec![[0,1,0,0]; 3], weights: vec![[0.75,0.25,0.,0.]; 3],
    };
    let skin = rig3d::assemble_rig_glb(&mesh, &binding, "free", false, None, None, &[], false).unwrap().0;
    let overrides = json!({"tip":[0.25,1.125,0.125]});
    let mut names = binding.bones.clone();
    names[1] = "renamed".into();
    let (scaffold, _, moved) = rig_api::scaffold(&mesh, &skin, Some(&overrides), "free", false).unwrap();
    let (assembled, _) = rig_api::assemble(&mesh, &skin, Some(&names), "free", false, None, Some(&[]), &[], false).unwrap();
    let root = workspace("binding");
    write_plugin(&root, "arrays", "", r#"
      import { makeRigScaffold, assembleRigBinding } from "./rig_binding.js";
      definePlugin({actions: {
        "arrays.binding": {effect:"read", run(ctx, {mesh, skin, overrides, names}) {
          const blob = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c=>c.charCodeAt(0)));
          const source = blob(mesh), existing = blob(skin);
          const scaffold = makeRigScaffold(ctx,source,existing,"free",overrides,false);
          const result = assembleRigBinding(ctx,source,existing,"free",{
            includeAnims:false, clips:[], imported:[], bones:names, joints:null, wiggle:false,
          });
          const hash = data => ctx.kernels.hash_sha256({data}).sha256;
          return {scaffold:hash(scaffold.blob), assembled:hash(result.blob), moved:scaffold.changed};
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/rig_binding.js"),
        include_str!("../../../../plugins/lowpoly/lib/rig_binding.js")).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let actual = call(&rt, "arrays.binding", json!({
        "mesh": STANDARD.encode(mesh), "skin":STANDARD.encode(skin), "overrides":overrides, "names":names,
    })).await.unwrap();
    let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    assert_eq!(actual, json!({"scaffold":sha(&scaffold),"assembled":sha(&assembled),"moved":moved}));
}

#[tokio::test]
async fn expression_crop_and_sparse_offsets_keep_native_image_bytes() {
    use image::{DynamicImage, ImageFormat};
    use polysprite_kernels::{expressions, glb_io};
    use sha2::{Digest, Sha256};
    use std::io::Cursor;
    let mesh = include_bytes!("../../../../tests/fixtures/kernels_texture/lp.glb");
    let view = include_bytes!("../../../../tests/fixtures/kernels_texture/painted_0.png");
    let raster = image::load_from_memory(view).unwrap().to_rgb8();
    let res = raster.width() as usize;
    assert_eq!(res, raster.height() as usize);
    let model = glb_io::read_glb_bytes(mesh).unwrap();
    let front = expressions::expression_front(&model, expressions::expression_frame(&model.positions, None), res).unwrap();
    let prep = expressions::expression_prepare(&front, &raster, &[1.0; 64], 8, 8).unwrap();
    let mut values = vec![0.0; res * res * 3];
    let mut region = vec![false; res * res];
    for p in [0, res + 1, res * res - 1] {
        region[p] = true;
        values[p*3..p*3+3].copy_from_slice(&[8.0,-9.0,23.0]);
    }
    let delta = expressions::delta_npz_bytes(res, &values, &region).unwrap().0;
    let altered = expressions::apply_delta(&raster, &expressions::parse_delta_npz(delta.clone()).unwrap()).unwrap();
    let patch = expressions::build_patch(&raster, &altered, &image::RgbImage::new(res as u32,res as u32),
        "box", None, "none", 0.0, None);
    let root = workspace("expression_pixels");
    write_plugin(&root, "arrays", "", r#"
      definePlugin({actions: {
        "arrays.expression": {effect:"read", run(ctx, {mesh, view, delta, size, box, output_side}) {
          const blob = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c=>c.charCodeAt(0)));
          const source=blob(mesh), rendered=blob(view), edits=blob(delta);
          const mask=ctx.nd.ones([8,8],"float32");
          const selection = ctx.kernels.geometry_project_selection({mesh:source, resolution:size, atlas:mask, cameras:null});
          const prep = ctx.kernels.image_render_selection({image:rendered, mask:selection.mask, box, output_side});
          const {idx, val} = ctx.nd.load(edits, {only:["idx","val"], convert:{idx:"index32"}});
          const changed = ctx.kernels.image_apply_offsets({image:rendered, size, indices:idx, offsets:val}).blob;
          const patch = ctx.kernels.image_changed_pixels({base:rendered, edited:changed, size, downscale:"box", threshold:2}).blob;
          const hash=data=>ctx.kernels.hash_sha256({data}).sha256;
          return {init:hash(prep.init), noise:hash(prep.noise_mask),
                  grey:hash(prep.noise_mask_png), changed:hash(changed), patch:hash(patch)};
        }},
      }});
    "#);
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let actual = call(&rt, "arrays.expression", json!({
        "mesh":STANDARD.encode(mesh), "view":STANDARD.encode(view), "delta":STANDARD.encode(delta), "size":res,
        "box":prep.bx, "output_side":prep.gen_size
    })).await.unwrap();
    let png = |image: DynamicImage| {
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes,ImageFormat::Png).unwrap();
        format!("{:x}",Sha256::digest(bytes.into_inner()))
    };
    let noise = prep.noise_mask.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    assert_eq!(actual, json!({
        "init":png(DynamicImage::ImageRgb8(prep.init)),
        "noise":format!("{:x}",Sha256::digest(noise)),
        "grey":png(DynamicImage::ImageLuma8(expressions::noise_mask_gray(&prep.noise_mask,prep.gen_size))),
        "changed":png(DynamicImage::ImageRgb8(altered)), "patch":png(DynamicImage::ImageRgba8(patch)),
    }));
}

#[tokio::test]
async fn pixel_grids_and_silhouette_keep_png_bytes() {
    use image::{DynamicImage, ImageFormat};
    use polysprite_kernels::{bake3d, pixel_post};
    use sha2::{Digest, Sha256};
    use std::io::Cursor;
    let raw = include_bytes!("../../../../tests/fixtures/kernels_texture/ref_white.png");
    let cut = include_bytes!("../../../../tests/fixtures/kernels_texture/ref.png");
    let image = image::load_from_memory(raw).unwrap();
    let rgba = image::load_from_memory(cut).unwrap().to_rgba8();
    let root = workspace("pixel_grid");
    write_plugin(&root, "arrays", "", r#"
      import { renderPixelGrid, preparePaintSilhouette } from "./pixel_grid.js";
      definePlugin({actions: {
        "arrays.grid": {effect:"read", run(ctx, {raw, cut, scenarios, palette, anchors}) {
          const blob = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c=>c.charCodeAt(0)));
          const hash=data=>ctx.kernels.hash_sha256({data}).sha256;
          const source=blob(raw), cutout=blob(cut);
          const outputs=scenarios.map(({alpha, cfg, manual, one}) => hash(renderPixelGrid(ctx,source,
            alpha?cutout:null,cfg,{manualCutout:manual,already1x:one,kw:{palette,anchors}})));
          return {outputs,silhouette:hash(preparePaintSilhouette(ctx,cutout))};
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/pixel_grid.js"),
        include_str!("../../../../plugins/shared-2d/pixel_grid.js")).unwrap();
    let scenarios = [
        json!({"alpha": true, "cfg":{"grid_mode":"div4","outline":"inner"},"manual":false,"one":false}),
        json!({"alpha": true, "cfg":{"grid_mode":"fixed","target_px":31,"outline":"outer"},"manual":true,"one":false}),
        json!({"alpha": true, "cfg":{"enabled":false},"manual":false,"one":false}),
        json!({"alpha": false,"cfg":{"grid_mode":"div4"},"manual":false,"one":true}),
        json!({"alpha": false,"cfg":{"grid_mode":"auto"},"manual":false,"one":false}),
    ];
    let colors = [[0, 0, 0], [255, 255, 255], [238, 95, 46]];
    let anchors = [[10, 15, 20], [250, 220, 200], [223, 84, 73]];
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let result = call(&rt, "arrays.grid", json!({"raw":STANDARD.encode(raw), "cut":STANDARD.encode(cut),
        "scenarios":scenarios, "palette":colors, "anchors":anchors
    })).await.unwrap();
    let hash = |image: DynamicImage| {
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes, ImageFormat::Png).unwrap();
        format!("{:x}", Sha256::digest(bytes.into_inner()))
    };
    let expected = scenarios.iter().map(|s| hash(pixel_post::process_concept_pure(
        &image, s["alpha"].as_bool().unwrap().then_some(&rgba), &s["cfg"],
        s["manual"].as_bool().unwrap(), s["one"].as_bool().unwrap(), Some(&colors), Some(&anchors), false,
    ))).collect::<Vec<_>>();
    let silhouette = bake3d::prep_paint_ref(&DynamicImage::ImageRgba8(rgba));
    assert_eq!(result, json!({"outputs":expected,"silhouette":hash(DynamicImage::ImageRgb8(silhouette))}));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn refine_window_keeps_png_bytes() {
    use sha2::{Digest, Sha256};
    let root = workspace("refine_window");
    write_plugin(&root, "arrays", "", r#"
      import { prepareRefineView, compositeRefineView } from "./refine_views.js";
      definePlugin({actions: {
        "arrays.window": {effect:"read", run(ctx, {raw, mask, output}) {
          const blob = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c=>c.charCodeAt(0)));
          const hash = data => data ? ctx.kernels.hash_sha256({data}).sha256 : null;
          const image = blob(raw), depth = blob(mask), generated = blob(output);
          return [ "depth", "normal", "none" ].map((kind, i) => {
            const target=256, res=128, paletteSnap=i!==1, edgeHold=i!==2;
            const prep = prepareRefineView(ctx, {
              image, target, res, depth, normal:image, position:image, paletteSnap, edgeHold, controlKind:kind,
            });
            const rendered = compositeRefineView(ctx, prep, generated, paletteSnap);
            return [prep.crop, ...[prep.base,prep.init,prep.noise,prep.control,prep.depth,rendered].map(hash)];
          });
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/refine_views.js"),
        include_str!("../../../../plugins/lowpoly/lib/refine_views.js")).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let input = json!({
        "raw":STANDARD.encode(include_bytes!("../../../../tests/fixtures/kernels_texture/painted_0.png")),
        "mask":STANDARD.encode(include_bytes!("../../../../tests/fixtures/kernels_texture/bake_seen.png")),
        "output":STANDARD.encode(include_bytes!("../../../../tests/fixtures/kernels_texture/refine_gen.png")),
    });
    let actual = call(&rt, "arrays.window", input).await.unwrap();
    // Digest over the crop and the individual PNG digests in each case.
    let digest = format!("{:x}", Sha256::digest(serde_json::to_vec(&actual).unwrap()));
    assert_eq!(digest, "ad20cc43ad2a267d1a0c16c500d4a17d7f8bc91b95eb2c6bd49667d305d74c77");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn uv_masks_keep_tagged_and_resampled_bytes() {
    let root = workspace("uv_masks");
    write_plugin(&root, "arrays", "", r#"
      import { readBakeMask, transferBakeMask } from "./bake_mask.js";
      // The sampling op (Character reads coverage with
      // mesh_hidden_mask); its tagged and resampled bytes stay pinned here.
      function hiddenBakeAreas(ctx, mesh, mask, width, height) {
        const plan = mask ? { mask, fit_tolerance: 0.8, tag: "polysprite-bake-seen" } : { estimate_side: 512 };
        const { tag, ...result } = ctx.kernels.geometry_uv_sample_mask({
          mesh, width, height, mirrored: false, ...plan,
        });
        return result.blob ? { ...result, source: mask ? tag ?? "bake" : "estimate" } : result;
      }
      definePlugin({actions: {
        "arrays.mask": {effect:"read", run(ctx, {png, glb}) {
          const blob = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c=>c.charCodeAt(0)));
          const hash = data => data ? ctx.kernels.hash_sha256({data}).sha256 : null;
          const mask = blob(png), mesh = blob(glb);
          const read = readBakeMask(ctx, mask);
          const carry = transferBakeMask(ctx, mask, mesh, mesh);
          const hidden = wanted => hiddenBakeAreas(ctx, mesh, wanted, 64, 48);
          return { read:[read.width,read.height,read.source,hash(read.mask)], carry:hash(carry),
            hidden:[mask,null,blob("AAAA")].map(wanted => {
              const result=hidden(wanted);
              return [result.problem??null,result.source??null,hash(result.blob)];
            }) };
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/bake_mask.js"),
        include_str!("../../../../plugins/lowpoly/lib/bake_mask.js")).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let input = json!({
        "png":STANDARD.encode(include_bytes!("../../../../tests/fixtures/kernels_texture/bake_seen.png")),
        "glb":STANDARD.encode(include_bytes!("../../../../tests/fixtures/kernels_texture/baked_raw.glb")),
    });
    let actual = call(&rt, "arrays.mask", input).await.unwrap();
    assert_eq!(actual, json!({
        "read": [64, 64, "bake", "fcd11143e66458c7ad3733347fd9f07efe483b74957123dea0d64a4bc65c16bc"],
        "carry": "f2ba9211430a42ee8f9e5a6dda5c1187e19d9bff714ab9f57359de43e32a84f6",
        "hidden": [
            [null, "bake", "235a5f55a78372af5496fd9bda5b791682c6b7adcd4567fd5e5621911546ee81"],
            [null, "estimate", "b242fc55f2c8b48920aa325af916bc7fa6a7d9ddc418e08eefaf95a115c0c3cd"],
            ["invalid", null, null],
        ],
    }));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn texture_atlas_preserves_cutout_mask_and_model_bytes() {
    use sha2::{Digest, Sha256};
    let root = workspace("atlas_parts");
    write_plugin(&root, "arrays", "", r#"
      import { readTextureAtlas, patchTextureAtlas } from "./texture_atlas.js";
      definePlugin({actions: {
        "arrays.atlas": {effect:"read", run(ctx, {mask, glb, plain}) {
          const blob = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c=>c.charCodeAt(0)));
          const hash = data => data ? ctx.kernels.hash_sha256({data}).sha256 : null;
          const mesh = blob(glb);
          const read = (mesh, size, mode) => readTextureAtlas(ctx, mesh, size, mode);
          const patch = (mesh, atlas, mask) => patchTextureAtlas(ctx, mesh, atlas, mask);
          const atlas = read(mesh,0,false);
          const patched = patch(mesh,atlas.atlas,blob(mask));
          const variants = [read(patched,0,false),read(patched,7,false),read(patched,7,true)];
          return [hash(patched),read(blob(plain),0,false).atlas,
            ...variants.map(v=>[v.width,v.height,hash(v.atlas),hash(v.mask),hash(patch(patched,v.atlas,v.mask))])];
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/texture_atlas.js"),
        include_str!("../../../../plugins/lowpoly/lib/texture_atlas.js")).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let cutout = image::GrayImage::from_fn(64, 64, |x, y| image::Luma([if x / 4 == y / 4 { 0 } else { 255 }]));
    let mut mask_png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageLuma8(cutout).write_to(&mut mask_png,image::ImageFormat::Png).unwrap();
    let input = json!({
        "mask":STANDARD.encode(mask_png.into_inner()),
        "glb":STANDARD.encode(include_bytes!("../../../../tests/fixtures/kernels_texture/baked_raw.glb")),
        "plain":STANDARD.encode(include_bytes!("../../../../tests/fixtures/kernels_texture/lp.glb")),
    });
    let actual = call(&rt, "arrays.atlas", input).await.unwrap();
    let digest = format!("{:x}", Sha256::digest(serde_json::to_vec(&actual).unwrap()));
    assert_eq!(digest, "1ae6ee80751605853a8fb47fb16294b546c0ff9fafdffa31b011c9ebcf8b35af");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn paint_archive_and_projection_keep_exact_bytes() {
    use sha2::{Digest, Sha256};
    let root = workspace("paint_samples");
    write_plugin(&root, "arrays", "", r#"
      import { recordPaintLayer, applyPaintLayer } from "./paint_layers.js";
      definePlugin({actions: {
        "arrays.paint": {effect:"read", run(ctx, {glb, edit, mismatch, npz}) {
          const blob = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c=>c.charCodeAt(0)));
          const hash = data => data ? ctx.kernels.hash_sha256({data}).sha256 : null;
          const mesh = blob(glb), paint = blob(edit), different = blob(mismatch), saved = blob(npz);
          const base = ctx.kernels.mesh_base_texture({mesh}).blob;
          const record = (texture, base, previous) => recordPaintLayer(ctx, mesh, texture, base, previous);
          const apply = layer => applyPaintLayer(ctx, mesh, base, layer);
          const recorded = [record(paint,base,saved),record(paint,null,null),record(different,base,saved)];
          return [...recorded.map(r=>[hash(r.texture),hash(r.layer)]),hash(apply(saved)),
            hash(apply(recorded[0].layer)),hash(apply(blob("AAAA")))];
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/paint_layers.js"),
        include_str!("../../../../plugins/lowpoly/lib/paint_layers.js")).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let png = |side| {
        let rgba = image::RgbaImage::from_fn(side, side, |x, y| {
            image::Rgba([143, (x*y) as u8, 190, if x < y { 0 } else { 220 }])
        });
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(rgba).write_to(&mut png, image::ImageFormat::Png).unwrap();
        STANDARD.encode(png.into_inner())
    };
    let input = json!({
        "edit":png(64),"mismatch":png(96),
        "glb":STANDARD.encode(include_bytes!("../../../../tests/fixtures/kernels_texture/baked_raw.glb")),
        "npz":STANDARD.encode(include_bytes!("../../../../tests/fixtures/kernels_texture/paint_layer.npz")),
    });
    let actual = call(&rt, "arrays.paint", input).await.unwrap();
    let digest = format!("{:x}", Sha256::digest(serde_json::to_vec(&actual).unwrap()));
    assert_eq!(digest, "95abe73ba45077b5123c231222130606b9d6a7d8b3851d2ba0b04fe57c7f4c7c");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sculpt_capture_and_transfer_keep_exact_archives_and_glbs() {
    use sha2::{Digest, Sha256};
    let root = workspace("sculpt_samples");
    write_plugin(&root, "arrays", "", r#"
      import { captureSculptLayer, applySculptLayer } from "./sculpt_layers.js";
      definePlugin({actions: {
        "arrays.sculpt": {effect:"read", run(ctx, {glb}) {
          const mesh = ctx.blobs.create(Uint8Array.from(atob(glb), c=>c.charCodeAt(0)));
          const hash = data => data ? ctx.kernels.hash_sha256({data}).sha256 : null;
          const positions = ctx.kernels.mesh_positions({mesh}, {nd:true});
          const moved = ctx.kernels.mesh_edit({mesh,positions:positions.add(0.01).toBlob()}).blob;
          const capture = (before, after, prev=null) => captureSculptLayer(ctx, before, after, prev);
          const apply = layer => applySculptLayer(ctx, mesh, layer);
          const layer=capture(mesh,moved), clear=capture(moved,mesh,layer), again=capture(moved,moved,layer);
          const pick = result => [hash(result.mesh_blob),hash(result.layer_blob),result.applied];
          return [hash(layer),hash(clear),hash(again),pick(apply(layer)),pick(apply(ctx.blobs.create(new Uint8Array([1,2,3]))))];
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/sculpt_layers.js"),
        include_str!("../../../../plugins/lowpoly/lib/sculpt_layers.js")).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let mesh = include_bytes!("../../../../tests/fixtures/kernels_texture/lp.glb");
    let input = json!({
        "glb":STANDARD.encode(mesh),
    });
    let actual = call(&rt, "arrays.sculpt", input).await.unwrap();
    let layer = "0b62ed3d97e129734ede24eba88cea215303999e108cd812b1ea93ac49573ec0";
    assert_eq!(actual, json!([
        layer, null, layer,
        ["5f3e8297a807dc1e33fb0ac9a63abb993a592d2d4f35e2e25fc8e2697dccb5bc", layer, true],
        [format!("{:x}", Sha256::digest(mesh)),
         "039058c6f2c0cb492c533b0a4d14ef77cc0f78abccced5287d84a1a2011cfb81", false],
    ]));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn side_view_guard_keeps_reference_and_composited_pngs() {
    use sha2::{Digest, Sha256};
    let root = workspace("view_colors");
    write_plugin(&root, "arrays", "", r#"
      import { guardSideViews } from "./view_colors.js";
      definePlugin({actions: {
        "arrays.colors": {effect:"read", run(ctx, {glb, reference, side}) {
          const blob = bytes => ctx.blobs.create(Uint8Array.from(atob(bytes), c=>c.charCodeAt(0)));
          const hash = data => ctx.kernels.hash_sha256({data}).sha256;
          const mesh=blob(glb), front=blob(reference), lateral=blob(side);
          const cameras=[[0,0],[0,-90],[0,180],[1,90]], views=[front,lateral,front,lateral];
          const {pos_blobs:positions,depth_blobs:depths}=ctx.kernels.mesh_render_mv_layouts({mesh,cameras,res:64});
          const output = guardSideViews(ctx, views, cameras, positions, depths);
          const digests=output.map(hash);
          if(digests[1]===digests[3]) throw new Error("expected lateral correction");
          return digests;
        }},
      }});
    "#);
    fs::write(root.join("plugins/arrays/view_colors.js"),
        include_str!("../../../../plugins/lowpoly/lib/view_colors.js")).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let image = image::RgbImage::from_pixel(64, 64, image::Rgb([255, 0, 200]));
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(image).write_to(&mut png, image::ImageFormat::Png).unwrap();
    let input = json!({
        "glb":STANDARD.encode(include_bytes!("../../../../tests/fixtures/kernels_texture/lp.glb")),
        "reference":STANDARD.encode(include_bytes!("../../../../tests/fixtures/kernels_texture/painted_0.png")),
        "side":STANDARD.encode(png.into_inner()),
    });
    let actual = call(&rt, "arrays.colors", input).await.unwrap();
    let digest = format!("{:x}", Sha256::digest(serde_json::to_vec(&actual).unwrap()));
    assert_eq!(digest, "137a94d369008355270b062c0e9784179ed0329d9a2b6cc5945e7cc85078880b");
}

fn alpha_js(n: u32) -> String {
    format!(
        r#"
definePlugin({{
  actions: {{
    "alpha.ping": {{ effect: "read", run() {{ return {{ n: {n} }}; }} }},
  }},
}});
"#
    )
}

const BETA_JS: &str = r#"
definePlugin({
  actions: {
    "beta.slow": {
      effect: "read",
      run(ctx, args) { const end = Date.now() + args.ms; while (Date.now() < end) {} return "done"; },
    },
    "beta.ping": { effect: "read", run() { return "pong"; } },
  },
});
"#;

// -------------------------------------------------------------------------------------------------
// Finding 1: reload builds apart and swaps; requests never see an empty set; tokens survive.

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reload_swaps_atomically_and_keeps_frame_tokens_and_unchanged_engines() {
    let root = workspace("swap");
    write_plugin(&root, "alpha", PAGE_TOML, &alpha_js(0));
    write_plugin(&root, "beta", "", BETA_JS);
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let token = rt.frames.token_for("plugin:alpha", "alpha.panel").expect("page token");
    assert_eq!(call(&rt, "alpha.ping", json!({})).await.unwrap()["n"], 0);

    // Watch the live state from another thread while reloads run.
    let stop = Arc::new(AtomicBool::new(false));
    let gaps = Arc::new(AtomicUsize::new(0));
    let watcher = {
        let rt = Arc::clone(&rt);
        let stop = Arc::clone(&stop);
        let gaps = Arc::clone(&gaps);
        let token = token.clone();
        std::thread::spawn(move || {
            let mut looks = 0usize;
            while !stop.load(Ordering::SeqCst) {
                let has_action = rt.state.registry.read().unwrap().actions.contains_key("alpha.ping");
                let same_token = rt.frames.token_for("plugin:alpha", "alpha.panel").as_deref() == Some(token.as_str());
                let listed = rt.plugins.list().iter().filter(|p| p.loaded).count() == 2;
                if !has_action || !same_token || !listed {
                    gaps.fetch_add(1, Ordering::SeqCst);
                }
                looks += 1;
            }
            looks
        })
    };

    // A call into the unchanged plugin runs across the reloads: its engine is kept, not closed.
    let slow = {
        let rt = Arc::clone(&rt);
        tokio::spawn(async move { call(&rt, "beta.slow", json!({ "ms": 1500 })).await })
    };
    let beta_before = rt.plugins.list();
    for n in 1..=6u32 {
        write_plugin(&root, "alpha", PAGE_TOML, &alpha_js(n));
        let list = rt.plugins.reload().await.unwrap();
        assert!(info(&list, "alpha").loaded);
        assert_eq!(call(&rt, "alpha.ping", json!({})).await.unwrap()["n"], n, "the new code runs");
    }
    assert_eq!(slow.await.unwrap().unwrap(), json!("done"), "a call in an unchanged plugin survives");
    stop.store(true, Ordering::SeqCst);
    let looks = watcher.join().unwrap();
    assert!(looks > 0);
    assert_eq!(gaps.load(Ordering::SeqCst), 0, "a reload showed a missing action, page token or plugin");
    assert_eq!(rt.frames.token_for("plugin:alpha", "alpha.panel").unwrap(), token, "the page keeps its token");
    assert_eq!(beta_before.len(), rt.plugins.list().len());
    rt.shutdown();
}

// -------------------------------------------------------------------------------------------------
// Finding 2: a plugin that fails part-way registers nothing; a cross-plugin conflict turns away the
// plugin that causes it; the change event always goes out.

#[tokio::test]
async fn failed_plugin_registers_nothing_and_status_always_refreshes() {
    let root = workspace("partial");
    write_plugin(
        &root,
        "half",
        "",
        r#"
definePlugin({
  actions: {
    "half.a": { effect: "read", run() { return 1; } },
    "half.b": { effect: "sideways", run() { return 2; } },
  },
});
"#,
    );
    write_plugin(
        &root,
        "hooker",
        "",
        r#"
definePlugin({
  actions: { "hooker.ok": { effect: "read", run() { return 1; } } },
  hooks: [{ stage: "nobody.declares.this", run(ctx, p) { return p; } }],
});
"#,
    );
    write_plugin(&root, "beta", "", BETA_JS);
    let rt = runtime(&root);
    let v0 = rt.state.state_version();
    let list = rt.plugins.load_all().unwrap();
    assert!(rt.state.state_version() > v0, "plugins-changed was emitted");

    let half = info(&list, "half");
    assert!(!half.loaded);
    assert!(half.error.as_deref().unwrap().contains("sideways"), "{:?}", half.error);
    let hooker = info(&list, "hooker");
    assert!(!hooker.loaded);
    assert!(hooker.error.as_deref().unwrap().contains("nobody.declares.this"), "{:?}", hooker.error);
    assert!(info(&list, "beta").loaded);

    let reg = rt.state.registry.read().unwrap();
    assert!(!reg.actions.contains_key("half.a"), "the part that registered before the failure is gone");
    assert!(!reg.actions.contains_key("hooker.ok"));
    assert!(reg.actions.contains_key("beta.ping"));
    assert!(reg.hooks.is_empty());
    drop(reg);
    assert_eq!(call(&rt, "beta.ping", json!({})).await.unwrap(), json!("pong"));
    rt.shutdown();
}

// -------------------------------------------------------------------------------------------------
// Finding 6: the heap is 256 MB.

#[tokio::test]
async fn plugin_heap_is_256_mb() {
    assert_eq!(PluginLimits::default().memory_bytes, 256 * 1024 * 1024);
    assert_eq!(PluginLimits::default().call_ms, 20_000);
    assert_eq!(PluginLimits::default().long_ms, 300_000);
    let root = workspace("heap");
    write_plugin(
        &root,
        "big",
        "",
        r#"
definePlugin({
  actions: {
    "big.alloc": {
      effect: "read",
      run(ctx, args) { const b = new Uint8Array(args.mb * 1024 * 1024); b[b.length - 1] = 7; return b[b.length - 1]; },
    },
  },
});
"#,
    );
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    assert_eq!(call(&rt, "big.alloc", json!({ "mb": 120 })).await.unwrap(), json!(7));
    rt.shutdown();
}

// -------------------------------------------------------------------------------------------------
// Findings 3 + 4 (owner decision 7): `long` actions get the long budget; every time limit fails only
// its call with `too_long` and the reason, the plugin is never turned off, and Plugins lists it.

fn problem_reasons(rt: &KernelRuntime, name: &str) -> Vec<String> {
    info(&rt.plugins.list(), name).problems.iter().map(|p| p.reason.clone()).collect()
}

#[tokio::test]
async fn time_limits_fail_the_call_and_never_turn_the_plugin_off() {
    let root = workspace("budget");
    write_plugin(
        &root,
        "spin",
        "",
        r#"
function busy(ms) { const end = Date.now() + ms; while (Date.now() < end) {} return "done"; }
definePlugin({
  actions: {
    "spin.short": { effect: "read", run(ctx, a) { return busy(a.ms); } },
    "spin.long": { effect: "read", long: true, run(ctx, a) { return busy(a.ms); } },
  },
});
"#,
    );
    let rt = runtime(&root);
    rt.plugins.set_limits(PluginLimits {
        call_ms: 300,
        long_ms: 3000,
        ..PluginLimits::default()
    });
    rt.plugins.load_all().unwrap();

    assert_eq!(call(&rt, "spin.long", json!({ "ms": 900 })).await.unwrap(), json!("done"));

    for i in 0..7 {
        let err = call(&rt, "spin.short", json!({ "ms": 900 })).await.unwrap_err();
        assert_eq!(err.code, ErrorCode::TooLong, "breach {i}: {err:?}");
        assert_eq!(err.status, 408);
        assert_eq!(err.message, "spin title took too long: it ran for more than 0.3 s.");
        assert_eq!(call(&rt, "spin.short", json!({ "ms": 0 })).await.unwrap(), json!("done"), "breach {i}");
    }
    let list = rt.plugins.list();
    let spin = info(&list, "spin");
    assert!(spin.enabled && spin.loaded && spin.error.is_none(), "{spin:?}");
    assert_eq!(spin.problems.len(), 5, "the last five are kept");
    assert!(spin.problems.iter().all(|p| p.reason == "it ran for more than 0.3 s" && !p.when.is_empty()));
    assert!(rt.state.registry.read().unwrap().actions.contains_key("spin.short"));

    // Only the user's own choice is saved: nothing about problems, and they start empty again.
    let state: Value =
        serde_json::from_str(&fs::read_to_string(root.join("data/plugins_state.json")).unwrap_or("{}".into()))
            .unwrap();
    assert!(state.get("failed").is_none(), "{state}");
    rt.shutdown();
    let rt = runtime(&root);
    let list = rt.plugins.load_all().unwrap();
    assert!(info(&list, "spin").loaded && info(&list, "spin").problems.is_empty());
    rt.shutdown();
}

// -------------------------------------------------------------------------------------------------
// Finding 3 (owner decision 7): running out of memory fails the call with its reason; the plugin
// stays on and the next call gets a fresh engine.

#[tokio::test]
async fn out_of_memory_fails_the_call_and_the_next_call_gets_a_fresh_engine() {
    let root = workspace("oom");
    write_plugin(
        &root,
        "hog",
        "",
        r#"
let calls = 0;
definePlugin({
  actions: {
    "hog.eat": { effect: "read", run() { calls += 1; const a = []; for (;;) a.push(new Array(100000).fill(1)); } },
    "hog.count": { effect: "read", run() { calls += 1; return calls; } },
  },
});
"#,
    );
    let rt = runtime(&root);
    rt.plugins.set_limits(PluginLimits {
        memory_bytes: 48 * 1024 * 1024,
        ..PluginLimits::default()
    });
    rt.plugins.load_all().unwrap();
    assert_eq!(call(&rt, "hog.count", json!({})).await.unwrap(), json!(1));
    let err = call(&rt, "hog.eat", json!({})).await.unwrap_err();
    assert_eq!((err.code, err.status), (ErrorCode::PluginFailed, 500), "{err:?}");
    assert_eq!(err.message, "hog title stopped: it needed more than 48 MB of memory.");
    let list = rt.plugins.list();
    let hog = info(&list, "hog");
    assert!(hog.enabled && hog.loaded && hog.error.is_none(), "{hog:?}");
    assert_eq!(problem_reasons(&rt, "hog"), ["it needed more than 48 MB of memory"]);
    assert_eq!(call(&rt, "hog.count", json!({})).await.unwrap(), json!(1), "a fresh engine, its state anew");
    assert_eq!(call(&rt, "hog.count", json!({})).await.unwrap(), json!(2));
    rt.shutdown();
}

// -------------------------------------------------------------------------------------------------
// Owner decision 7: a call that doesn't answer Stop (a sync host function keeps it) fails after the
// grace time; its engine is closed without waiting for it and the next call gets a fresh one.

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_ignoring_stop_fails_and_the_next_call_gets_a_fresh_engine() {
    let root = workspace("stuck");
    write_plugin(
        &root,
        "stuck",
        "",
        r#"
let calls = 0;
definePlugin({
  actions: {
    "stuck.hang": { effect: "read", run(ctx) { calls += 1; ctx.progress(0.5, "hang"); return "late"; } },
    "stuck.count": { effect: "read", run() { calls += 1; return calls; } },
  },
});
"#,
    );
    let rt = runtime(&root);
    rt.plugins.set_limits(PluginLimits { stop_grace: Duration::from_millis(300), ..PluginLimits::default() });
    rt.plugins.load_all().unwrap();
    assert_eq!(call(&rt, "stuck.count", json!({})).await.unwrap(), json!(1));

    // The progress callback (a sync host function) asks Stop, then keeps the engine for 2 s.
    let cancel = Arc::new(AtomicBool::new(false));
    let progress: polysprite_studio_kernel::gpu::ProgressFn = {
        let cancel = Arc::clone(&cancel);
        Arc::new(move |_, _| {
            cancel.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_secs(2));
        })
    };
    let (owner, fn_ref) = handler(&rt, "stuck.hang");
    let t = Instant::now();
    let err = rt
        .plugins
        .invoke_fn(&owner, &fn_ref, vec![json!({})], Vec::new(), CallEnv::top(Effect::Global, None), 0, cancel, Some(progress))
        .await
        .unwrap_err();
    assert!(t.elapsed() < Duration::from_millis(1800), "it didn't wait for the stuck engine: {:?}", t.elapsed());
    assert_eq!((err.code, err.status), (ErrorCode::PluginFailed, 500), "{err:?}");
    assert_eq!(err.message, "stuck title stopped: it stopped responding to Stop.");
    assert_eq!(problem_reasons(&rt, "stuck"), ["it stopped responding to Stop"]);
    let t = Instant::now();
    assert_eq!(call(&rt, "stuck.count", json!({})).await.unwrap(), json!(1), "a fresh engine, its state anew");
    assert!(t.elapsed() < Duration::from_millis(1500), "the fresh engine doesn't wait for the old one");
    let list = rt.plugins.list();
    assert!(info(&list, "stuck").enabled && info(&list, "stuck").loaded);
    tokio::time::sleep(Duration::from_secs(2)).await; // the old engine's thread ends
    rt.shutdown();
}

// -------------------------------------------------------------------------------------------------
// Finding 5: Stop interrupts the plugin's JavaScript, also across ctx.call, and ends as cancelled.

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stop_interrupts_running_javascript_and_nested_calls() {
    let root = workspace("stop");
    write_plugin(
        &root,
        "loop",
        "",
        r#"
definePlugin({
  actions: {
    "loop.spin": { effect: "read", run() { for (;;) {} } },
    "loop.outer": { effect: "read", async run(ctx) { return await ctx.call("loop.spin", {}); } },
    "loop.ok": { effect: "read", run() { return "ok"; } },
  },
});
"#,
    );
    let rt = runtime(&root);
    rt.plugins.set_limits(PluginLimits { call_ms: 15_000, ..PluginLimits::default() });
    rt.plugins.load_all().unwrap();
    for action in ["loop.spin", "loop.outer"] {
        let cancel = Arc::new(AtomicBool::new(false));
        let stopper = {
            let cancel = Arc::clone(&cancel);
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(300)).await;
                cancel.store(true, Ordering::SeqCst);
            })
        };
        let t = Instant::now();
        let err = call_with(&rt, action, json!({}), cancel).await.unwrap_err();
        stopper.await.unwrap();
        assert_eq!(err.code, ErrorCode::Cancelled, "{action}: {err:?}");
        assert_eq!(err.message, "Stopped.");
        assert!(t.elapsed() < Duration::from_secs(3), "{action} stopped after {:?}", t.elapsed());
    }
    assert_eq!(call(&rt, "loop.ok", json!({})).await.unwrap(), json!("ok"), "the plugin lives on");
    // Stop before the call starts: it never runs.
    let cancel = Arc::new(AtomicBool::new(true));
    assert_eq!(call_with(&rt, "loop.ok", json!({}), cancel).await.unwrap_err().code, ErrorCode::Cancelled);
    rt.shutdown();
}

// -------------------------------------------------------------------------------------------------
// Finding 7: a call that waits on nothing ends at its wait limit (a breach), not never.

#[tokio::test]
async fn a_call_waiting_on_nothing_hits_its_wait_limit() {
    let root = workspace("wait");
    write_plugin(
        &root,
        "idle",
        "",
        r#"
definePlugin({
  actions: {
    "idle.forever": { effect: "read", async run() { await new Promise(() => {}); } },
    "idle.ok": { effect: "read", run() { return "ok"; } },
  },
});
"#,
    );
    let rt = runtime(&root);
    rt.plugins.set_limits(PluginLimits {
        wait_action: Duration::from_millis(500),
        ..PluginLimits::default()
    });
    rt.plugins.load_all().unwrap();
    let t = Instant::now();
    let err = tokio::time::timeout(Duration::from_secs(10), call(&rt, "idle.forever", json!({})))
        .await
        .expect("the call must end at its wait limit")
        .unwrap_err();
    assert!(t.elapsed() >= Duration::from_millis(500));
    assert_eq!(err.code, ErrorCode::TooLong, "{err:?}");
    assert_eq!(
        err.message,
        "idle title took too long: it waited more than 0.5 s for something that never came."
    );
    assert_eq!(call(&rt, "idle.ok", json!({})).await.unwrap(), json!("ok"));
    assert_eq!(problem_reasons(&rt, "idle"), ["it waited more than 0.5 s for something that never came"]);
    rt.shutdown();
}

// -------------------------------------------------------------------------------------------------
// Finding 8: thrown ActionErrors keep the app's codes (status follows the code, no fix); "internal"
// and unknown codes are bad_request; a plain Error is a bug in the plugin (internal).

#[tokio::test]
async fn plugin_errors_map_to_the_full_code_set() {
    let root = workspace("codes");
    write_plugin(
        &root,
        "err",
        "",
        r#"
definePlugin({
  actions: {
    "err.throw": {
      effect: "read",
      run(ctx, a) { throw new ActionError(a.message, { code: a.code, status: a.status, fix: { tool: "x" }, field: a.field }); },
    },
    "err.bug": { effect: "read", run() { null.boom(); } },
  },
});
"#,
    );
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let cases = [
        ("not_found", 500, ErrorCode::NotFound, 404),
        // A 4xx status the plugin supplies is kept (a restore refused with 409 stays 409); any
        // other status falls back to the code's own.
        ("in_use", 400, ErrorCode::InUse, 400),
        ("in_use", 409, ErrorCode::InUse, 409),
        ("in_use", 0, ErrorCode::InUse, 409),
        ("unavailable", 200, ErrorCode::Unavailable, 503),
        ("out_of_memory", 507, ErrorCode::OutOfMemory, 507),
        ("out_of_memory", 400, ErrorCode::OutOfMemory, 400),
        ("pending_edits", 400, ErrorCode::PendingEdits, 400),
        ("pending_edits", 0, ErrorCode::PendingEdits, 409),
        ("internal", 500, ErrorCode::Internal, 500),
        ("too_long", 408, ErrorCode::BadRequest, 408),
        ("made_up", 418, ErrorCode::BadRequest, 418),
    ];
    for (code, status, want, want_status) in cases {
        let err = call(&rt, "err.throw", json!({ "message": "Nope.", "code": code, "status": status, "field": "size" }))
            .await
            .unwrap_err();
        assert_eq!((err.code, err.status), (want, want_status), "{code}");
        assert_eq!(err.message, "Nope.");
        assert!(err.fix.is_none(), "a plugin's fix is dropped");
        assert_eq!(err.extra["field"], "size");
    }
    let err = call(&rt, "err.throw", json!({ "message": "Halt.", "code": "cancelled" })).await.unwrap_err();
    assert_eq!((err.code, err.message.as_str()), (ErrorCode::Cancelled, "Stopped."));
    let err = call(&rt, "err.bug", json!({})).await.unwrap_err();
    assert_eq!((err.code, err.status), (ErrorCode::Internal, 500), "{err:?}");
    assert!(err.message.starts_with("err title failed: "), "{}", err.message);
    rt.shutdown();
}

// -------------------------------------------------------------------------------------------------
// Finding 10: blob handles cross a nested call in both directions under each side's own ids.

#[tokio::test]
async fn blob_handles_cross_nested_calls_without_colliding() {
    let root = workspace("blobs");
    write_plugin(
        &root,
        "callee",
        "",
        r#"
definePlugin({
  actions: {
    "callee.take": {
      effect: "read",
      run(ctx, args) {
        const mine = ctx.blobs.create("callee-own");
        const read = new TextDecoder().decode(ctx.blobs.read(args.img));
        return { mine, echo: args.img, read, mineId: mine.$blob };
      },
    },
  },
});
"#,
    );
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let mut store = BlobStore::new();
    let first = store.insert(b"caller-one".to_vec()).unwrap();
    let second = store.insert(b"caller-two".to_vec()).unwrap();
    let caller = CallScope::new(0, "", CallEnv::top(Effect::Read, None), 0, Arc::new(AtomicBool::new(false)), None, store);
    let (owner, fn_ref) = handler(&rt, "callee.take");
    let (out, _) = rt
        .plugins
        .invoke_fn_scoped(&owner, &fn_ref, vec![json!({ "img": second.to_value() })], Vec::new(), caller.env.clone(), 1, &caller)
        .await
        .unwrap();
    assert_eq!(out["read"], "caller-two", "the callee read the blob the caller passed");
    assert_eq!(out["echo"], second.to_value(), "a passed handle comes back as the caller's id");
    let mine = BlobHandle::from_value(&out["mine"]).unwrap();
    assert_ne!(mine.id, first.id, "the callee's own blob doesn't take the caller's ids");
    assert_ne!(mine.id, second.id);
    let blobs = caller.blobs.lock().unwrap();
    assert_eq!(blobs.get(&mine.id).unwrap(), b"callee-own");
    assert_eq!(blobs.get(&first.id).unwrap(), b"caller-one", "the caller's blobs are untouched");
    assert_eq!(blobs.get(&second.id).unwrap(), b"caller-two");
    drop(blobs);
    rt.shutdown();
}

// -------------------------------------------------------------------------------------------------
// Findings 12 + 13: ctx.kernels has exactly the kernel's operations; ctx.library.projects passes
// its asset type filter.

#[tokio::test]
async fn ctx_kernels_lists_real_operations_only() {
    let root = workspace("kernels");
    write_plugin(
        &root,
        "kern",
        "",
        r#"
definePlugin({
  actions: {
    "kern.probe": {
      effect: "read",
      run(ctx) {
        return {
          real: typeof ctx.kernels.hash_sha256,
          fake: typeof ctx.kernels.no_such_kernel_op,
          operations: Object.keys(ctx.kernels),
          frozen: Object.isFrozen(ctx.kernels),
          sha: ctx.kernels.hash_sha256({ data: new TextEncoder().encode("abc") }).sha256,
        };
      },
    },
  },
});
"#,
    );
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let out = call(&rt, "kern.probe", json!({})).await.unwrap();
    assert_eq!(out["real"], "function");
    assert_eq!(out["fake"], "undefined");
    assert_eq!(
        out["operations"],
        json!(polysprite_kernels::plugin_ops::OPERATIONS.iter().map(|operation| operation.name).collect::<Vec<_>>())
    );
    assert_eq!(out["frozen"], true);
    assert_eq!(
        out["sha"],
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    rt.shutdown();
}

#[tokio::test]
async fn ctx_library_projects_passes_its_filter() {
    let root = workspace("library");
    write_plugin(
        &root,
        "lib",
        "permissions = [\"library\"]",
        r#"
definePlugin({
  actions: {
    "lib.list": { effect: "read", run(ctx, a) { return ctx.library.projects(a.filter); } },
  },
});
"#,
    );
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    // A filter the library can't match must leave nothing; dropped, it would list every project.
    let proj = root.join("projects").join("one");
    fs::create_dir_all(&proj).unwrap();
    write_doc(&proj, &mut ProjectDoc::new("thing", "one", false, false)).unwrap();
    let all = call(&rt, "lib.list", json!({ "filter": null })).await.unwrap();
    assert_eq!(all.as_array().map(|a| a.len()), Some(1), "{all}");
    let filtered = call(&rt, "lib.list", json!({ "filter": { "kind": "no-such-kind" } })).await.unwrap();
    assert_eq!(filtered, json!([]), "kind filter passed");
    let by_asset = call(&rt, "lib.list", json!({ "filter": { "assetType": "no/such-type" } })).await.unwrap();
    assert_eq!(by_asset, json!([]), "assetType filter passed (all: {all})");
    rt.shutdown();
}

// -------------------------------------------------------------------------------------------------
// An engine closed at stop_grace can't act any more; its old call's scope is gone,
// and the fresh engine has a host of its own.

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_engine_closed_for_ignoring_stop_can_no_longer_act() {
    let root = workspace("stuck_act");
    write_plugin(
        &root,
        "stuck",
        "",
        r#"
let calls = 0;
definePlugin({
  actions: {
    "stuck.act": { effect: "global", run(ctx) {
      calls += 1;
      ctx.progress(0.5, "hang");
      ctx.me.data.writeText("after.txt", "late");
      return "late";
    } },
    "stuck.count": { effect: "read", run() { calls += 1; return calls; } },
  },
});
"#,
    );
    let rt = runtime(&root);
    rt.plugins.set_limits(PluginLimits { stop_grace: Duration::from_millis(300), ..PluginLimits::default() });
    rt.plugins.load_all().unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let progress: polysprite_studio_kernel::gpu::ProgressFn = {
        let cancel = Arc::clone(&cancel);
        Arc::new(move |_, _| {
            cancel.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(1500));
        })
    };
    let (owner, fn_ref) = handler(&rt, "stuck.act");
    let err = rt
        .plugins
        .invoke_fn(&owner, &fn_ref, vec![json!({})], Vec::new(), CallEnv::top(Effect::Global, None), 0, cancel, Some(progress))
        .await
        .unwrap_err();
    assert_eq!(err.message, "stuck title stopped: it stopped responding to Stop.");
    assert_eq!(call(&rt, "stuck.count", json!({})).await.unwrap(), json!(1), "a fresh engine");
    tokio::time::sleep(Duration::from_millis(2000)).await; // the old engine's host function returns
    assert!(
        !root.join("data/plugin-data/stuck/after.txt").exists(),
        "the closed engine's call wrote after it had ended"
    );
    assert_eq!(call(&rt, "stuck.count", json!({})).await.unwrap(), json!(2));
    rt.shutdown();
}

// -------------------------------------------------------------------------------------------------
// Turning a plugin off answers at once, even with a call stuck in a host function.

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn turning_a_plugin_off_never_waits_for_a_stuck_call() {
    let root = workspace("stuck_off");
    write_plugin(
        &root,
        "stuck",
        "",
        r#"definePlugin({ actions: { "stuck.hang": { effect: "read", run(ctx) { ctx.progress(0.5, "hang"); return "late"; } } } });"#,
    );
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    let progress: polysprite_studio_kernel::gpu::ProgressFn =
        Arc::new(|_, _| std::thread::sleep(Duration::from_millis(2000)));
    let (owner, fn_ref) = handler(&rt, "stuck.hang");
    let running = {
        let rt = Arc::clone(&rt);
        tokio::spawn(async move {
            let cancel = Arc::new(AtomicBool::new(false));
            rt.plugins
                .invoke_fn(&owner, &fn_ref, vec![json!({})], Vec::new(), CallEnv::top(Effect::Read, None), 0, cancel, Some(progress))
                .await
        })
    };
    tokio::time::sleep(Duration::from_millis(300)).await;
    let t = Instant::now();
    let list = rt.plugins.disable("stuck").await.unwrap();
    assert!(t.elapsed() < Duration::from_millis(1000), "turning it off waited for the stuck call: {:?}", t.elapsed());
    assert!(!info(&list, "stuck").enabled && !info(&list, "stuck").loaded);
    let err = running.await.unwrap().unwrap_err();
    assert_eq!(err.message, "stuck title was turned off.", "{err:?}");
    rt.shutdown();
}

// -------------------------------------------------------------------------------------------------
// A shipped plugin's name is never taken by an added one; the
// developer folder may override either. Each plugin says where it comes from.

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_added_plugin_never_replaces_a_shipped_one() {
    use polysprite_studio_kernel::plugins::PluginSource;
    let root = workspace("sources");
    let who = |s: &str| format!(r#"definePlugin({{ actions: {{ "dup.who": {{ effect: "read", run() {{ return "{s}"; }} }} }} }});"#);
    write_plugin(&root, "dup", "", &who("bundled"));
    write_plugin_in(&root.join("data/plugins"), "dup", "", &who("user"));
    write_plugin_in(
        &root.join("data/plugins"),
        "extra",
        "",
        r#"definePlugin({ actions: { "extra.ping": { effect: "read", run() { return 1; } } } });"#,
    );
    let mut cfg = KernelRuntimeConfig::from_root(root.clone());
    cfg.plugin_dirs = vec![root.join("plugins"), root.join("data/plugins"), root.join("data/plugins-dev")];
    let rt = KernelRuntime::new(cfg, None, tokio::runtime::Handle::current());
    let list = rt.plugins.load_all().unwrap();
    let dups: Vec<_> = list.iter().filter(|p| p.name == "dup").collect();
    assert_eq!(dups.len(), 2, "{list:?}");
    assert!(dups[0].loaded && dups[0].error.is_none(), "{:?}", dups[0]);
    assert_eq!((dups[0].source, dups[0].hides.clone()), (PluginSource::Bundled, vec![PluginSource::User]));
    assert!(!dups[1].loaded, "{:?}", dups[1]);
    assert_eq!(dups[1].source, PluginSource::User);
    assert_eq!(
        dups[1].error.as_deref(),
        Some("A plugin named dup already comes with Polysprite; this copy isn't loaded.")
    );
    assert_eq!(info(&list, "extra").source, PluginSource::User);
    assert!(info(&list, "extra").loaded);
    assert_eq!(call(&rt, "dup.who", json!({})).await.unwrap(), json!("bundled"));

    // A developer copy overrides it (Copy to Dev).
    write_plugin_in(&root.join("data/plugins-dev"), "dup", "", &who("dev"));
    let list = rt.plugins.load_all().unwrap();
    let winner = list.iter().find(|p| p.name == "dup" && p.loaded).unwrap();
    assert_eq!((winner.source, winner.hides.clone()), (PluginSource::Dev, vec![PluginSource::Bundled, PluginSource::User]));
    assert_eq!(call(&rt, "dup.who", json!({})).await.unwrap(), json!("dev"));
    rt.shutdown();
}

#[tokio::test]
async fn plugin_test_runs_a_dev_plugins_tests_on_a_scratch_project_and_leaves_no_trace() {
    let root = workspace("plugin-test");
    write_plugin(&root, "kinds", "", r#"definePlugin({
  projectKinds: { note: { label: "Note", plural: "Notes", newLabel: "New Note", primaryScreens: ["desk"], defaultScreen: "desk", usesVariants: false } },
  screens: { desk: { label: "Desk", layout: "workbench", view: "script", kinds: ["note"], order: 1 } },
});"#);
    let dev = root.join("data/plugins-dev");
    write_plugin_in(&dev, "stash", "", r#"definePlugin({ actions: {
  "stash.put": { effect: "project", undo: "snapshot", run(ctx, a) { ctx.projectData.writeJson("stash.json", { value: a.value }); return { stored: a.value }; } },
  "stash.get": { effect: "read", run(ctx) { return ctx.projectData.readJson("stash.json"); } },
} });"#);
    let manifest = dev.join("stash/plugin.toml");
    fs::write(&manifest, fs::read_to_string(&manifest).unwrap().replace("default = \"on\"\n", "")).unwrap();
    fs::create_dir_all(dev.join("stash/tests")).unwrap();
    fs::write(dev.join("stash/tests/stash.js"), r#"
export async function stores_a_value(ctx) {
  await ctx.call("stash.put", { value: 4 });
  ctx.equal(await ctx.call("stash.get", {}), { value: 4 });
}
export async function fails_with_both_values(ctx) {
  console.log("before the check");
  ctx.equal(await ctx.call("stash.put", { value: 1 }), { stored: 2 });
}
export function throws() { null.x; }
"#).unwrap();
    let rt = runtime(&root);
    rt.plugins.load_all().unwrap();
    rt.plugins.set_ai_editing(true).unwrap();
    let live_projects = fs::read_dir(root.join("projects")).map(|d| d.count()).unwrap_or(0);

    let out = rt.execute_tool("plugin.test", json!({"name": "stash", "kind": "note"}), None, Default::default()).await.unwrap();
    let tests = out["tests"].as_array().unwrap();
    let by = |name: &str| tests.iter().find(|t| t["name"] == name).unwrap_or_else(|| panic!("{name} in {out}"));
    assert_eq!((out["ok"].clone(), out["passed"].clone(), out["failed"].clone()), (json!(false), json!(1), json!(2)), "{out}");
    assert_eq!(by("stores_a_value")["passed"], true);
    let failed = by("fails_with_both_values");
    assert_eq!(failed["error"], "expected {\"stored\":2}, got {\"stored\":1}");
    assert_eq!(failed["at"], "tests/stash.js:8");
    assert_eq!(failed["console"], json!(["before the check"]));
    assert!(by("throws")["error"].as_str().unwrap().contains("null"), "{out}");
    assert_eq!(by("throws")["at"], "tests/stash.js:10");

    let one = rt.execute_tool("plugin.test", json!({"name": "stash", "file": "stash.js", "kind": "note"}), None, Default::default()).await.unwrap();
    assert_eq!(one["tests"].as_array().unwrap().len(), 3);
    let missing = rt.execute_tool("plugin.test", json!({"name": "stash", "file": "nope.js"}), None, Default::default()).await.unwrap_err();
    assert!(missing.message.contains("tests/stash.js"), "{}", missing.message);

    // No kind given and none of its own: no project is open, so a call that needs one fails.
    let bare = rt.execute_tool("plugin.test", json!({"name": "stash", "file": "stash.js"}), None, Default::default()).await.unwrap();
    assert_eq!(bare["project_kind"], Value::Null);
    assert_eq!(bare["passed"], 0, "{bare}");
    let unknown = rt.execute_tool("plugin.test", json!({"name": "stash", "kind": "nope"}), None, Default::default()).await.unwrap_err();
    assert!(unknown.message.contains("a note"), "{}", unknown.message);
    // A plugin with a kind of its own gets a project of it.
    write_plugin_in(&dev, "pad", "", r#"definePlugin({
  projectKinds: { pad: { label: "Pad", plural: "Pads", newLabel: "New Pad", primaryScreens: ["padsk"], defaultScreen: "padsk", usesVariants: false } },
  screens: { padsk: { label: "Desk", layout: "workbench", view: "script", kinds: ["pad"], order: 1 } },
});"#);
    fs::create_dir_all(dev.join("pad/tests")).unwrap();
    fs::write(dev.join("pad/tests/a.js"), "export function has_a_project(ctx) { ctx.assert(ctx.project.info().kind === 'pad', 'kind'); }\n").unwrap();
    rt.plugins.load_all().unwrap();
    let own = rt.execute_tool("plugin.test", json!({"name": "pad"}), None, Default::default()).await.unwrap();
    assert_eq!((own["project_kind"].clone(), own["passed"].clone()), (json!("pad"), json!(1)), "{own}");

    assert_eq!(fs::read_dir(root.join("projects")).map(|d| d.count()).unwrap_or(0), live_projects);
    assert!(rt.state.current_project().is_none());
    assert!(!root.join("data/plugin-data/stash").exists());
    assert_eq!(fs::read_dir(root.join("data/tmp")).map(|d| d.count()).unwrap_or(0), 0, "the scratch folder is gone");
    rt.shutdown();
}
