//! Expected texture-kernel fixtures for paint-and-bake, rebake, refine, and palette post-processing
//! on small synthetic inputs.
//!
//! The inputs (a mesh, painted views, a reference cutout) and `expected.json` (shape and SHA-256 of each
//! output, or the value itself) live in `tests/fixtures/kernels_texture/`. This test checks they still
//! match what the Rust code gives; `POLYSPRITE_WRITE_FIXTURES=1` writes them again after a deliberate
//! change.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use image::imageops::FilterType;
use image::{DynamicImage, GrayImage, Rgb, RgbImage, Rgba, RgbaImage};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use polysprite_kernels::bake3d::{self, BakeConfig, CANONICAL_6_WEIGHTS, DEFAULT_6_VIEWS};
use polysprite_kernels::glb_io::{write_glb_bytes, MeshData};
use polysprite_kernels::glb_patch::read_surface;
use polysprite_kernels::{hidden_fill, mesh_ops, paint_layer, palette_ops, pixel_post, tex_post};

fn sha(b: &[u8]) -> String {
    Sha256::digest(b).iter().map(|x| format!("{:02x}", x)).collect()
}

struct Fx {
    dir: PathBuf,
    write: bool,
    got: BTreeMap<String, Value>,
    near_diffs: Vec<String>,
}

impl Fx {
    fn new() -> Self {
        // Read when the test runs: test binaries are shared between checkouts, so a compile-time path
        // can name another checkout, or one that no longer exists.
        let dir = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap())
            .join("../../../tests/fixtures/kernels_texture");
        let write = std::env::var("POLYSPRITE_WRITE_FIXTURES").map(|v| v == "1").unwrap_or(false);
        if write {
            std::fs::create_dir_all(&dir).unwrap();
        }
        Self { dir, write, got: BTreeMap::new(), near_diffs: Vec::new() }
    }

    /// An input file the test reads: written in write mode, else checked to be unchanged.
    fn input(&self, name: &str, bytes: &[u8]) {
        let p = self.dir.join(name);
        if self.write {
            std::fs::write(&p, bytes).unwrap();
        } else {
            let on_disk = std::fs::read(&p).unwrap_or_else(|_| {
                panic!("missing fixture {} (run with POLYSPRITE_WRITE_FIXTURES=1)", p.display())
            });
            assert!(on_disk == bytes, "input fixture {} changed: rerun with POLYSPRITE_WRITE_FIXTURES=1", name);
        }
    }

    fn png(&self, name: &str, img: &DynamicImage) {
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png).unwrap();
        self.input(name, &buf);
    }

    fn value(&mut self, name: &str, v: Value) {
        assert!(self.got.insert(name.to_string(), v).is_none(), "duplicate fixture key {}", name);
    }

    fn bytes(&mut self, name: &str, shape: &[usize], b: &[u8]) {
        self.value(name, json!({"shape": shape, "sha256": sha(b)}));
    }

    fn rgb(&mut self, name: &str, img: &RgbImage) {
        self.bytes(name, &[img.height() as usize, img.width() as usize, 3], img.as_raw());
    }

    fn gray(&mut self, name: &str, img: &GrayImage) {
        self.bytes(name, &[img.height() as usize, img.width() as usize], img.as_raw());
    }

    fn rgba(&mut self, name: &str, img: &RgbaImage) {
        self.bytes(name, &[img.height() as usize, img.width() as usize, 4], img.as_raw());
    }

    fn dynimg(&mut self, name: &str, img: &DynamicImage) {
        match img {
            DynamicImage::ImageLuma8(g) => self.gray(name, g),
            DynamicImage::ImageRgb8(i) => self.rgb(name, i),
            other => self.rgba(name, &other.to_rgba8()),
        }
    }

    fn file(&mut self, name: &str, b: &[u8]) {
        self.bytes(name, &[b.len()], b);
    }

    /// Output that goes through the platform's maths library (sin, atan2): Windows and Linux round it
    /// differently (UVs about 1e-5 apart, a pixel 1 apart), so it is kept as a file and compared with a
    /// tolerance. `floats`: compare as little-endian f32 words, else as bytes.
    fn near(&mut self, name: &str, shape: &[usize], b: &[u8], floats: bool) {
        let file = format!("near/{}.bin", name);
        self.value(name, json!({"shape": shape, "near": file}));
        let path = self.dir.join(&file);
        if self.write {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b).unwrap();
            return;
        }
        let want = std::fs::read(&path)
            .unwrap_or_else(|_| panic!("missing {} (run with POLYSPRITE_WRITE_FIXTURES=1)", path.display()));
        if !near_enough(&want, b, floats) {
            self.near_diffs.push(name.to_string());
        }
    }

    fn near_image(&mut self, name: &str, img: &DynamicImage) {
        match img {
            DynamicImage::ImageLuma8(g) => self.near(name, &[g.height() as usize, g.width() as usize], g.as_raw(), false),
            DynamicImage::ImageRgb8(i) => self.near(name, &[i.height() as usize, i.width() as usize, 3], i.as_raw(), false),
            other => {
                let i = other.to_rgba8();
                self.near(name, &[i.height() as usize, i.width() as usize, 4], i.as_raw(), false)
            }
        }
    }

    fn f32s(&mut self, name: &str, shape: &[usize], v: &[f32]) {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.bytes(name, shape, &b);
    }

    fn finish(self) {
        assert!(self.near_diffs.is_empty(), "texture fixtures differ beyond rounding: {:?} (rerun with POLYSPRITE_WRITE_FIXTURES=1 if meant)", self.near_diffs);
        let path = self.dir.join("expected.json");
        let text = serde_json::to_string_pretty(&self.got).unwrap() + "\n";
        if self.write {
            std::fs::write(&path, text).unwrap();
            return;
        }
        let on_disk = std::fs::read_to_string(&path)
            .unwrap_or_else(|_| panic!("missing {} (run with POLYSPRITE_WRITE_FIXTURES=1)", path.display()))
            .replace("\r\n", "\n");
        // Compared as text: serde_json reads floats back up to an ulp off, but writes them the same.
        if on_disk == text {
            return;
        }
        let want: BTreeMap<String, Value> = serde_json::from_str(&on_disk).unwrap();
        let mut diffs = Vec::new();
        for (k, v) in &self.got {
            let same = want.get(k).map(|w| serde_json::to_string(w).unwrap() == serde_json::to_string(v).unwrap());
            if same != Some(true) {
                diffs.push(k.clone());
            }
        }
        for k in want.keys() {
            if !self.got.contains_key(k) {
                diffs.push(format!("{} (gone)", k));
            }
        }
        assert!(diffs.is_empty(), "texture fixtures differ from the Rust code: {:?} (rerun with POLYSPRITE_WRITE_FIXTURES=1 if meant)", diffs);
    }
}

/// Same length, and every difference is rounding: bytes at most 1 apart on at most 1% of them, or f32
/// words (both normal numbers, so never an integer that changed) within 1e-4 of each other.
fn near_enough(want: &[u8], got: &[u8], floats: bool) -> bool {
    if want.len() != got.len() {
        return false;
    }
    if !floats {
        let off = want.iter().zip(got).filter(|(a, b)| a != b).count();
        return want.iter().zip(got).all(|(a, b)| a.abs_diff(*b) <= 1) && off * 100 <= want.len();
    }
    want.chunks(4).zip(got.chunks(4)).all(|(a, b)| {
        if a == b {
            return true;
        }
        let (Ok(a), Ok(b)) = (<[u8; 4]>::try_from(a), <[u8; 4]>::try_from(b)) else { return false };
        let (x, y) = (f32::from_le_bytes(a), f32::from_le_bytes(b));
        x.is_normal() && y.is_normal() && (x - y).abs() <= 1e-4 * x.abs().max(1.0)
    })
}

// ---------------------------------------------------------------------------------------------
// made-up inputs
// ---------------------------------------------------------------------------------------------

/// A lumpy figure-like ellipsoid with lat-long UVs (seams split), 1.8 tall, front nose on +Z.
fn figure_mesh() -> MeshData {
    let (rings, segs) = (12usize, 18usize);
    let mut m = MeshData::default();
    for i in 0..=rings {
        let th = std::f32::consts::PI * i as f32 / rings as f32;
        for j in 0..=segs {
            let ph = 2.0 * std::f32::consts::PI * j as f32 / segs as f32;
            let (st, ct) = th.sin_cos();
            let (sp, cp) = ph.sin_cos();
            let nose = 0.12 * cp.max(0.0).powi(3) * st * (if i < rings / 2 { 1.0 } else { 0.3 });
            let x = 0.38 * st * sp + 0.05 * ct;
            let z = 0.26 * st * cp + nose;
            let y = 0.9 - 0.9 * ct;
            m.positions.push([x, y, z]);
            m.uvs.push([j as f32 / segs as f32, i as f32 / rings as f32]);
        }
    }
    let row = segs + 1;
    for i in 0..rings {
        for j in 0..segs {
            let a = (i * row + j) as u32;
            let b = (i * row + j + 1) as u32;
            let c = ((i + 1) * row + j) as u32;
            let d = ((i + 1) * row + j + 1) as u32;
            m.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    mesh_ops::compute_smooth_normals(&mut m);
    m
}

fn painted_view(v: usize, res: u32) -> RgbImage {
    let mut im = RgbImage::new(res, res);
    for (x, y, p) in im.enumerate_pixels_mut() {
        let band = ((x / 6 + y / 9) % 3) as u8;
        *p = Rgb([
            (40 + v as u32 * 35 + x * 2) as u8,
            (200u32.saturating_sub(y * 2) as u8).wrapping_add(band * 20),
            (90 + ((x * y) % 50) + v as u32 * 10) as u8,
        ]);
    }
    im
}

/// A small RGBA cutout: a head and a body on a clear background, with a half-clear rim.
fn ref_cutout() -> RgbaImage {
    let (w, h) = (40u32, 56u32);
    let mut im = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 0]));
    for (x, y, p) in im.enumerate_pixels_mut() {
        let (fx, fy) = (x as f32, y as f32);
        let head = ((fx - 20.0) / 8.0).powi(2) + ((fy - 12.0) / 8.0).powi(2);
        let body = ((fx - 20.0) / 13.0).powi(2) + ((fy - 36.0) / 17.0).powi(2);
        if head <= 1.0 {
            *p = Rgba([236, 188, 150, 255]);
        } else if body <= 1.0 {
            *p = Rgba([40 + (y as u8), 70, 180 - (x as u8), 255]);
        } else if head <= 1.3 || body <= 1.15 {
            *p = Rgba([250, 250, 250, 120]);
        }
    }
    im
}

fn over_white(im: &RgbaImage) -> RgbImage {
    let mut out = RgbImage::new(im.width(), im.height());
    for (s, d) in im.pixels().zip(out.pixels_mut()) {
        let a = s[3] as u32;
        let c = |v: u8| ((v as u32 * a + 255 * (255 - a) + 127) / 255) as u8;
        *d = Rgb([c(s[0]), c(s[1]), c(s[2])]);
    }
    out
}

// ---------------------------------------------------------------------------------------------

#[test]
fn texture_kernel_fixtures() {
    let mut fx = Fx::new();
    let tmp = std::env::temp_dir().join(format!("ps_tex_fixtures_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    // inputs
    let mesh = figure_mesh();
    let lp_bytes = write_glb_bytes(&mesh).unwrap();
    fx.input("lp.glb", &lp_bytes);
    let lp_path = tmp.join("lp.glb");
    std::fs::write(&lp_path, &lp_bytes).unwrap();
    let painted: Vec<RgbImage> = (0..6).map(|v| painted_view(v, 64)).collect();
    for (i, v) in painted.iter().enumerate() {
        fx.png(&format!("painted_{}.png", i), &DynamicImage::ImageRgb8(v.clone()));
    }
    let cut = ref_cutout();
    fx.png("ref.png", &DynamicImage::ImageRgba8(cut.clone()));
    let white = over_white(&cut);
    fx.png("ref_white.png", &DynamicImage::ImageRgb8(white.clone()));
    let cut_dyn = DynamicImage::ImageRgba8(cut.clone());
    let white_dyn = DynamicImage::ImageRgb8(white.clone());

    // cameras (bake_outfit_views)
    let (views, weights) = bake3d::build_active_views();
    fx.value("active_views", json!({"views": views, "weights": weights}));
    fx.value(
        "camera_info",
        json!([(0i32, 0i32), (0, 90), (20, 45), (-20, 300), (90, 0), (-90, 180)]
            .iter()
            .map(|&(e, a)| bake3d::camera_info_for(e, a))
            .collect::<Vec<_>>()),
    );
    // 1. layouts (paint-and-bake: render_mv_layouts_full, each map saved as PNG)
    let full = bake3d::render_mv_layouts_full(&mesh, DEFAULT_6_VIEWS, 64).unwrap();
    for i in 0..6 {
        fx.rgb(&format!("layouts.normals.{}", i), &full.normals[i]);
        fx.rgb(&format!("layouts.positions.{}", i), &full.positions[i]);
        fx.gray(&format!("layouts.depths.{}", i), &full.depths[i]);
    }
    fx.value("layouts.frame", json!({"center": full.frame.center, "scale": full.frame.scale}));
    fx.value("layouts.camera_info", json!(full.camera_info));

    // 2. references
    let prepared = pixel_post::prepare_for_3d(&cut_dyn, 1024, 0.15, |_, _| Ok(())).unwrap();
    fx.rgb("prepare_for_3d", &prepared);
    fx.rgb("prepare_for_3d.small", &pixel_post::prepare_for_3d(&white_dyn, 96, 0.25, |_, _| Ok(())).unwrap());
    let prepared_dyn = DynamicImage::ImageRgb8(prepared.clone());
    fx.rgb("prep_paint_ref", &bake3d::prep_paint_ref(&prepared_dyn));
    fx.rgb("prep_paint_ref.cutout", &bake3d::prep_paint_ref(&cut_dyn));

    // 3. painted-view passes
    let guarded = bake3d::guard_side_views_by_yslice(&painted, DEFAULT_6_VIEWS, &full.positions, &full.depths);
    for (i, g) in guarded.iter().enumerate() {
        fx.rgb(&format!("guard_side_views.{}", i), g);
    }

    // 5. refine helpers (run_texture_refine_inner at a 128 px refine size)
    const RES: u32 = 128;
    let base = bake3d::upscale_view(&painted[0], RES);
    fx.rgb("upscale_view.grow", &base);
    fx.rgb("upscale_view.shrink", &bake3d::upscale_view(&painted[1], 40));
    let d_full = DynamicImage::ImageLuma8(full.depths[0].clone()).resize_exact(RES, RES, FilterType::Nearest).to_luma8();
    let cb = bake3d::refine_crop_box(&d_full, 24).expect("the figure is in view");
    fx.value("refine_crop_box", json!([cb.0, cb.1, cb.2]));
    fx.value("refine_crop_box.margin_3", json!(bake3d::refine_crop_box(&full.depths[1], 3).map(|b| vec![b.0 as i64, b.1 as i64, b.2 as i64])));
    fx.value("refine_crop_box.empty", json!(bake3d::refine_crop_box(&GrayImage::new(16, 16), 24).map(|b| b.2)));
    let init = bake3d::crop_square_rgb(&base, cb, RES, RES);
    fx.rgb("crop_square_rgb", &init);
    let d_crop = bake3d::crop_square_luma(&d_full, cb, RES, RES);
    fx.gray("crop_square_luma", &d_crop);
    let hold = bake3d::refine_hold_mask(&d_crop, 6.0, 10.0, 0.3).unwrap();
    fx.f32s("refine_hold_mask", &[RES as usize, RES as usize], &hold);
    fx.value("refine_hold_mask.empty", json!(bake3d::refine_hold_mask(&GrayImage::new(8, 8), 6.0, 10.0, 0.3).is_none()));
    let tri = |im: &RgbImage| DynamicImage::ImageRgb8(im.clone()).resize_exact(RES, RES, FilterType::Triangle).to_rgb8();
    let nrm_full = tri(&full.normals[0]);
    let pos_full = tri(&full.positions[0]);
    let dep_bi = DynamicImage::ImageLuma8(full.depths[0].clone()).resize_exact(RES, RES, FilterType::Triangle).to_luma8();
    for t in ["depth", "canny", "softedge"] {
        let raw = bake3d::generate_cn_map(t, &nrm_full, &pos_full, Some(&dep_bi));
        fx.rgb(&format!("cn_map.{}", t), &raw);
        fx.rgb(&format!("cn_map.{}.crop", t), &bake3d::crop_square_rgb_filter(&raw, cb, RES, RES, FilterType::Triangle));
    }
    fx.rgb("cn_map.depth_from_position", &bake3d::generate_cn_map("depth", &pos_full, &pos_full, None));
    fx.rgb("cn_map.depth_resized", &bake3d::generate_cn_map("depth", &nrm_full, &pos_full, Some(&full.depths[0])));
    let gen = painted_view(5, RES);
    fx.png("refine_gen.png", &DynamicImage::ImageRgb8(gen.clone()));
    fx.rgb("paste_square", &bake3d::paste_square(&base, &gen, cb));
    fx.rgb("paste_square.edge", &bake3d::paste_square(&base, &gen, (-20, 90, 70)));
    fx.rgb("crop_square_rgb.edge", &bake3d::crop_square_rgb(&base, (-20, 90, 70), 50, 50));
    for (name, f) in [("lanczos3", FilterType::Lanczos3), ("triangle", FilterType::Triangle), ("nearest", FilterType::Nearest)] {
        // Lanczos weights come from sin(), so they round differently per platform.
        let mut put = |key: String, img: DynamicImage| {
            if f == FilterType::Lanczos3 { fx.near_image(&key, &img) } else { fx.dynimg(&key, &img) }
        };
        put(format!("resize.rgb.{}", name), DynamicImage::ImageRgb8(painted[2].clone()).resize_exact(37, 81, f));
        put(format!("resize.rgba.{}", name), cut_dyn.resize_exact(23, 30, f));
        put(format!("resize.gray.{}", name), DynamicImage::ImageLuma8(full.depths[3].clone()).resize_exact(100, 50, f));
    }

    // 6. the bake (bake_outfit_views: bake_views_full, then hidden_fill::save_mask)
    let bake = |name: &str, fx: &mut Fx, cfg: &BakeConfig, orig: Option<&[RgbImage]>, depths: Option<&[GrayImage]>, views: &[RgbImage], cams: &[(f32, f32)], w: &[f32]| {
        let dst = tmp.join(format!("{}.glb", name));
        let out = bake3d::bake_views_full(&lp_path, views, orig, depths, cams, w, cfg, &dst).unwrap();
        let seen_path = tmp.join(format!("{}_seen.png", name));
        hidden_fill::save_mask(&seen_path, out.bake_seen.as_raw(), out.bake_seen.width() as usize, out.bake_seen.height() as usize, "bake").unwrap();
        let glb = std::fs::read(&dst).unwrap();
        fx.file(&format!("{}.glb", name), &glb);
        fx.rgb(&format!("{}.atlas", name), &out.atlas);
        fx.gray(&format!("{}.bake_seen", name), &out.bake_seen);
        fx.file(&format!("{}.bake_seen_png", name), &std::fs::read(&seen_path).unwrap());
        fx.value(&format!("{}.view_palette", name), json!(out.view_palette));
        glb
    };
    let mut cfg = BakeConfig::for_kind(false);
    cfg.tex_res = 64;
    cfg.bake_size = 64;
    let baked = bake("bake", &mut fx, &cfg, None, Some(&full.depths), &painted, DEFAULT_6_VIEWS, CANONICAL_6_WEIGHTS);
    fx.input("baked_raw.glb", &baked);
    let refined: Vec<RgbImage> = painted.iter().map(image::imageops::rotate180).collect();
    let mut pcfg = BakeConfig::for_kind(true);
    pcfg.tex_res = 48;
    pcfg.bake_size = 48;
    pcfg.view_palette_auto = 8;
    pcfg.feather_deg = 20.0;
    pcfg.symfill = false;
    pcfg.layout_frame = Some(full.frame);
    let _ = bake("bake_prop", &mut fx, &pcfg, Some(&painted), None, &refined, DEFAULT_6_VIEWS, CANONICAL_6_WEIGHTS);
    let mut vcfg = BakeConfig::for_kind(false);
    vcfg.tex_res = 32;
    vcfg.bake_size = 32;
    vcfg.view_palette = Some(vec![[20, 20, 30], [200, 60, 60], [60, 200, 90], [240, 240, 220], [90, 110, 230]]);
    vcfg.view_palette_extra = 2;
    vcfg.seam_mode = "nearest".into();
    let _ = bake("bake_palette", &mut fx, &vcfg, None, Some(&full.depths[..4]), &painted[..4], &DEFAULT_6_VIEWS[..4], &CANONICAL_6_WEIGHTS[..4]);
    let seen_raw = std::fs::read(tmp.join("bake_seen.png")).unwrap();
    fx.input("bake_seen.png", &seen_raw);
    let (enc, mw, mh, src) = hidden_fill::load_mask(&tmp.join("bake_seen.png")).unwrap();
    fx.bytes("load_mask", &[mh, mw], &enc);
    fx.value("load_mask.source", json!(src));
    let mirrored: Vec<u8> = enc.iter().map(|&v| if v == hidden_fill::UNSEEN { hidden_fill::MIRRORED } else { v }).collect();
    let mp = tmp.join("mirrored_seen.png");
    hidden_fill::save_mask(&mp, &mirrored, mw, mh, "estimate").unwrap();
    fx.file("save_mask.estimate", &std::fs::read(&mp).unwrap());

    // 7. texture settings (normalize_tex_post_cfg)
    let concept = json!({"enabled": true, "palette_mode": "preset", "palette_name": "pico-8", "grid_mode": "div4", "dither": "bayer-4", "dither_amount": 0.3});
    let base_cfg = json!({"tex_size": 256, "palette_tuner": {"enabled": true}});
    let cases = [
        ("none", None, None, None, None),
        ("sync", None, Some(base_cfg.clone()), None, Some(concept.clone())),
        ("raw", Some(json!({"tex_size": 128, "palette_mode": "auto", "sync_with_concept": false})), Some(base_cfg.clone()), None, Some(concept.clone())),
        ("raw_default_sync", Some(json!({"palette_mode": "auto"})), None, Some(false), Some(concept.clone())),
        ("concept_off", Some(json!({"nearest_sampler": false})), None, Some(true), Some(json!({"enabled": false}))),
    ];
    for (name, raw, b, ds, cc) in cases.iter() {
        let out = tex_post::normalize_tex_post_cfg(raw.as_ref(), b.as_ref(), *ds, cc.as_ref());
        fx.value(&format!("normalize_tex_post_cfg.{}", name), out);
    }
    fx.value("normalize_recipe.none", polysprite_kernels::palette_tuner::normalize_recipe(None));

    // 8. the post-process (apply_texture_post_for_outfit: plan, then patch_glb_atlas file to file)
    let raw_path = tmp.join("baked_raw.glb");
    std::fs::write(&raw_path, &baked).unwrap();
    let palettes = tmp.join("palettes");
    std::fs::create_dir_all(&palettes).unwrap();
    let concept_img = DynamicImage::ImageRgba8(cut.clone());
    let tpose_img = DynamicImage::ImageRgb8(painted[0].clone());
    let post_cases: Vec<(&str, Value, Value)> = vec![
        ("off", json!({"palette_mode": "none", "tex_size": 0, "nearest_sampler": false}), json!({})),
        ("preset", json!({"palette_mode": "preset", "palette_name": "pico-8", "tex_size": 32, "nearest_sampler": true, "dither": "bayer-2", "dither_amount": 0.2}), json!({})),
        ("auto", json!({"palette_mode": "auto", "auto_colors": 6, "tex_size": 0}), json!({})),
        ("concept", json!({"palette_mode": "concept", "auto_colors": 5, "tex_size": 32}), json!({})),
        ("tpose", json!({"palette_mode": "tpose", "auto_colors": 4, "tex_size": 32}), json!({})),
        ("view_palette", json!({"palette_mode": "auto", "auto_colors": 6, "tex_size": 32, "auto_source": "views"}),
         json!({"sig": "auto:6", "palette": [[10, 10, 10], [250, 60, 60], [60, 250, 60], [60, 60, 250]], "views_snapped": true})),
        ("tuner", json!({"palette_mode": "auto", "auto_colors": 6, "tex_size": 32, "palette_tuner": {"enabled": true}}), json!({})),
        ("tuner_preset", json!({"palette_mode": "preset", "palette_name": "pico-8", "tex_size": 32, "palette_tuner": {"enabled": true, "dither": "none"}}), json!({})),
    ];
    for (name, raw_cfg, view_state) in post_cases.iter() {
        let mut cfg = tex_post::normalize_tex_post_cfg(Some(raw_cfg), None, Some(false), None);
        cfg["palette_tuner_applied"] = polysprite_kernels::palette_tuner::normalize_recipe(cfg.get("palette_tuner"));
        let src = tex_post::PostSources {
            concept: Some(&concept_img),
            tpose: Some(&tpose_img),
            view_state,
            workspace_dir: Some(&tmp),
            palettes_dir: &palettes,
        };
        let mut pre = |tsz: u32, use_mode: bool| tex_post::pre_atlas(&std::fs::read(&raw_path).unwrap(), tsz, use_mode);
        let (plan, use_mode) = tex_post::plan_texture_post(&cfg, &src, &mut pre, &tex_post::kmeans_seeds).unwrap();
        let (tsz, nearest) = tex_post::atlas_settings(&cfg);
        let dst = tmp.join(format!("final_{}.glb", name));
        palette_ops::patch_glb_atlas(&raw_path, &dst, tsz, nearest, use_mode, |a| tex_post::post_atlas(a, &plan)).unwrap();
        fx.value(&format!("post.{}.cfg", name), cfg.clone());
        fx.file(&format!("post.{}.glb", name), &std::fs::read(&dst).unwrap());
        fx.value(&format!("post.{}.plan", name), json!({
            "sig": tex_post::view_palette_plan_sig(&cfg, &src),
            "palette": tex_post::baked_view_palette(&cfg, &src),
            "use_mode": use_mode,
        }));
        // the atlas pass on the atlas alone (what post_atlas gives the texture.atlas hooks)
        let atlas = tex_post::pre_atlas(&baked, tsz, use_mode).unwrap();
        let mut pre2 = |_: u32, _: bool| Ok(atlas.clone());
        let (plan2, _) = tex_post::plan_texture_post(&cfg, &src, &mut pre2, &tex_post::kmeans_seeds).unwrap();
        fx.rgb(&format!("post.{}.atlas", name), &tex_post::post_atlas(&atlas, &plan2).unwrap());
    }

    // 9. touch-ups, face and wiggle put back (finish_projection_texture)
    let odir = tmp.join("outfit");
    std::fs::create_dir_all(&odir).unwrap();
    let final_bytes = std::fs::read(tmp.join("final_off.glb")).unwrap();
    fx.input("final.glb", &final_bytes);
    let surf = read_surface(&final_bytes).unwrap();
    let (base_rgb, base_png) = paint_layer::projection_base(&final_bytes).unwrap().unwrap();
    fx.file("projection_base.png", &base_png);
    fx.rgb("projection_base.atlas", &base_rgb);
    let mut edited = base_rgb.clone();
    for y in 10..30 {
        for x in 8..40 {
            edited.put_pixel(x, y, Rgb([250, 20, 20]));
        }
    }
    let layer = paint_layer::extract_layer(&DynamicImage::ImageRgb8(edited), &base_rgb, &surf, None);
    assert!(paint_layer::paint_count(Some(&layer)) > 0, "the made-up touch-up paints something");
    let layer_path = paint_layer::paint_layer_path(&odir);
    paint_layer::save_layer(&layer_path, &layer).unwrap();
    fx.input("paint_layer.npz", &std::fs::read(&layer_path).unwrap());
    let wig_pos: Vec<[f32; 3]> = surf.positions.iter().map(|p| [p[0] + 0.01, p[1], p[2]]).collect();
    let wig: Vec<[f32; 3]> = surf.positions.iter().map(|p| [p[1].clamp(0.0, 1.0), 0.0, 0.0]).collect();
    let wig_flat: Vec<f32> = wig_pos.iter().chain(wig.iter()).flatten().copied().collect();
    fx.input("wiggle.f32", &wig_flat.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    let face = |b: &RgbImage| -> Option<RgbImage> {
        let mut o = b.clone();
        for p in o.pixels_mut() {
            *p = Rgb([255 - p[0], p[1], p[2] / 2]);
        }
        Some(o)
    };
    let finish = |name: &str, fx: &mut Fx, with_layer: bool, wiggle: bool, with_face: bool| {
        let d = tmp.join(format!("finish_{}", name));
        std::fs::create_dir_all(&d).unwrap();
        if with_layer {
            std::fs::copy(&layer_path, paint_layer::paint_layer_path(&d)).unwrap();
        }
        let fp = d.join("final.glb");
        std::fs::write(&fp, &final_bytes).unwrap();
        let ws = if wiggle { Some((wig_pos.as_slice(), wig.as_slice())) } else { None };
        let fc: &dyn Fn(&RgbImage) -> Option<RgbImage> = &face;
        let (base, base_png) = paint_layer::projection_base(&final_bytes).unwrap().unwrap();
        std::fs::write(paint_layer::paint_base_path(&d), base_png).unwrap();
        let result = paint_layer::finish_projection_glb(&final_bytes, base,
            if with_layer { Some(&layer) } else { None }, ws, if with_face { Some(fc) } else { None }).unwrap();
        if let Some(data) = result { std::fs::write(&fp, data).unwrap(); }
        fx.file(&format!("finish.{}.glb", name), &std::fs::read(&fp).unwrap());
        fx.file(&format!("finish.{}.paint_base", name), &std::fs::read(paint_layer::paint_base_path(&d)).unwrap());
    };
    finish("layer", &mut fx, true, false, false);
    finish("layer_face_wiggle", &mut fx, true, true, true);
    finish("face", &mut fx, false, false, true);
    finish("nothing", &mut fx, false, false, false);

    // 10. apply texture density (post_texture_apply_density: relayout, then the no-views remap)
    let stamps: Vec<[f64; 6]> = vec![[0.0, 1.5, 0.25, 0.35, 2.0, 0.0], [0.0, 0.4, 0.2, 0.3, 0.5, 1.0]];
    let old_surf = read_surface(&baked).unwrap();
    for layout in ["axis", "xatlas"] {
        let (new_lp, stats) =
            polysprite_kernels::detail_texel::relayout_with_stats(&lp_bytes, &stamps, layout, 64, Some(&old_surf), &[]).unwrap();
        fx.near(&format!("density.{}.lp", layout), &[new_lp.len()], &new_lp, true);
        fx.value(&format!("density.{}.stats", layout), stats);
        if layout == "axis" {
            let (new_raw, _) = polysprite_kernels::detail_texel::remap_raw_bake_glb(&baked, &new_lp).unwrap();
            fx.near("density.raw", &[new_raw.len()], &new_raw, true);
            let new_s = read_surface(&new_raw).unwrap();
            let remapped = polysprite_kernels::detail_texel::remap_bake_seen(&enc, mw, mh, &old_surf, &new_s);
            fx.bytes("density.bake_seen", &[mh, mw], &remapped);
        }
    }
    let (_, no_stats) = polysprite_kernels::detail_texel::relayout_with_stats(&lp_bytes, &[], "axis", 64, None, &[]).unwrap();
    fx.value("density.no_stamps.stats", no_stats);

    let _ = std::fs::remove_dir_all(&tmp);
    fx.finish();
}
