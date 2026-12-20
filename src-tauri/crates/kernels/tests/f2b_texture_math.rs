//! The texture goldens read the pinned inputs directly, independently of the GLB fixture writer.
use image::imageops::FilterType;
use image::{DynamicImage, GrayImage, Rgb, RgbImage};
use polysprite_kernels::{bake3d, glb_io, glb_patch, paint_layer, palette_tuner, tex_post};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::Path;

const BAKED: &[u8] = include_bytes!("../../../../tests/fixtures/kernels_texture/baked_raw.glb");
const LP: &[u8] = include_bytes!("../../../../tests/fixtures/kernels_texture/lp.glb");
const FINAL: &[u8] = include_bytes!("../../../../tests/fixtures/kernels_texture/final.glb");

fn image(name: &str) -> DynamicImage {
    // Read when the test runs: test binaries are shared between checkouts, so a compile-time path
    // can name another checkout, or one that no longer exists.
    let folder = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("../../../tests/fixtures/kernels_texture");
    image::open(folder.join(name)).unwrap()
}

fn expected() -> Value {
    serde_json::from_str(include_str!(
        "../../../../tests/fixtures/kernels_texture/expected.json"
    ))
    .unwrap()
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn check(want: &Value, key: &str, shape: &[usize], bytes: &[u8]) {
    assert_eq!(want[key]["shape"], json!(shape), "{key} shape");
    assert_eq!(want[key]["sha256"], sha(bytes), "{key} pixels");
}

fn rgb(want: &Value, key: &str, image: &RgbImage) {
    check(
        want,
        key,
        &[image.height() as usize, image.width() as usize, 3],
        image.as_raw(),
    );
}

#[test]
fn test_refine_helpers() {
    let want = expected();
    let full = bake3d::render_mv_layouts_full(
        &glb_io::read_glb_bytes(LP).unwrap(),
        bake3d::DEFAULT_6_VIEWS,
        64,
    )
    .unwrap();
    const RES: u32 = 128;
    let base = bake3d::upscale_view(&image("painted_0.png").to_rgb8(), RES);
    rgb(&want, "upscale_view.grow", &base);
    rgb(
        &want,
        "upscale_view.shrink",
        &bake3d::upscale_view(&image("painted_1.png").to_rgb8(), 40),
    );
    let resize_gray = |gray: &GrayImage, filter| {
        DynamicImage::ImageLuma8(gray.clone())
            .resize_exact(RES, RES, filter)
            .to_luma8()
    };
    let depth = resize_gray(&full.depths[0], FilterType::Nearest);
    let crop = bake3d::refine_crop_box(&depth, 24).unwrap();
    assert_eq!(json!(crop), want["refine_crop_box"]);
    assert_eq!(
        json!(bake3d::refine_crop_box(&full.depths[1], 3)),
        want["refine_crop_box.margin_3"]
    );
    assert!(bake3d::refine_crop_box(&GrayImage::new(16, 16), 24).is_none());
    assert!(want["refine_crop_box.empty"].is_null());
    rgb(
        &want,
        "crop_square_rgb",
        &bake3d::crop_square_rgb(&base, crop, RES, RES),
    );
    let depth_crop = bake3d::crop_square_luma(&depth, crop, RES, RES);
    check(&want, "crop_square_luma", &[128, 128], depth_crop.as_raw());
    let hold = bake3d::refine_hold_mask(&depth_crop, 6.0, 10.0, 0.3).unwrap();
    let mask: Vec<_> = hold.iter().flat_map(|v| v.to_le_bytes()).collect();
    check(&want, "refine_hold_mask", &[128, 128], &mask);
    assert!(bake3d::refine_hold_mask(&GrayImage::new(8, 8), 6.0, 10.0, 0.3).is_none());
    assert_eq!(want["refine_hold_mask.empty"], true);
    let resize_rgb = |rgb: &RgbImage| {
        DynamicImage::ImageRgb8(rgb.clone())
            .resize_exact(RES, RES, FilterType::Triangle)
            .to_rgb8()
    };
    let normals = resize_rgb(&full.normals[0]);
    let positions = resize_rgb(&full.positions[0]);
    let depth = resize_gray(&full.depths[0], FilterType::Triangle);
    for mode in ["depth", "canny", "softedge"] {
        let generated = bake3d::generate_cn_map(mode, &normals, &positions, Some(&depth));
        rgb(&want, &format!("cn_map.{mode}"), &generated);
        rgb(
            &want,
            &format!("cn_map.{mode}.crop"),
            &bake3d::crop_square_rgb_filter(&generated, crop, RES, RES, FilterType::Triangle),
        );
    }
    rgb(
        &want,
        "cn_map.depth_from_position",
        &bake3d::generate_cn_map("depth", &positions, &positions, None),
    );
    rgb(
        &want,
        "cn_map.depth_resized",
        &bake3d::generate_cn_map("depth", &normals, &positions, Some(&full.depths[0])),
    );
    let generated = image("refine_gen.png").to_rgb8();
    rgb(
        &want,
        "paste_square",
        &bake3d::paste_square(&base, &generated, crop),
    );
    rgb(
        &want,
        "paste_square.edge",
        &bake3d::paste_square(&base, &generated, (-20, 90, 70)),
    );
    rgb(
        &want,
        "crop_square_rgb.edge",
        &bake3d::crop_square_rgb(&base, (-20, 90, 70), 50, 50),
    );
}

#[test]
fn test_normalize_tex_post_cfg() {
    let want = expected();
    let concept = json!({"enabled":true,"palette_mode":"preset","palette_name":"pico-8","grid_mode":"div4","dither":"bayer-4","dither_amount":0.3});
    let base = json!({"tex_size":256,"palette_tuner":{"enabled":true}});
    let cases = [
        ("none", None, None, None, None),
        ("sync", None, Some(&base), None, Some(concept.clone())),
        (
            "raw",
            Some(json!({"tex_size":128,"palette_mode":"auto","sync_with_concept":false})),
            Some(&base),
            None,
            Some(concept.clone()),
        ),
        (
            "raw_default_sync",
            Some(json!({"palette_mode":"auto"})),
            None,
            Some(false),
            Some(concept),
        ),
        (
            "concept_off",
            Some(json!({"nearest_sampler":false})),
            None,
            Some(true),
            Some(json!({"enabled":false})),
        ),
    ];
    for (name, raw, base, sync, concept) in cases {
        let actual = tex_post::normalize_tex_post_cfg(raw.as_ref(), base, sync, concept.as_ref());
        assert_eq!(
            actual,
            want[format!("normalize_tex_post_cfg.{name}")],
            "{name}"
        );
    }
    assert_eq!(
        palette_tuner::normalize_recipe(None),
        want["normalize_recipe.none"]
    );
}

#[test]
fn test_post_glb_and_atlas() {
    let want = expected();
    let concept = image("ref.png");
    let tpose = image("painted_0.png");
    let cases = [
        (
            "off",
            json!({"palette_mode":"none","tex_size":0,"nearest_sampler":false}),
            json!({}),
        ),
        (
            "preset",
            json!({"palette_mode":"preset","palette_name":"pico-8","tex_size":32,"nearest_sampler":true,"dither":"bayer-2","dither_amount":0.2}),
            json!({}),
        ),
        (
            "auto",
            json!({"palette_mode":"auto","auto_colors":6,"tex_size":0}),
            json!({}),
        ),
        (
            "concept",
            json!({"palette_mode":"concept","auto_colors":5,"tex_size":32}),
            json!({}),
        ),
        (
            "tpose",
            json!({"palette_mode":"tpose","auto_colors":4,"tex_size":32}),
            json!({}),
        ),
        (
            "view_palette",
            json!({"palette_mode":"auto","auto_colors":6,"tex_size":32,"auto_source":"views"}),
            json!({"sig":"auto:6","palette":[[10,10,10],[250,60,60],[60,250,60],[60,60,250]],"views_snapped":true}),
        ),
        (
            "tuner",
            json!({"palette_mode":"auto","auto_colors":6,"tex_size":32,"palette_tuner":{"enabled":true}}),
            json!({}),
        ),
        (
            "tuner_preset",
            json!({"palette_mode":"preset","palette_name":"pico-8","tex_size":32,"palette_tuner":{"enabled":true,"dither":"none"}}),
            json!({}),
        ),
    ];
    let mut mismatches = Vec::new();
    for (name, raw, view_state) in cases {
        let mut config = tex_post::normalize_tex_post_cfg(Some(&raw), None, Some(false), None);
        config["palette_tuner_applied"] =
            palette_tuner::normalize_recipe(config.get("palette_tuner"));
        assert_eq!(config, want[format!("post.{name}.cfg")]);
        let src = tex_post::PostSources {
            concept: Some(&concept),
            tpose: Some(&tpose),
            view_state: &view_state,
            workspace_dir: None,
            palettes_dir: Path::new(""),
        };
        let (plan, mode) = tex_post::plan_texture_post(
            &config,
            &src,
            &mut |size, mode| tex_post::pre_atlas(BAKED, size, mode),
            &tex_post::kmeans_seeds,
        )
        .unwrap();
        assert_eq!(
            json!({"sig": tex_post::view_palette_plan_sig(&config, &src), "palette": tex_post::baked_view_palette(&config, &src),
                          "use_mode": mode}),
            want[format!("post.{name}.plan")]
        );
        let (size, _) = tex_post::atlas_settings(&config);
        let atlas = tex_post::pre_atlas(BAKED, size, mode).unwrap();
        let tuned = tex_post::post_atlas(&atlas, &plan).unwrap();
        rgb(&want, &format!("post.{name}.atlas"), &tuned);
        let glb = tex_post::texture_post_glb(BAKED, None, &config, &src).unwrap();
        if want[format!("post.{name}.glb")]["sha256"] != sha(&glb) {
            mismatches.push(name);
        }
    }
    assert!(mismatches.is_empty(), "GLB byte mismatches: {mismatches:?}");
}

#[test]
fn test_finish_texture() {
    let want = expected();
    let (base, base_png) = paint_layer::projection_base(FINAL).unwrap().unwrap();
    rgb(&want, "projection_base.atlas", &base);
    assert_eq!(sha(&base_png), want["projection_base.png"]["sha256"]);
    let layer = paint_layer::layer_from_npz_bytes(include_bytes!(
        "../../../../tests/fixtures/kernels_texture/paint_layer.npz"
    ))
    .unwrap();
    let n = glb_patch::read_surface(FINAL).unwrap().positions.len();
    let weights: Vec<[f32; 3]> =
        include_bytes!("../../../../tests/fixtures/kernels_texture/wiggle.f32")
            .chunks_exact(12)
            .map(|bytes| {
                std::array::from_fn(|i| {
                    f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
                })
            })
            .collect();
    assert_eq!(weights.len(), 2 * n);
    let edit = |image: &RgbImage| {
        Some(RgbImage::from_fn(image.width(), image.height(), |x, y| {
            let [r, g, b] = image.get_pixel(x, y).0;
            Rgb([255 - r, g, b / 2])
        }))
    };
    let edit: &dyn Fn(&RgbImage) -> Option<RgbImage> = &edit;
    let cases = [
        ("layer", Some(&layer), None, None),
        (
            "layer_face_wiggle",
            Some(&layer),
            Some(weights.split_at(n)),
            Some(edit),
        ),
        ("face", None, None, Some(edit)),
        ("nothing", None, None, None),
    ];
    let mut mismatches = Vec::new();
    for (name, layer, wiggle, face) in cases {
        let finished =
            paint_layer::finish_projection_glb(FINAL, base.clone(), layer, wiggle, face).unwrap();
        assert_eq!(finished.is_none(), name == "nothing");
        assert_eq!(
            sha(&base_png),
            want[format!("finish.{name}.paint_base")]["sha256"]
        );
        if want[format!("finish.{name}.glb")]["sha256"] != sha(finished.as_deref().unwrap_or(FINAL))
        {
            mismatches.push(name);
        }
    }
    assert!(paint_layer::layer_from_npz_bytes(b"junk").is_none());
    assert!(paint_layer::projection_base(LP).unwrap().is_none());
    assert!(mismatches.is_empty(), "GLB byte mismatches: {mismatches:?}");
}
