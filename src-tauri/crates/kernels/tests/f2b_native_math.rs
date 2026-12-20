use image::{DynamicImage, Rgb, RgbImage, Rgba, RgbaImage};
use polysprite_kernels::{
    detail_texel, expressions, glb_io, glb_patch, knife3d, outfit_ops, paint_layer, pixel_post,
    preview3d,
};
use serde_json::json;

const BOX_FACES: [u32; 36] = [
    0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2, 0, 4, 7, 0, 7, 3, 1, 2,
    6, 1, 6, 5,
];

fn box_mesh(lo: [f32; 3], hi: [f32; 3]) -> glb_io::MeshData {
    let [x0, y0, z0] = lo;
    let [x1, y1, z1] = hi;
    glb_io::MeshData {
        positions: vec![
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        indices: BOX_FACES.to_vec(),
        normals: vec![],
        uvs: vec![],
        texture_png: None,
        alpha_cutout: false,
    }
}

#[test]
fn test_detail_weights_known_answer() {
    let vertices = [[0.0, 0.5, 0.0], [5.0, 5.0, 5.0]];
    let stamps = [
        [0.0, 0.5, 0.0, 0.2, 1.0, 0.0],
        [0.0, 0.5, 0.0, 0.2, 0.5, 0.0],
        [0.0, 0.5, 0.0, 0.2, 1.0, 1.0],
    ];
    let weights: Vec<f32> = detail_texel::detail_stamps_to_weights(&vertices, &stamps).unwrap();
    assert_eq!(weights.len(), 2);
    assert!((weights[0] - 4.0).abs() < 0.0001 && (weights[1] - 1.0).abs() < 0.0001);
    assert!(detail_texel::detail_stamps_to_weights(&vertices, &[]).is_none());
    assert!(
        detail_texel::detail_stamps_to_weights(&vertices, &[[9.0, 9.0, 9.0, 0.2, 1.0, 0.0]])
            .is_none()
    );
}

#[test]
fn test_texel_weights_are_the_face_mean_in_log2() {
    let stamps = [
        [0.0, 0.5, 0.0, 0.2, 1.0, 0.0],
        [0.0, 0.5, 0.0, 0.2, 1.0, 1.0],
    ];
    let vertices = [[0.0, 0.5, 0.0], [5.0; 3], [6.0; 3], [7.0; 3]];
    let weights =
        detail_texel::texel_face_weights(&vertices, &[[0, 1, 2], [1, 2, 3]], &stamps).unwrap();
    assert_eq!(weights.len(), 2);
    assert!((weights[0] - 2.0f32.powf(2.0 / 3.0)).abs() < 1e-5);
    assert!((weights[1] - 1.0).abs() < 1e-5);
}

#[test]
fn test_surface_wiggle_round_trip_and_transfer() {
    let mesh = box_mesh([0.0; 3], [1.0; 3]);
    let bytes = glb_io::save_glb(&mesh).unwrap();
    let surface = glb_patch::read_surface(&bytes).unwrap();
    assert_eq!(surface.positions, mesh.positions);
    assert_eq!(
        surface
            .faces
            .iter()
            .flatten()
            .map(|&i| i as u32)
            .collect::<Vec<_>>(),
        BOX_FACES
    );
    assert!(surface.wiggle.is_none());
    let weights: Vec<[f32; 3]> = (0..8)
        .map(|i| std::array::from_fn(|j| ((i * 3 + j) as f64 / 23.0) as f32))
        .collect();
    let edited = glb_patch::apply_glb_edits(&bytes, None, None, Some(&weights)).unwrap();
    assert_eq!(
        glb_patch::read_surface(&edited).unwrap().wiggle.as_ref(),
        Some(&weights)
    );
    let targets = [7, 0, 3].map(|i| mesh.positions[i].map(|x| x + 0.01));
    assert_eq!(
        paint_layer::transfer_wiggle(&mesh.positions, &weights, &targets),
        [weights[7], weights[0], weights[3]]
    );
    assert_eq!(
        paint_layer::transfer_wiggle(&[], &[], &targets),
        [[0.0; 3]; 3]
    );
    let moved: Vec<_> = mesh.positions.iter().map(|p| p.map(|v| v * 2.0)).collect();
    let moved = glb_patch::apply_glb_edits(&edited, None, Some(&moved), None).unwrap();
    let surface = glb_patch::read_surface(&moved).unwrap();
    assert_eq!(
        surface.positions,
        mesh.positions
            .iter()
            .map(|p| p.map(|v| v * 2.0))
            .collect::<Vec<_>>()
    );
    assert_eq!(surface.wiggle, Some(weights));
}

fn strip(first: i32, last: i32, positions: &mut Vec<[f32; 3]>, faces: &mut Vec<[usize; 3]>) {
    let offset = positions.len();
    for x in first..=last {
        positions.extend([[x as f32 / 100.0, 0.0, 0.0], [x as f32 / 100.0, 0.1, 0.0]]);
    }
    for i in 0..(last - first) as usize {
        let j = offset + i * 2;
        faces.extend([[j, j + 2, j + 1], [j + 1, j + 2, j + 3]]);
    }
}

#[test]
fn test_cut_is_separated() {
    let cut = serde_json::from_value(json!({"eye":[0.0,0.05,1.0], "r0":[0.0,-0.2,-1.0],
        "r1":[0.0,0.2,-1.0], "dmin":0.5, "dmax":1.5, "gap":0.01}))
    .unwrap();
    let (mut positions, mut faces) = (vec![], vec![]);
    strip(-50, 50, &mut positions, &mut faces);
    assert!(!knife3d::cut_is_separated(&positions, &faces, &cut));
    positions.clear();
    faces.clear();
    strip(-50, -3, &mut positions, &mut faces);
    strip(3, 50, &mut positions, &mut faces);
    assert!(knife3d::cut_is_separated(&positions, &faces, &cut));
}

fn root(parent: &mut [usize], mut vertex: usize) -> usize {
    while parent[vertex] != vertex {
        parent[vertex] = parent[parent[vertex]];
        vertex = parent[vertex];
    }
    vertex
}

fn check_carve(mesh: &glb_io::MeshData, cases: &[(knife3d::KnifeCut, usize, usize)]) -> Vec<usize> {
    let (grid, bounds, alignment, _) =
        outfit_ops::mesh_to_sdf_grid(&mesh.positions, &mesh.indices, 64, 0.0).unwrap();
    let alignment: [f64; 16] = alignment.try_into().unwrap();
    cases
        .iter()
        .map(|(cut, raw_count, parts)| {
            let raw = knife3d::cuts_to_raw(std::slice::from_ref(cut), &alignment).unwrap();
            assert_eq!(raw.len(), *raw_count);
            let (bytes, count) =
                outfit_ops::carve_sdf_grid_and_extract(&grid, 64, bounds, &raw).unwrap();
            assert!(count > 0);
            let aligned = glb_patch::transform_glb_bytes(&bytes, &alignment).unwrap();
            let surface = glb_patch::read_surface(&aligned).unwrap();
            let mut parent: Vec<_> = (0..surface.positions.len()).collect();
            for &[a, b, c] in &surface.faces {
                let ra = root(&mut parent, a);
                let rb = root(&mut parent, b);
                let rc = root(&mut parent, c);
                parent[rb] = ra;
                parent[rc] = ra;
            }
            let roots: std::collections::BTreeSet<_> = surface
                .faces
                .iter()
                .flatten()
                .map(|&i| root(&mut parent, i))
                .collect();
            assert_eq!(roots.len(), *parts);
            assert!(knife3d::cut_is_separated(
                &surface.positions,
                &surface.faces,
                cut
            ));
            count
        })
        .collect()
}

#[test]
fn test_kernel_box_separate_and_carve() {
    let mesh = box_mesh([-0.5, 0.1, -0.3], [0.5, 0.9, 0.3]);
    let door = serde_json::from_value(json!({"kind":"box", "mode":"separate",
        "center":[0.0,0.4,0.2], "half":[0.18,0.22,0.25], "gap":0.04}))
    .unwrap();
    let recess = serde_json::from_value(json!({"kind":"box", "mode":"carve",
        "center":[0.0,0.4,0.22], "half":[0.18,0.22,0.18]}))
    .unwrap();
    let counts = check_carve(&mesh, &[(door, 1, 2), (recess, 1, 1)]);
    assert!(counts[1] > counts[0]);
}

#[test]
fn test_kernel_cylinder_separate_with_mirror_x_extracts_both_wheels() {
    let mesh = box_mesh([-0.6, 0.2, -0.4], [0.6, 0.8, 0.4]);
    let wheel = serde_json::from_value(json!({"kind":"cylinder", "mode":"separate",
        "center":[0.46,0.45,0.0], "axis":[1.0,0.0,0.0], "radius":0.18, "half_height":0.22,
        "gap":0.045, "mirror_x":true}))
    .unwrap();
    check_carve(&mesh, &[(wheel, 2, 3)]);
}

fn expression_view(size: u32, seed: f32) -> RgbImage {
    RgbImage::from_fn(size, size, |x, y| {
        let x = x as f32 / size as f32;
        let y = y as f32 / size as f32;
        Rgb([
            (60.0 + 120.0 * x) as u8,
            (80.0 + 100.0 * y) as u8,
            (90.0 + 30.0 * (x + y) + 40.0 * seed) as u8,
        ])
    })
}

#[test]
fn test_project_of_the_init_itself_changes_nothing() {
    let quads = [
        [
            [-0.5, 0.0, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 1.0, 0.5],
            [-0.5, 1.0, 0.5],
        ],
        [
            [0.5, 0.0, -0.5],
            [-0.5, 0.0, -0.5],
            [-0.5, 1.0, -0.5],
            [0.5, 1.0, -0.5],
        ],
        [
            [0.5, 0.0, 0.5],
            [0.5, 0.0, -0.5],
            [0.5, 1.0, -0.5],
            [0.5, 1.0, 0.5],
        ],
        [
            [-0.5, 0.0, -0.5],
            [-0.5, 0.0, 0.5],
            [-0.5, 1.0, 0.5],
            [-0.5, 1.0, -0.5],
        ],
        [
            [-0.5, 1.0, 0.5],
            [0.5, 1.0, 0.5],
            [0.5, 1.0, -0.5],
            [-0.5, 1.0, -0.5],
        ],
        [
            [-0.5, 0.0, -0.5],
            [0.5, 0.0, -0.5],
            [0.5, 0.0, 0.5],
            [-0.5, 0.0, 0.5],
        ],
    ];
    let mut mesh = glb_io::MeshData {
        positions: vec![],
        normals: vec![],
        uvs: vec![],
        indices: vec![],
        texture_png: None,
        alpha_cutout: false,
    };
    for (i, quad) in quads.into_iter().enumerate() {
        let u = (i % 2) as f64 * 0.5;
        let v = (i / 2) as f64 / 3.0;
        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            mesh.uvs.push([
                (u + 0.02 + x * 0.46) as f32,
                (v + 0.02 + (1.0 - y) * (1.0 / 3.0 - 0.04)) as f32,
            ]);
        }
        mesh.positions.extend(quad);
        mesh.indices
            .extend([0, 1, 2, 0, 2, 3].map(|vertex| vertex + 4 * i as u32));
    }
    let views = [expression_view(128, 0.0), expression_view(128, 1.0)];
    let frame = expressions::expression_frame(&mesh.positions, None);
    let front = expressions::expression_front(&mesh, frame, 128).unwrap();
    let mut mask = [0.0f32; 32 * 32];
    for row in mask.chunks_exact_mut(32).take(32 / 3) {
        row[..16].fill(1.0);
    }
    let prep = expressions::expression_prepare(&front, &views[0], &mask, 32, 32).unwrap();
    let angles = expressions::expression_angles(None);
    let projection = expressions::expression_project(
        &front,
        &mesh,
        &views,
        &angles,
        false,
        32,
        &prep.init,
        &prep.init,
        &prep.noise_mask,
        prep.gen_size,
        prep.bx,
    )
    .unwrap();
    assert_eq!(projection.delta.len(), 32 * 32 * 3);
    assert_eq!(projection.region.len(), 32 * 32);
    assert!(projection.region.iter().any(|&value| value));
    let side = (prep.bx[2] - prep.bx[0]) as u32;
    assert_eq!(projection.crop_after.dimensions(), (side, side));
    let peak = projection
        .delta
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f32::max);
    assert!(peak < 3.0, "resampling delta {peak}");
    let (entry, count) =
        expressions::delta_npz_bytes(32, &projection.delta, &projection.region).unwrap();
    let entry = expressions::parse_delta_npz(entry).unwrap();
    assert_eq!(entry.size, 32);
    assert_eq!(entry.val.len(), count);
}

#[test]
fn test_unique_colors_in_first_seen_order() {
    let pixels = [9, 9, 9, 1, 2, 3, 9, 9, 9, 4, 5, 6];
    let image = RgbImage::from_raw(2, 2, pixels.to_vec()).unwrap();
    assert_eq!(
        expressions::unique_colors_capped(&image, 256).unwrap(),
        [[9, 9, 9], [1, 2, 3], [4, 5, 6]]
    );
    assert!(expressions::unique_colors_capped(&image, 2).is_none());
}

#[test]
fn test_build_patch_marks_only_moved_texels() {
    let base = RgbImage::from_pixel(8, 8, Rgb([50; 3]));
    let mut variant = base.clone();
    for (x, y) in [(2, 2), (2, 3), (3, 2), (3, 3)] {
        variant.put_pixel(x, y, Rgb([200; 3]));
    }
    variant.put_pixel(6, 6, Rgb([51; 3]));
    let final_base = RgbImage::from_pixel(4, 4, Rgb([50; 3]));
    let patch = |img, guard| {
        expressions::build_patch(&base, img, &final_base, "box", None, "none", 0.0, guard)
    };
    let moved = patch(&variant, None);
    assert_eq!(moved.dimensions(), (4, 4));
    assert_eq!(
        moved
            .enumerate_pixels()
            .filter_map(|(x, y, p)| (p[3] == 255).then_some((x, y)))
            .collect::<Vec<_>>(),
        [(1, 1)]
    );
    assert_eq!(moved.get_pixel(1, 1).0, [200, 200, 200, 255]);
    let guard = [[0; 3], [190; 3]];
    assert_eq!(
        patch(&variant, Some(&guard)).get_pixel(1, 1).0,
        [190, 190, 190, 255]
    );
    assert!(patch(&base, None).pixels().all(|p| p[3] == 0));
}

#[test]
fn test_touch_ups_without_a_paint_layer_keep_the_atlas() {
    let atlas = expression_view(16, 0.0);
    let rgba = DynamicImage::ImageRgb8(atlas.clone()).to_rgba8();
    assert_eq!(
        expressions::with_touch_ups_bytes(None, None, DynamicImage::ImageRgb8(atlas.clone()))
            .to_rgb8(),
        atlas
    );
    let result =
        expressions::with_touch_ups_bytes(None, None, DynamicImage::ImageRgba8(rgba.clone()));
    assert_eq!(result.color(), image::ColorType::Rgba8);
    assert_eq!(result.to_rgba8(), rgba);
}

fn textured_quad() -> Vec<u8> {
    let texture = RgbaImage::from_pixel(4, 4, Rgba([220, 80, 40, 255]));
    glb_io::save_glb(&glb_io::MeshData {
        positions: vec![
            [-0.5, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [-0.5, 1.0, 0.0],
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
        normals: vec![],
        uvs: vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        texture_png: Some(pixel_post::encode_rgba_png(&texture).unwrap()),
        alpha_cutout: false,
    })
    .unwrap()
}

#[test]
fn test_render_views_contact_sheet_fit_and_encode() {
    let mesh = textured_quad();
    let rendered = preview3d::render_views(
        &mesh,
        &["front", "3/4"],
        128,
        "texture",
        true,
        None,
        0.0,
        1,
        None,
    )
    .unwrap();
    assert!(rendered.textured && rendered.faces == 2);
    assert!(rendered.clip.is_none() && rendered.clips.is_empty());
    assert_eq!(rendered.tiles.len(), 2);
    let (name, image) = &rendered.tiles[0];
    assert_eq!(name, "front");
    assert_eq!(image.dimensions(), (128, 128));
    assert!(image.get_pixel(64, 64)[0] > 150 && image.get_pixel(64, 64)[2] < 80);
    let blue = RgbImage::from_pixel(4, 4, Rgb([30, 80, 230]));
    let override_view = preview3d::render_views(
        &mesh,
        &["front"],
        64,
        "texture",
        false,
        None,
        0.0,
        1,
        Some(&blue),
    )
    .unwrap();
    assert!(override_view.tiles[0].1.get_pixel(32, 32)[2] > 150);
    let rgba = DynamicImage::ImageRgba8(RgbaImage::from_pixel(8, 16, Rgba([10, 200, 30, 255])));
    let fitted = preview3d::fit_image(&rgba, 128);
    assert_eq!(fitted.dimensions(), (128, 128));
    let mut tiles = vec![("concept".into(), fitted)];
    tiles.extend(rendered.tiles);
    let sheet = preview3d::contact_sheet(&tiles, "hero · default", 3).unwrap();
    assert!(sheet.width() > 256);
    assert!(preview3d::encode_png_rgb(&sheet)
        .unwrap()
        .starts_with(b"\x89PNG\r\n\x1a\n"));
}

#[test]
fn test_preview_unknown_parameters_and_bad_views() {
    let mesh = textured_quad();
    let error = preview3d::render_views(
        &mesh,
        &["upside_down"],
        128,
        "texture",
        false,
        None,
        0.0,
        1,
        None,
    )
    .err()
    .expect("unknown view should fail");
    assert!(error.contains("Unknown view"), "{error}");
}

#[test]
fn test_ramps_strip_matches_rust() {
    use polysprite_kernels::palette_tuner::ramps_strip;
    let input = json!([
        {"name":"n".repeat(50), "colors":["#FF0000", " #00ff00 ", "#ff0000", "bad", 3], "anchors":["#ff0001", null]},
        {"name":"empty", "colors":["#ff0000"]}, "junk", {"colors":"x"},
        {"colors":["#0000ff"], "anchors":["#0000FF"]}
    ]);
    let (colors, metadata, anchors) = ramps_strip(input.as_array().unwrap());
    assert_eq!(colors, [[255, 0, 0], [0, 255, 0], [0, 0, 255]]);
    assert_eq!(
        json!(metadata),
        json!([
            {"name":"n".repeat(40), "colors":["#ff0000", "#00ff00"]},
            {"name":"", "colors":["#0000ff"]}
        ])
    );
    assert_eq!(json!(anchors), json!({"#ff0000":"#ff0001"}));
}

fn blue_figure() -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(64, 64, |x, y| {
        if (16..48).contains(&x) && (16..48).contains(&y) {
            Rgb([40, 80, 200])
        } else {
            Rgb([245; 3])
        }
    }))
}

#[test]
fn test_load_palette_rgb() {
    use std::path::Path;
    let image = blue_figure();
    let load = |mode, preset| {
        pixel_post::load_palette_rgb(mode, preset, 2, &image, false, None, Path::new(""))
    };
    assert!(load("none", "").is_none());
    assert_eq!(
        load("preset", "pico-8").unwrap(),
        [
            [0, 0, 0],
            [29, 43, 83],
            [126, 37, 83],
            [0, 135, 81],
            [171, 82, 54],
            [95, 87, 79],
            [194, 195, 199],
            [255, 241, 232],
            [255, 0, 77],
            [255, 163, 0],
            [255, 236, 39],
            [0, 228, 54],
            [41, 173, 255],
            [131, 118, 156],
            [255, 119, 168],
            [255, 204, 170],
        ]
    );
    assert_eq!(
        load("preset", "nope.png").unwrap(),
        pixel_post::extract_palette_kmeans(&image, 2, false)
    );
}

#[test]
fn test_ramps_and_anchors() {
    use polysprite_kernels::palette_tuner::{palette_ramps, ramps_strip};
    let raw = json!([
        {"name":"Skin","colors":["#442222","#cc8877","#ffddcc"],"anchors":["#442222","#bb7766","#ffddcc"]},
        {"name":"Hair","colors":["#112244","#3355aa","#cc8877"]}
    ]);
    let (colors, meta, anchors) = ramps_strip(raw.as_array().unwrap());
    assert_eq!(colors.len(), 5);
    assert_eq!(anchors["#cc8877"], "#bb7766");
    let anchors = [
        [68, 34, 34],
        [187, 119, 102],
        [255, 221, 204],
        [17, 34, 68],
        [51, 85, 170],
    ];
    let (ramps, authored) = palette_ramps(&colors, Some(&json!(meta).to_string()), Some(&anchors));
    assert!(authored);
    assert_eq!(ramps.len(), 2);
    assert_eq!(
        (&ramps[0]["name"], &ramps[0]["anchors"][1]),
        (&json!("Skin"), &json!("#bb7766"))
    );
    assert_eq!(ramps[1]["name"], "Hair");
    assert_eq!(ramps[1]["colors"], json!(["#112244", "#3355aa"]));
    assert_eq!(ramps[1]["anchors"], json!(["#112244", "#3355aa"]));
    let (auto, authored) = palette_ramps(&[[0, 0, 0], [128, 0, 0], [255, 0, 0]], None, None);
    assert!(!authored);
    assert_eq!(
        auto.iter()
            .map(|r| r["name"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["Neutrals", "Red"]
    );
}

#[test]
fn test_tune_atlas_identity_and_edits() {
    use polysprite_kernels::palette_tuner::{
        label_png_rgba, merge_ramps, set_ramp, split_ramp, tune_atlas,
    };
    let seeds = [
        [20, 20, 24],
        [180, 40, 40],
        [240, 140, 130],
        [40, 90, 200],
        [130, 180, 245],
    ];
    let atlas = RgbImage::from_fn(16, 16, |x, y| Rgb(seeds[((x / 4 + y / 4) % 5) as usize]));
    let recipe = json!({"enabled":true});
    let run = |recipe, labels| {
        tune_atlas(
            &atlas, &seeds, recipe, None, "none", 0.1, 1, "", labels, None, None,
        )
        .unwrap()
    };
    let result = run(&recipe, true);
    assert_eq!(result.info["identity"], true);
    assert_eq!(result.image, atlas);
    let labels: Vec<i16> = result.labels.unwrap();
    assert_eq!(labels.len(), 16 * 16);
    let image = label_png_rgba(16, 16, &labels);
    assert_eq!(image.dimensions(), (16, 16));
    assert!(image
        .pixels()
        .zip(labels)
        .all(|(pixel, label)| pixel[0] as i16 == label + 1 && pixel[3] == 255));
    let ramps = result.info["ramps"].as_array().unwrap();
    let ids = [
        ramps[0]["id"].as_str().unwrap().to_owned(),
        ramps[1]["id"].as_str().unwrap().to_owned(),
    ];
    let merged = merge_ramps(&recipe, &result.info, &ids).unwrap();
    let reduced = run(&merged, false);
    let reduced_ramps = reduced.info["ramps"].as_array().unwrap();
    assert_eq!(reduced_ramps.len(), ramps.len() - 1);
    assert!(reduced.labels.is_none());
    let big = reduced_ramps
        .iter()
        .find(|row| row["seeds"].as_array().unwrap().len() >= 2)
        .unwrap();
    let split = split_ramp(&merged, &reduced.info, big["id"].as_str().unwrap(), "auto").unwrap();
    assert_eq!(
        run(&split, false).info["ramps"].as_array().unwrap().len(),
        ramps.len()
    );
    assert!(
        set_ramp(&recipe, &result.info, &ids[0], &json!({"levels":2}))
            .unwrap()
            .is_object()
    );
    assert!(merge_ramps(
        &recipe,
        &result.info,
        &["no-such-ramp".into(), "nor-this".into()]
    )
    .is_err());
}

#[test]
fn test_process_concept() {
    let raw = blue_figure();
    let run = |cut: Option<&RgbaImage>, cfg: &serde_json::Value, palette: Option<&[[u8; 3]]>| {
        pixel_post::process_concept_pure(&raw, cut, cfg, false, false, palette, None, false)
    };
    let off = run(None, &json!({"enabled":false}), None);
    assert_eq!(off.color(), image::ColorType::Rgb8);
    assert_eq!(off, raw);
    let cut = polysprite_kernels::bg_remover::remove_bg_if_opaque(&raw);
    let result = run(
        Some(&cut),
        &json!({"outline":"none","palette_mode":"none"}),
        None,
    )
    .to_rgba8();
    assert_eq!(result.dimensions(), (16, 16));
    assert_eq!(result.get_pixel(0, 0)[3], 0);
    assert_eq!(result.get_pixel(8, 8).0, [40, 80, 200, 255]);
    let palette = [[0, 0, 0], [255, 255, 255], [200, 0, 0]];
    let flat = run(None, &json!({"grid_mode":"none"}), Some(&palette));
    assert_eq!(flat.color(), image::ColorType::Rgb8);
    assert_eq!(flat.to_rgb8().dimensions(), (64, 64));
    assert!(flat.to_rgb8().pixels().all(|p| palette.contains(&p.0)));
}

#[test]
fn test_decimate_and_unwrap_take_weights() {
    use polysprite_kernels::{mesh_ops, uv_unwrap};
    let mut mesh = box_mesh([0.0; 3], [1.0; 3]);
    mesh.positions.clear();
    mesh.indices.clear();
    for at in 0..48 {
        let phi = at as f64 * std::f64::consts::TAU / 48.0;
        for row in 0..24 {
            let t = 0.01 + row as f64 * (std::f64::consts::PI - 0.02) / 23.0;
            mesh.positions.push([
                (t.sin() * phi.cos()) as f32,
                t.cos() as f32,
                (t.sin() * phi.sin()) as f32,
            ]);
        }
        for row in 0..23 {
            let first = at * 24 + row;
            let next = ((at + 1) % 48) * 24 + row;
            mesh.indices
                .extend([first, next, next + 1, first, next + 1, first + 1]);
        }
    }
    let plain = mesh_ops::decimate_qem(&mesh, 300, None, 0.0);
    let ones = vec![1.0; mesh.positions.len()];
    let same = mesh_ops::decimate_qem(&mesh, 300, Some(&ones), 0.0);
    assert_eq!(same.positions, plain.positions);
    let stamps = [[0.0, 1.0, 0.0, 0.6, 2.0, 0.0]];
    let weights = detail_texel::detail_stamps_to_weights(&mesh.positions, &stamps).unwrap();
    let selected = mesh_ops::decimate_qem(&mesh, 300, Some(&weights), 0.0);
    let top = |output: &glb_io::MeshData| output.positions.iter().filter(|v| v[1] > 0.6).count();
    assert!(top(&selected) > top(&plain));
    let weights = vec![1.0; plain.indices.len() / 3];
    let (unweighted, _) = uv_unwrap::unwrap_mesh_uvs_weighted(&plain, "axis", None, &[]).unwrap();
    let (weighted, _) =
        uv_unwrap::unwrap_mesh_uvs_weighted(&plain, "axis", Some(&weights), &[]).unwrap();
    assert_eq!(unweighted.uvs, weighted.uvs);
}

#[test]
fn test_save_glb_leaves_out_zero_uvs() {
    let mut mesh = box_mesh([0.0; 3], [1.0; 3]);
    mesh.positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    mesh.indices = vec![0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2];
    let no_uvs = glb_io::save_glb(&mesh).unwrap();
    let doc = glb_patch::GlbDoc::from_bytes(&no_uvs).unwrap();
    assert!(doc.gltf["meshes"][0]["primitives"][0]["attributes"]
        .get("TEXCOORD_0")
        .is_none());
    let fixture = include_bytes!("../../../../tests/fixtures/kernels_texture/lp.glb");
    let rewritten = glb_io::save_glb(&glb_io::read_glb_bytes(fixture).unwrap()).unwrap();
    assert!(rewritten.as_slice() == fixture, "Native GLB round trip changed canonical bytes");
}

fn check_raster(surface: &glb_patch::GlbSurface, w: usize, h: usize) -> usize {
    let raster = paint_layer::rasterize_texels(surface, w, h);
    assert_eq!((raster.w, raster.h), (w, h));
    let mut reference = vec![[0.0f32; 3]; w * h];
    let mut coverage = vec![false; w * h];
    for face in &surface.faces {
        if face.iter().any(|&i| i >= surface.positions.len()) {
            continue;
        }
        let [[x0, y0], [x1, y1], [x2, y2]] = face.map(|i| {
            let [u, v] = surface.uvs[i];
            [u as f64 * w as f64 - 0.5, v as f64 * h as f64 - 0.5]
        });
        let den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if !den.is_finite() || den.abs() < 1e-12 {
            continue;
        }
        let start_x = x0.min(x1).min(x2).ceil().max(0.0) as usize;
        let end_x = (x0.max(x1).max(x2).floor() as isize).min(w as isize - 1);
        let start_y = y0.min(y1).min(y2).ceil().max(0.0) as usize;
        let end_y = (y0.max(y1).max(y2).floor() as isize).min(h as isize - 1);
        if end_x < start_x as isize || end_y < start_y as isize {
            continue;
        }
        let inverse = den.recip();
        for y in start_y..=end_y as usize {
            for x in start_x..=end_x as usize {
                let dx = x as f64 - x2;
                let dy = y as f64 - y2;
                let a = ((y1 - y2) * dx + (x2 - x1) * dy) * inverse;
                let b = ((y2 - y0) * dx + (x0 - x2) * dy) * inverse;
                let c = 1.0 - a - b;
                if a >= -1e-6 && b >= -1e-6 && c >= -1e-6 {
                    let [u, v, t] = face.map(|i| surface.positions[i]);
                    let i = y * w + x;
                    reference[i] = std::array::from_fn(|axis| {
                        a as f32 * u[axis] + b as f32 * v[axis] + c as f32 * t[axis]
                    });
                    coverage[i] = true;
                }
            }
        }
    }
    assert_eq!(raster.valid, coverage);
    assert_eq!(raster.pos.len(), w * h);
    let scale = surface
        .positions
        .iter()
        .flatten()
        .map(|p| p.abs())
        .fold(1e-30, f32::max);
    for ((actual, expected), valid) in raster.pos.iter().zip(reference).zip(coverage) {
        if valid {
            assert!(actual
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() <= 4e-7 * scale));
        } else {
            assert_eq!(*actual, [0.0; 3]);
        }
    }
    raster.valid.iter().filter(|&&valid| valid).count()
}

#[test]
fn test_rasterize_texels_matches_the_numpy_raster_on_random_meshes() {
    #[derive(serde::Deserialize)]
    struct Case {
        positions: Vec<[f32; 3]>,
        uvs: Vec<[Option<f32>; 2]>,
        faces: Vec<[usize; 3]>,
        size: [usize; 2],
    }
    // The 40 draws from NumPy default_rng(7), including NaNs and out-of-range/degenerate faces.
    let fixtures =
        include_str!("../../../../tests/fixtures/kernels_texture/f2b_raster_inputs.json");
    let cases: Vec<Case> = serde_json::from_str(fixtures).unwrap();
    assert_eq!(cases.len(), 40);
    for Case {
        positions,
        uvs,
        faces,
        size: [w, h],
    } in cases
    {
        let uvs = uvs
            .into_iter()
            .map(|r| r.map(|x| x.unwrap_or(f32::NAN)))
            .collect();
        check_raster(
            &glb_patch::GlbSurface {
                positions,
                uvs,
                faces,
                wiggle: None,
            },
            w,
            h,
        );
    }
}

#[test]
fn test_rasterize_texels_matches_the_numpy_raster_on_a_low_poly_mesh() {
    let fixture = include_bytes!("../../../../tests/fixtures/kernels_texture/lp.glb");
    let mut surface = glb_patch::read_surface(fixture).unwrap();
    for (w, h) in [(64, 64), (256, 256), (512, 384), (1024, 1024)] {
        assert!(check_raster(&surface, w, h) as f64 > 0.1 * (w * h) as f64);
    }
    surface.faces = surface.faces.into_iter().step_by(3).collect();
    check_raster(&surface, 200, 200);
}

#[test]
fn test_rasterize_texels_refuses_bad_input() {
    let mut surface = glb_patch::GlbSurface {
        positions: vec![[0.0; 3]; 3],
        uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        faces: vec![],
        wiggle: None,
    };
    let empty = paint_layer::rasterize_texels(&surface, 4, 4);
    assert_eq!(empty.pos.len(), 16);
    assert!(!empty.valid.iter().any(|&valid| valid));
    surface.faces.push([0, 1, 2]);
    assert!(paint_layer::rasterize_texels(&surface, 0, 0).pos.is_empty());
}

#[cfg(windows)]
#[test]
fn test_atomic_write_creates_the_folder_and_cleans_up_on_failure() {
    use polysprite_kernels::fsio::{atomic_write_bytes, atomic_write_json};
    use std::fs::{self, OpenOptions};
    use std::os::windows::fs::OpenOptionsExt;
    let root = std::env::temp_dir().join(format!("ps-f2b-palette-{}", std::process::id()));
    let target = root.join("a/b/x.json");
    atomic_write_json(&target, &json!({"ü": 1})).unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&fs::read(&target).unwrap()).unwrap(),
        json!({"ü": 1})
    );
    let lock = OpenOptions::new()
        .read(true)
        .share_mode(0)
        .open(&target)
        .unwrap();
    assert!(atomic_write_bytes(&target, b"new").is_err());
    drop(lock);
    assert!(fs::read_to_string(&target).unwrap().starts_with('{'));
    let files: Vec<_> = fs::read_dir(target.parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(files, ["x.json"]);
    fs::remove_file(&target).unwrap();
    fs::remove_dir(target.parent().unwrap()).unwrap();
    fs::remove_dir(root.join("a")).unwrap();
    fs::remove_dir(root).unwrap();
}
