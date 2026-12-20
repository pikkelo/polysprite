//! Pure-Rust multi-view layout renderer (the `MeshRender` frustum)
//! and 2048px multi-view UV texture baker with projection guards,
//! view-palette fitting, symmetry fill (`symfill`), head-on geodesic flat fill, Voronoi
//! UV gutter bleed, and `bake_seen.png` hidden-area mask output.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::io::Cursor;
use std::path::Path;

use image::{
    imageops::{self, FilterType},
    DynamicImage, GrayImage, ImageFormat, Luma, Rgb, RgbImage, Rgba, RgbaImage,
};
use serde::{Deserialize, Serialize};

use crate::bake::{fast_bake_merge, interpolate, render_view_fused, splat2d};
use crate::raster::rasterize;

use super::glb_io::{read_glb_bytes, read_glb_file, write_baked_glb, MeshData};
use super::mesh_ops::compute_smooth_normals;
use super::symfill;

/// Canonical 6 orthographic views: Front, Right, Back, Left, Top, Under `(elev_deg, azim_deg)`.
/// Matches `PipelineManager.camera_elevs` / `camera_azims`.
pub const DEFAULT_6_VIEWS: &[(f32, f32)] = &[
    (0.0, 0.0),
    (0.0, 90.0),
    (0.0, 180.0),
    (0.0, 270.0),
    (90.0, 0.0),
    (-90.0, 180.0),
];

/// Canonical per-view merge weights matching `PipelineManager.view_weights`.
pub const CANONICAL_6_WEIGHTS: &[f32] = &[1.0, 0.20, 0.70, 0.20, 0.08, 0.08];

const MESH_RENDER_SCALE_FACTOR: f32 = 1.15;
const MESH_RENDER_CAMERA_DIST: f32 = 1.45;
const MESH_RENDER_ORTHO_SCALE: f32 = 1.2;

pub const BAKE_SEEN_GUTTER: u8 = 0;
pub const BAKE_SEEN_UNSEEN: u8 = 128;
pub const BAKE_SEEN_MIRRORED: u8 = 192;
pub const BAKE_SEEN_SEEN: u8 = 255;

/// Normalization frame saved from layout rendering (in `MeshRender`'s swizzled coordinates
/// `(-x, z, -y)`) so low-poly baking uses the exact same projection frame as high-poly layouts.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct LayoutFrame {
    pub center: [f32; 3],
    pub scale: f32,
}

/// Typed `views/cameras.json` payload saved when views are painted (`elev, azim` pairs + optional frame).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SavedCameras {
    pub views: Vec<[f32; 2]>,
    pub frame: Option<LayoutFrame>,
}

/// Complete multi-view layout render outputs (object-space normals, world positions, depths).
pub struct LayoutRenderResult {
    pub normals: Vec<RgbImage>,
    pub positions: Vec<RgbImage>,
    pub depths: Vec<GrayImage>,
    pub frame: LayoutFrame,
    pub camera_info: Vec<i32>,
}

/// How the bake fills texels no view saw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FillMode {
    /// Nearest head-on colour along the surface, snapped to a UV-space guide and majority-filtered.
    Flat,
    /// Materials grown by surface diffusion, each shaded by a smooth fill of its own boundary colours.
    Harmonic,
}

/// Full configuration for multi-view baking matching `PipelineManager.bake_texture`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct BakeConfig {
    pub tex_res: usize,
    pub bake_size: usize,
    pub feather_deg: f32,
    pub angle_deg: f32,
    pub cos_exp: f32,
    pub pole_weight: f32,
    pub bg_guard: bool,
    pub edge_trust: bool,
    pub edge_band: f32,
    pub edge_floor: f32,
    /// Clean paint that leaked across occlusion edges in each view before projecting (`clean_view_leaks`).
    pub leak_fix: bool,
    pub fill_headon: bool,
    /// How unseen texels are filled (`"flat"` or `"harmonic"`).
    pub fill_mode: FillMode,
    pub fill_headon_cos: f32,
    pub symfill: bool,
    pub gap_fill: bool,
    pub flat_fill: bool,
    pub flat_fill_merge: bool,
    pub fill_guide: bool,
    pub refine_guard: bool,
    /// `"blend"` (feathered) or `"nearest"` (hard seams).
    pub seam_mode: String,
    pub snap_views: bool,
    /// Optional explicit view palette (`preset` / `concept` / `tpose`).
    pub view_palette: Option<Vec<[u8; 3]>>,
    /// If `> 0` and `view_palette` is `None`, fit one deterministic K-means palette across views.
    pub view_palette_auto: usize,
    /// If `> 0` and `view_palette` is `Some`, add `extra` Lab shades from views (`auto_source = "mix"`).
    pub view_palette_extra: usize,
    /// Optional explicit layout frame from the mesh the views were painted on (e.g. `hp.glb`).
    pub layout_frame: Option<LayoutFrame>,
}

impl Default for BakeConfig {
    fn default() -> Self {
        Self {
            tex_res: 2048,
            bake_size: 2048,
            feather_deg: 12.0,
            angle_deg: 65.0,
            cos_exp: 6.0,
            pole_weight: 0.1,
            bg_guard: true,
            edge_trust: true,
            edge_band: 6.0,
            edge_floor: 0.15,
            leak_fix: false,
            fill_headon: true,
            fill_mode: FillMode::Flat,
            fill_headon_cos: 0.5,
            symfill: true,
            gap_fill: true,
            flat_fill: true,
            flat_fill_merge: true,
            fill_guide: true,
            refine_guard: true,
            seam_mode: "blend".to_string(),
            snap_views: false,
            view_palette: None,
            view_palette_auto: 0,
            view_palette_extra: 0,
            layout_frame: None,
        }
    }
}

impl BakeConfig {
    pub fn for_kind(is_prop: bool) -> Self {
        let mut cfg = Self::default();
        if is_prop {
            cfg.angle_deg = 75.0;
            cfg.pole_weight = 1.0;
        }
        cfg
    }
}

/// Output of `bake_views_full`.
pub struct BakeOutput {
    pub atlas: RgbImage,
    /// 8-bit hidden-area mask (`0=gutter, 128=unseen, 192=mirrored, 255=seen`), glTF UV top-down.
    pub bake_seen: GrayImage,
    /// Fitted or applied view palette, if view-palette mode was active.
    pub view_palette: Option<Vec<[u8; 3]>>,
}

// --- Camera Band & Extra-Camera Normalization Helpers ---

const SUPPORTED_ELEVS: &[i32] = &[-90, -20, 0, 20, 90];

pub fn quantize_elev(elev: i32) -> i32 {
    *SUPPORTED_ELEVS
        .iter()
        .min_by_key(|&&e| (e - elev).abs())
        .unwrap_or(&0)
}

/// Map `(elev, azim)` to HunyuanPaint's 44-slot camera index.
pub fn camera_info_for(elev: i32, azim: i32) -> i32 {
    let e = quantize_elev(elev);
    let (div, off) = match e {
        -90 => (3, 36),
        -20 => (1, 0),
        0 => (1, 12),
        20 => (1, 24),
        90 => (3, 40),
        _ => (1, 12),
    };
    let a = azim.rem_euclid(360);
    (((a / 30) + 9) % 12) / div + off
}

/// Build `(views, weights)` for the canonical 6 views.
pub fn build_active_views() -> (Vec<(f32, f32)>, Vec<f32>) {
    (DEFAULT_6_VIEWS.to_vec(), CANONICAL_6_WEIGHTS.to_vec())
}

// --- Exact MeshRender Coordinate & Camera Math ---

#[inline]
fn swizzle_pos(p: [f32; 3]) -> [f32; 3] {
    [-p[0], p[2], -p[1]]
}

#[inline]
fn cross3f(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3f(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3f(v: [f32; 3]) -> [f32; 3] {
    let l = dot3f(v, v).sqrt().max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

/// Exact match to `MeshRender.compute_norm_params`.
pub fn compute_layout_frame(positions: &[[f32; 3]]) -> LayoutFrame {
    if positions.is_empty() {
        return LayoutFrame {
            center: [0.0; 3],
            scale: 1.0,
        };
    }
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for &p in positions {
        let s = swizzle_pos(p);
        for a in 0..3 {
            mn[a] = mn[a].min(s[a]);
            mx[a] = mx[a].max(s[a]);
        }
    }
    let center = [
        0.5 * (mn[0] + mx[0]),
        0.5 * (mn[1] + mx[1]),
        0.5 * (mn[2] + mx[2]),
    ];
    let mut max_r2 = 0.0f32;
    for &p in positions {
        let s = swizzle_pos(p);
        let dx = s[0] - center[0];
        let dy = s[1] - center[1];
        let dz = s[2] - center[2];
        max_r2 = max_r2.max(dx * dx + dy * dy + dz * dz);
    }
    let scale = (max_r2.sqrt() * 2.0).max(1e-6);
    LayoutFrame { center, scale }
}

fn normalized_swizzled_verts(positions: &[[f32; 3]], frame: LayoutFrame) -> Vec<[f32; 3]> {
    let k = MESH_RENDER_SCALE_FACTOR / frame.scale.max(1e-8);
    positions
        .iter()
        .map(|&p| {
            let s = swizzle_pos(p);
            [
                (s[0] - frame.center[0]) * k,
                (s[1] - frame.center[1]) * k,
                (s[2] - frame.center[2]) * k,
            ]
        })
        .collect()
}

/// Exact match to `camera_utils.get_mv_matrix`.
/// Returns `(right, up, neg_lookat, cam_pos)` so `cam = [dot(v-cam_pos, right), dot(..., up), dot(..., -lookat)]`.
fn mesh_render_camera(elev_deg: f32, azim_deg: f32, dist: f32) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
    let adj_elev = if (elev_deg - 90.0).abs() < 1e-3 {
        89.9
    } else if (elev_deg + 90.0).abs() < 1e-3 {
        -89.9
    } else {
        elev_deg
    };
    let el = (-adj_elev).to_radians();
    let az = (azim_deg + 90.0).to_radians();
    let cam_pos = [
        dist * el.cos() * az.cos(),
        dist * el.cos() * az.sin(),
        dist * el.sin(),
    ];
    let lookat = norm3f([-cam_pos[0], -cam_pos[1], -cam_pos[2]]);
    let world_up = [0.0f32, 0.0, 1.0];
    let right = norm3f(cross3f(lookat, world_up));
    let up = norm3f(cross3f(right, lookat));
    let neg_lookat = [-lookat[0], -lookat[1], -lookat[2]];
    (right, up, neg_lookat, cam_pos)
}

/// Exact match to `MeshRender._compute_vertex_normals`.
fn compute_mean_vertex_normals(verts: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut acc = vec![[0.0f64; 3]; verts.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
            continue;
        }
        let a = verts[i0];
        let b = verts[i1];
        let c = verts[i2];
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = cross3f(e1, e2);
        let l = dot3f(cr, cr).sqrt().max(1e-12);
        let fnrm = [cr[0] as f64 / l as f64, cr[1] as f64 / l as f64, cr[2] as f64 / l as f64];
        for &idx in &[i0, i1, i2] {
            acc[idx][0] += fnrm[0];
            acc[idx][1] += fnrm[1];
            acc[idx][2] += fnrm[2];
        }
    }
    acc.into_iter()
        .map(|n| {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if l > 1e-12 {
                [(n[0] / l) as f32, (n[1] / l) as f32, (n[2] / l) as f32]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}

/// Like `compute_mean_vertex_normals`, welding coincident 3D vertices first so UV-seam splits
/// never create sharp normal (and view-weight) discontinuities across chart boundaries.
fn compute_welded_mean_vertex_normals(verts: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let nv = verts.len();
    if nv == 0 {
        return Vec::new();
    }
    let mut weld_map: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(nv);
    let mut v_to_w: Vec<usize> = Vec::with_capacity(nv);
    let mut acc: Vec<[f64; 3]> = Vec::new();
    for &p in verts {
        let key = (
            (p[0] as f64 * 1e5).round() as i64,
            (p[1] as f64 * 1e5).round() as i64,
            (p[2] as f64 * 1e5).round() as i64,
        );
        let wid = *weld_map.entry(key).or_insert_with(|| {
            let id = acc.len();
            acc.push([0.0; 3]);
            id
        });
        v_to_w.push(wid);
    }
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= nv || i1 >= nv || i2 >= nv {
            continue;
        }
        let a = verts[i0];
        let b = verts[i1];
        let c = verts[i2];
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = cross3f(e1, e2);
        let l = dot3f(cr, cr).sqrt().max(1e-12);
        let fnrm = [cr[0] as f64 / l as f64, cr[1] as f64 / l as f64, cr[2] as f64 / l as f64];
        for &idx in &[i0, i1, i2] {
            let w = v_to_w[idx];
            acc[w][0] += fnrm[0];
            acc[w][1] += fnrm[1];
            acc[w][2] += fnrm[2];
        }
    }
    let welded_nrm: Vec<[f32; 3]> = acc
        .into_iter()
        .map(|n| {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if l > 1e-12 {
                [(n[0] / l) as f32, (n[1] / l) as f32, (n[2] / l) as f32]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect();
    v_to_w.into_iter().map(|w| welded_nrm[w]).collect()
}

/// Project normalized swizzled vertices into `MeshRender` camera + clip space.
/// Returns `(pos_clip [nv*4], pos_cam3 [nv], depth [nv])`.
fn project_mesh_render_view(
    vtx_pos: &[[f32; 3]],
    elev_deg: f32,
    azim_deg: f32,
) -> (Vec<f32>, Vec<[f32; 3]>, Vec<f32>) {
    let (right, up, neg_lookat, cam_pos) =
        mesh_render_camera(elev_deg, azim_deg, MESH_RENDER_CAMERA_DIST);
    let ortho_xy = 2.0 / MESH_RENDER_ORTHO_SCALE;
    let near = 0.1f32;
    let far = 100.0f32;
    let pz_scale = -2.0 / (far - near);
    let pz_off = -(far + near) / (far - near);

    let nv = vtx_pos.len();
    let mut pos_clip = Vec::with_capacity(nv * 4);
    let mut pos_cam3 = Vec::with_capacity(nv);
    let mut depth = Vec::with_capacity(nv);

    for &v in vtx_pos {
        let d = [v[0] - cam_pos[0], v[1] - cam_pos[1], v[2] - cam_pos[2]];
        let cx = dot3f(d, right);
        let cy = dot3f(d, up);
        let cz = dot3f(d, neg_lookat);
        pos_cam3.push([cx, cy, cz]);
        depth.push(cz);
        pos_clip.push(cx * ortho_xy);
        pos_clip.push(cy * ortho_xy);
        pos_clip.push(cz * pz_scale + pz_off);
        pos_clip.push(1.0);
    }
    (pos_clip, pos_cam3, depth)
}

// --- Multi-View Layout Rendering (Hunyuan / MV-Paint Frustum) ---

/// Exact pure-Rust match to `PipelineManager.render_multiview_maps` + `MeshRender.render_layout_maps`.
/// Renders white-background object-space normal maps, world-position maps, and black-background depth maps.
pub fn render_mv_layouts_full(
    mesh: &MeshData,
    views: &[(f32, f32)],
    res: usize,
) -> Result<LayoutRenderResult, String> {
    let frame = compute_layout_frame(&mesh.positions);
    let vtx_pos = normalized_swizzled_verts(&mesh.positions, frame);
    let vtx_nrm = compute_mean_vertex_normals(&vtx_pos, &mesh.indices);
    let pos_idx: Vec<i32> = mesh.indices.iter().map(|&v| v as i32).collect();
    let nv = vtx_pos.len();
    let nf = mesh.indices.len() / 3;
    let hw = res * res;

    let flat_nrm: Vec<f32> = vtx_nrm.iter().flat_map(|n| n.iter().copied()).collect();
    let flat_pos_enc: Vec<f32> = vtx_pos
        .iter()
        .flat_map(|p| {
            [
                0.5 - p[0] / MESH_RENDER_SCALE_FACTOR,
                0.5 - p[1] / MESH_RENDER_SCALE_FACTOR,
                0.5 - p[2] / MESH_RENDER_SCALE_FACTOR,
            ]
        })
        .collect();

    let mut normals_out = Vec::with_capacity(views.len());
    let mut pos_out = Vec::with_capacity(views.len());
    let mut depth_out = Vec::with_capacity(views.len());
    let mut cam_info = Vec::with_capacity(views.len());

    for &(elev, azim) in views {
        let (pos_clip, _, depth_vtx) = project_mesh_render_view(&vtx_pos, elev, azim);
        let blob = render_view_fused(
            1, // layout mode
            res,
            res,
            nv,
            nf,
            0,
            &pos_clip,
            &pos_idx,
            &[],
            &flat_nrm,
            &flat_pos_enc,
            &depth_vtx,
        )?;

        let vis = &blob[..hw];
        let nrm_bytes = &blob[hw..hw + hw * 12];
        let pos_bytes = &blob[hw + hw * 12..hw + hw * 24];
        let dep_bytes = &blob[hw + hw * 24..hw + hw * 28];

        let mut d_min = f32::INFINITY;
        let mut d_max = f32::NEG_INFINITY;
        let mut any_fg = false;
        let mut dep_vals = vec![0.0f32; hw];
        for p in 0..hw {
            let d = f32::from_le_bytes(dep_bytes[p * 4..p * 4 + 4].try_into().unwrap());
            dep_vals[p] = d;
            if vis[p] > 0 {
                any_fg = true;
                d_min = d_min.min(d);
                d_max = d_max.max(d);
            }
        }
        if !any_fg {
            d_min = 0.0;
            d_max = 1.0;
        }
        let d_span = (d_max - d_min).max(1e-6);

        // White (255, 255, 255) background for normal & position maps; black (0) for depth
        let mut n_img = RgbImage::from_pixel(res as u32, res as u32, Rgb([255, 255, 255]));
        let mut p_img = RgbImage::from_pixel(res as u32, res as u32, Rgb([255, 255, 255]));
        let mut d_img = GrayImage::from_pixel(res as u32, res as u32, Luma([0]));

        for p in 0..hw {
            if vis[p] == 0 {
                continue;
            }
            let x = (p % res) as u32;
            let y = (p / res) as u32;
            let nb = p * 12;
            let nx = f32::from_le_bytes(nrm_bytes[nb..nb + 4].try_into().unwrap());
            let ny = f32::from_le_bytes(nrm_bytes[nb + 4..nb + 8].try_into().unwrap());
            let nz = f32::from_le_bytes(nrm_bytes[nb + 8..nb + 12].try_into().unwrap());
            n_img.put_pixel(
                x,
                y,
                Rgb([
                    (((nx + 1.0) * 0.5).clamp(0.0, 1.0) * 255.0) as u8,
                    (((ny + 1.0) * 0.5).clamp(0.0, 1.0) * 255.0) as u8,
                    (((nz + 1.0) * 0.5).clamp(0.0, 1.0) * 255.0) as u8,
                ]),
            );

            let px = f32::from_le_bytes(pos_bytes[nb..nb + 4].try_into().unwrap());
            let py = f32::from_le_bytes(pos_bytes[nb + 4..nb + 8].try_into().unwrap());
            let pz = f32::from_le_bytes(pos_bytes[nb + 8..nb + 12].try_into().unwrap());
            p_img.put_pixel(
                x,
                y,
                Rgb([
                    (px.clamp(0.0, 1.0) * 255.0) as u8,
                    (py.clamp(0.0, 1.0) * 255.0) as u8,
                    (pz.clamp(0.0, 1.0) * 255.0) as u8,
                ]),
            );

            let dn = ((dep_vals[p] - d_min) / d_span).clamp(0.0, 1.0);
            d_img.put_pixel(x, y, Luma([(dn * 255.0) as u8]));
        }

        normals_out.push(n_img);
        pos_out.push(p_img);
        depth_out.push(d_img);
        cam_info.push(camera_info_for(elev.round() as i32, azim.round() as i32));
    }

    Ok(LayoutRenderResult {
        normals: normals_out,
        positions: pos_out,
        depths: depth_out,
        frame,
        camera_info: cam_info,
    })
}

/// Render orthographic textured RGB views of a GLB mesh using the exact same layout frame
/// and camera projection as `render_mv_layouts_full` and `bake_views_full`.
pub fn render_mv_textured(
    glb_bytes: &[u8],
    views: &[(f32, f32)],
    res: usize,
) -> Result<(Vec<RgbImage>, LayoutFrame), String> {
    if res == 0 {
        return Err("render_mv_textured: res must be at least 1".to_string());
    }
    let mesh = read_glb_bytes(glb_bytes)?;
    let tex_png = mesh
        .texture_png
        .as_deref()
        .ok_or_else(|| "render_mv_textured: mesh has no base texture".to_string())?;
    let tex_img = image::load_from_memory(tex_png)
        .map_err(|e| format!("render_mv_textured: decode texture: {}", e))?
        .to_rgb8();
    let (tw, th) = (tex_img.width() as usize, tex_img.height() as usize);
    if tw == 0 || th == 0 {
        return Err("render_mv_textured: empty texture".to_string());
    }
    if mesh.uvs.len() != mesh.positions.len() {
        return Err("render_mv_textured: mesh has no per-vertex UVs".to_string());
    }
    let tex_raw = tex_img.as_raw();
    let frame = compute_layout_frame(&mesh.positions);
    let vtx_pos = normalized_swizzled_verts(&mesh.positions, frame);
    let pos_idx: Vec<i32> = mesh.indices.iter().map(|&v| v as i32).collect();
    let flat_uv: Vec<f32> = mesh.uvs.iter().flat_map(|u| u.iter().copied()).collect();
    let nv = vtx_pos.len();
    let nf = mesh.indices.len() / 3;
    let hw = res * res;

    let mut out = Vec::with_capacity(views.len());
    for &(elev, azim) in views {
        let (pos_clip, pos_cam3, depth_vtx) = project_mesh_render_view(&vtx_pos, elev, azim);
        let cam_nrm = compute_mean_vertex_normals(&pos_cam3, &mesh.indices);
        let flat_cam_nrm: Vec<f32> = cam_nrm.iter().flat_map(|n| n.iter().copied()).collect();
        let blob = render_view_fused(
            0,
            res,
            res,
            nv,
            nf,
            nv,
            &pos_clip,
            &pos_idx,
            &pos_idx,
            &flat_cam_nrm,
            &flat_uv,
            &depth_vtx,
        )?;
        let vis = &blob[..hw];
        let uv_bytes = &blob[hw + hw * 8..hw + hw * 16];
        let mut img = RgbImage::from_pixel(res as u32, res as u32, Rgb([255, 255, 255]));
        for p in 0..hw {
            if vis[p] == 0 {
                continue;
            }
            let u = f32::from_le_bytes(uv_bytes[p * 8..p * 8 + 4].try_into().unwrap());
            let v = f32::from_le_bytes(uv_bytes[p * 8 + 4..p * 8 + 8].try_into().unwrap());
            if !u.is_finite() || !v.is_finite() {
                continue;
            }
            let fx = u.clamp(0.0, 1.0) * (tw - 1) as f32;
            let fy = v.clamp(0.0, 1.0) * (th - 1) as f32;
            let x0 = (fx.floor() as usize).min(tw - 1);
            let y0 = (fy.floor() as usize).min(th - 1);
            let x1 = (x0 + 1).min(tw - 1);
            let y1 = (y0 + 1).min(th - 1);
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;
            let i00 = (y0 * tw + x0) * 3;
            let i10 = (y0 * tw + x1) * 3;
            let i01 = (y1 * tw + x0) * 3;
            let i11 = (y1 * tw + x1) * 3;
            let mut rgb = [0u8; 3];
            for c in 0..3 {
                let top = tex_raw[i00 + c] as f32 * (1.0 - tx) + tex_raw[i10 + c] as f32 * tx;
                let bot = tex_raw[i01 + c] as f32 * (1.0 - tx) + tex_raw[i11 + c] as f32 * tx;
                rgb[c] = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
            }
            img.put_pixel((p % res) as u32, (p / res) as u32, Rgb(rgb));
        }
        out.push(img);
    }
    Ok((out, frame))
}

// --- Fast Procedural 2D Image-Processing Primitives (Zero OpenCV Dependency) ---

/// Exact O(H*W) 2D Euclidean Distance Transform (Felzenszwalb & Huttenlocher 2012).
/// Input `is_seed[p] == true` marks distance-0 sites.
/// Returns `(dist_f32 [h*w], nearest_src_idx [h*w])`.
pub fn edt_2d(is_seed: &[bool], h: usize, w: usize) -> (Vec<f32>, Vec<usize>) {
    let hw = h * w;
    if hw == 0 {
        return (Vec::new(), Vec::new());
    }
    const INF: f32 = 1e20;

    // Pass 1: 1D EDT along each column (vertical)
    let mut g = vec![INF; hw];
    let mut gy = vec![0usize; hw];
    let mut v = vec![0usize; h.max(w)];
    let mut z = vec![0.0f32; h.max(w) + 1];
    let mut f_col = vec![0.0f32; h];

    for x in 0..w {
        let mut any = false;
        for y in 0..h {
            if is_seed[y * w + x] {
                f_col[y] = 0.0;
                any = true;
            } else {
                f_col[y] = INF;
            }
        }
        if !any {
            continue;
        }
        let mut k = 0usize;
        let mut initialized = false;
        for q in 0..h {
            let fq = f_col[q];
            if fq >= INF * 0.5 {
                continue;
            }
            if !initialized {
                v[0] = q;
                z[0] = f32::NEG_INFINITY;
                z[1] = f32::INFINITY;
                k = 0;
                initialized = true;
                continue;
            }
            loop {
                let vk = v[k];
                let fvk = f_col[vk];
                let s = ((fq + (q * q) as f32) - (fvk + (vk * vk) as f32))
                    / (2.0 * (q as f32 - vk as f32));
                if s <= z[k] {
                    if k == 0 {
                        v[0] = q;
                        z[0] = f32::NEG_INFINITY;
                        z[1] = f32::INFINITY;
                        break;
                    }
                    k -= 1;
                } else {
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = f32::INFINITY;
                    break;
                }
            }
        }
        let mut k_scan = 0usize;
        for q in 0..h {
            while z[k_scan + 1] < q as f32 {
                k_scan += 1;
            }
            let vk = v[k_scan];
            let dy = q as f32 - vk as f32;
            g[q * w + x] = dy * dy + f_col[vk];
            gy[q * w + x] = vk;
        }
    }

    // Pass 2: 1D EDT along each row (horizontal)
    let mut dist = vec![0.0f32; hw];
    let mut src_idx = vec![0usize; hw];
    for y in 0..h {
        let row = y * w;
        let mut k = 0usize;
        let mut initialized = false;
        for q in 0..w {
            let fq = g[row + q];
            if fq >= INF * 0.5 {
                continue;
            }
            if !initialized {
                v[0] = q;
                z[0] = f32::NEG_INFINITY;
                z[1] = f32::INFINITY;
                k = 0;
                initialized = true;
                continue;
            }
            loop {
                let vk = v[k];
                let fvk = g[row + vk];
                let s = ((fq + (q * q) as f32) - (fvk + (vk * vk) as f32))
                    / (2.0 * (q as f32 - vk as f32));
                if s <= z[k] {
                    if k == 0 {
                        v[0] = q;
                        z[0] = f32::NEG_INFINITY;
                        z[1] = f32::INFINITY;
                        break;
                    }
                    k -= 1;
                } else {
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = f32::INFINITY;
                    break;
                }
            }
        }
        if !initialized {
            continue;
        }
        let mut k_scan = 0usize;
        for q in 0..w {
            while z[k_scan + 1] < q as f32 {
                k_scan += 1;
            }
            let vk = v[k_scan];
            let dx = q as f32 - vk as f32;
            let d2 = (dx * dx + g[row + vk]).max(0.0);
            dist[row + q] = d2.sqrt();
            src_idx[row + q] = gy[row + vk] * w + vk;
        }
    }
    (dist, src_idx)
}

/// Unnormalized box sum over a `(2*rad + 1) x (2*rad + 1)` window with zero-padding (`BORDER_CONSTANT`).
fn box_sum_2d(src: &[f32], h: usize, w: usize, rad: usize) -> Vec<f32> {
    if h == 0 || w == 0 {
        return Vec::new();
    }
    let mut tmp = vec![0.0f32; h * w];
    let r = rad as isize;
    for y in 0..h {
        let row = y * w;
        let mut acc = 0.0f64;
        for x in 0..=rad.min(w.saturating_sub(1)) {
            acc += src[row + x] as f64;
        }
        for x in 0..w {
            tmp[row + x] = acc as f32;
            let add_x = x as isize + r + 1;
            let sub_x = x as isize - r;
            if add_x >= 0 && (add_x as usize) < w {
                acc += src[row + add_x as usize] as f64;
            }
            if sub_x >= 0 && (sub_x as usize) < w {
                acc -= src[row + sub_x as usize] as f64;
            }
        }
    }
    // Vertical pass swept row by row with one accumulator per column: the adds and subtracts
    // each column sees are in the same order as a column-by-column walk, so sums are identical.
    let mut out = vec![0.0f32; h * w];
    let mut acc = vec![0.0f64; w];
    for y in 0..=rad.min(h.saturating_sub(1)) {
        for (a, &t) in acc.iter_mut().zip(&tmp[y * w..(y + 1) * w]) {
            *a += t as f64;
        }
    }
    for y in 0..h {
        for (o, &a) in out[y * w..(y + 1) * w].iter_mut().zip(acc.iter()) {
            *o = a as f32;
        }
        let add_y = y + rad + 1;
        if add_y < h {
            for (a, &t) in acc.iter_mut().zip(&tmp[add_y * w..(add_y + 1) * w]) {
                *a += t as f64;
            }
        }
        if y >= rad {
            let sub_y = y - rad;
            for (a, &t) in acc.iter_mut().zip(&tmp[sub_y * w..(sub_y + 1) * w]) {
                *a -= t as f64;
            }
        }
    }
    out
}

/// Count of set cells in the `(2*rad + 1)` square window around each cell (zero outside the image).
fn box_count_2d(mask: &[bool], h: usize, w: usize, rad: usize) -> Vec<u32> {
    let mut tmp = vec![0u32; h * w];
    for y in 0..h {
        let row = &mask[y * w..(y + 1) * w];
        let trow = &mut tmp[y * w..(y + 1) * w];
        let mut acc = 0u32;
        for &m in row.iter().take(rad + 1) {
            acc += m as u32;
        }
        for x in 0..w {
            trow[x] = acc;
            if x + rad + 1 < w {
                acc += row[x + rad + 1] as u32;
            }
            if x >= rad {
                acc -= row[x - rad] as u32;
            }
        }
    }
    let mut out = vec![0u32; h * w];
    let mut acc = vec![0u32; w];
    for y in 0..(rad + 1).min(h) {
        for (a, &t) in acc.iter_mut().zip(&tmp[y * w..(y + 1) * w]) {
            *a += t;
        }
    }
    for y in 0..h {
        out[y * w..(y + 1) * w].copy_from_slice(&acc);
        let add_y = y + rad + 1;
        if add_y < h {
            for (a, &t) in acc.iter_mut().zip(&tmp[add_y * w..(add_y + 1) * w]) {
                *a += t;
            }
        }
        if y >= rad {
            let sub_y = y - rad;
            for (a, &t) in acc.iter_mut().zip(&tmp[sub_y * w..(sub_y + 1) * w]) {
                *a -= t;
            }
        }
    }
    out
}

/// Square `(2*rad+1)` binary erosion with zero outside border.
fn erode_bool(mask: &[bool], h: usize, w: usize, rad: usize) -> Vec<bool> {
    if rad == 0 {
        return mask.to_vec();
    }
    let full = ((2 * rad + 1) * (2 * rad + 1)) as u32;
    box_count_2d(mask, h, w, rad).into_iter().map(|c| c >= full).collect()
}

/// Square `(2*rad+1)` binary dilation with zero outside border.
fn dilate_bool(mask: &[bool], h: usize, w: usize, rad: usize) -> Vec<bool> {
    if rad == 0 {
        return mask.to_vec();
    }
    box_count_2d(mask, h, w, rad).into_iter().map(|c| c > 0).collect()
}

/// Separable square `(2*rad+1)` max filter on `f32` with `border_val` outside image.
fn dilate_f32(src: &[f32], h: usize, w: usize, rad: usize, border_val: f32) -> Vec<f32> {
    let mut tmp = vec![border_val; h * w];
    let r = rad as isize;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = (x as isize + r).min(w as isize - 1) as usize;
            let mut mx = border_val;
            for xx in x0..=x1 {
                mx = mx.max(src[row + xx]);
            }
            tmp[row + x] = mx;
        }
    }
    // Row-wise sweep: each output cell still folds its window top to bottom, starting from `border_val`.
    let mut out = vec![border_val; h * w];
    for y in 0..h {
        let y0 = (y as isize - r).max(0) as usize;
        let y1 = (y as isize + r).min(h as isize - 1) as usize;
        let orow = &mut out[y * w..(y + 1) * w];
        for yy in y0..=y1 {
            for (o, &t) in orow.iter_mut().zip(&tmp[yy * w..(yy + 1) * w]) {
                *o = o.max(t);
            }
        }
    }
    out
}

/// Separable 3x3 max filter on `u8` with zero outside border.
fn dilate_u8_3x3(src: &[u8], h: usize, w: usize) -> Vec<u8> {
    let mut out = vec![0u8; h * w];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut mx = 0u8;
            for yy in y0..=y1 {
                let r = yy * w;
                for xx in x0..=x1 {
                    mx = mx.max(src[r + xx]);
                }
            }
            out[y * w + x] = mx;
        }
    }
    out
}

/// Lightweight 3x3 Sobel + NMS + hysteresis Canny edge detector matching `cv2.Canny(u8, low, high)`.
fn canny_u8(src: &[u8], h: usize, w: usize, low: f32, high: f32) -> Vec<u8> {
    let hw = h * w;
    if h < 3 || w < 3 {
        return vec![0; hw];
    }
    let mut gx = vec![0.0f32; hw];
    let mut gy = vec![0.0f32; hw];
    let mut mag = vec![0.0f32; hw];

    for y in 1..h - 1 {
        let rm = (y - 1) * w;
        let r0 = y * w;
        let rp = (y + 1) * w;
        for x in 1..w - 1 {
            let tl = src[rm + x - 1] as f32;
            let tc = src[rm + x] as f32;
            let tr = src[rm + x + 1] as f32;
            let ml = src[r0 + x - 1] as f32;
            let mr = src[r0 + x + 1] as f32;
            let bl = src[rp + x - 1] as f32;
            let bc = src[rp + x] as f32;
            let br = src[rp + x + 1] as f32;
            let dx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
            let dy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
            let p = r0 + x;
            gx[p] = dx;
            gy[p] = dy;
            mag[p] = dx.abs() + dy.abs(); // L1 norm matches OpenCV Canny default (L2gradient=false)
        }
    }

    // Non-maximum suppression + double threshold
    let mut state = vec![0u8; hw]; // 0=none, 1=weak, 2=strong
    let mut queue = VecDeque::new();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let p = y * w + x;
            let m = mag[p];
            if m <= low {
                continue;
            }
            let ax = gx[p].abs();
            let ay = gy[p].abs();
            let (m1, m2) = if ay <= ax * 0.4142 {
                // Horizontal gradient -> compare left/right
                (mag[p - 1], mag[p + 1])
            } else if ax <= ay * 0.4142 {
                // Vertical gradient -> compare top/bottom
                (mag[p - w], mag[p + w])
            } else if (gx[p] > 0.0) == (gy[p] > 0.0) {
                (mag[p - w - 1], mag[p + w + 1])
            } else {
                (mag[p - w + 1], mag[p + w - 1])
            };
            if m >= m1 && m >= m2 {
                if m >= high {
                    state[p] = 2;
                    queue.push_back(p);
                } else {
                    state[p] = 1;
                }
            }
        }
    }

    // Hysteresis BFS
    while let Some(p) = queue.pop_front() {
        let y = p / w;
        let x = p % w;
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        let x0 = x.saturating_sub(1);
        let x1 = (x + 1).min(w - 1);
        for yy in y0..=y1 {
            for xx in x0..=x1 {
                let np = yy * w + xx;
                if state[np] == 1 {
                    state[np] = 2;
                    queue.push_back(np);
                }
            }
        }
    }

    state
        .into_iter()
        .map(|s| if s == 2 { 255 } else { 0 })
        .collect()
}

/// 8-connected components on a boolean mask.
/// Returns `(num_labels_incl_bg, labels [h*w], areas [num_labels_incl_bg])`.
fn connected_components_8(mask: &[bool], h: usize, w: usize) -> (usize, Vec<u32>, Vec<usize>) {
    let hw = h * w;
    let mut labels = vec![0u32; hw];
    let mut areas = vec![0usize]; // index 0 = background
    let mut queue = VecDeque::new();
    let mut next_lbl = 1u32;

    for start in 0..hw {
        if !mask[start] || labels[start] != 0 {
            continue;
        }
        let lbl = next_lbl;
        next_lbl += 1;
        labels[start] = lbl;
        queue.push_back(start);
        let mut area = 0usize;
        while let Some(p) = queue.pop_front() {
            area += 1;
            let y = p / w;
            let x = p % w;
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for yy in y0..=y1 {
                let row = yy * w;
                for xx in x0..=x1 {
                    let np = row + xx;
                    if mask[np] && labels[np] == 0 {
                        labels[np] = lbl;
                        queue.push_back(np);
                    }
                }
            }
        }
        areas.push(area);
    }
    (next_lbl as usize, labels, areas)
}

/// 4-connected components on a boolean mask (used for border white-BG flood fill).
fn connected_components_4(mask: &[bool], h: usize, w: usize) -> (usize, Vec<u32>) {
    let hw = h * w;
    let mut labels = vec![0u32; hw];
    let mut queue = VecDeque::new();
    let mut next_lbl = 1u32;

    for start in 0..hw {
        if !mask[start] || labels[start] != 0 {
            continue;
        }
        let lbl = next_lbl;
        next_lbl += 1;
        labels[start] = lbl;
        queue.push_back(start);
        while let Some(p) = queue.pop_front() {
            let y = p / w;
            let x = p % w;
            if y > 0 {
                let np = p - w;
                if mask[np] && labels[np] == 0 {
                    labels[np] = lbl;
                    queue.push_back(np);
                }
            }
            if y + 1 < h {
                let np = p + w;
                if mask[np] && labels[np] == 0 {
                    labels[np] = lbl;
                    queue.push_back(np);
                }
            }
            if x > 0 {
                let np = p - 1;
                if mask[np] && labels[np] == 0 {
                    labels[np] = lbl;
                    queue.push_back(np);
                }
            }
            if x + 1 < w {
                let np = p + 1;
                if mask[np] && labels[np] == 0 {
                    labels[np] = lbl;
                    queue.push_back(np);
                }
            }
        }
    }
    (next_lbl as usize, labels)
}

// --- CIELAB Color Conversion (exact match to OpenCV COLOR_RGB2LAB / LAB2RGB) ---

#[inline]
fn srgb_u8_to_lab(r: u8, g: u8, b: u8) -> [f32; 3] {
    #[inline]
    fn lin(c: u8) -> f32 {
        let v = c as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    }
    #[inline]
    fn f_lab(t: f32) -> f32 {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    }
    // 256-entry table built with `lin` itself, so values match a direct call bit for bit.
    static LIN: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    let lut = LIN.get_or_init(|| std::array::from_fn(|i| lin(i as u8)));
    let rl = lut[r as usize];
    let gl = lut[g as usize];
    let bl = lut[b as usize];
    let x = (0.412453 * rl + 0.357580 * gl + 0.180423 * bl) / 0.950456;
    let y = 0.212671 * rl + 0.715160 * gl + 0.072169 * bl;
    let z = (0.019334 * rl + 0.119193 * gl + 0.950227 * bl) / 1.088754;
    let fx = f_lab(x);
    let fy = f_lab(y);
    let fz = f_lab(z);
    let l = if y > 0.008856 {
        116.0 * fy - 16.0
    } else {
        903.3 * y
    };
    [l, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

#[inline]
fn lab_to_srgb_u8(lab: [f32; 3]) -> [u8; 3] {
    #[inline]
    fn inv_f(t: f32) -> f32 {
        if t > 0.206893 {
            t * t * t
        } else {
            (t - 16.0 / 116.0) / 7.787
        }
    }
    #[inline]
    fn gamma(v: f32) -> u8 {
        let c = v.clamp(0.0, 1.0);
        let s = if c <= 0.0031308 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        (s.clamp(0.0, 1.0) * 255.0).round() as u8
    }
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = lab[1] / 500.0 + fy;
    let fz = fy - lab[2] / 200.0;
    let x = inv_f(fx) * 0.950456;
    let y = if lab[0] > 7.9996 {
        fy * fy * fy
    } else {
        lab[0] / 903.3
    };
    let z = inv_f(fz) * 1.088754;
    let r = 3.240479 * x - 1.537150 * y - 0.498535 * z;
    let g = -0.969256 * x + 1.875991 * y + 0.041556 * z;
    let b = 0.055648 * x - 0.204043 * y + 1.057311 * z;
    [gamma(r), gamma(g), gamma(b)]
}

#[inline]
fn lab_dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

// --- Reference Prep, Despike, Bilateral, View Guards & Refine Helpers ---

/// Suppress bright silhouette rim highlights toward core interior color.
pub fn despike_silhouette_rim(rgba: &RgbaImage, rim_px: usize, luma_thresh: f32) -> RgbaImage {
    let (w, h) = (rgba.width() as usize, rgba.height() as usize);
    let hw = h * w;
    let mut out = rgba.clone();
    let fg: Vec<bool> = rgba.pixels().map(|p| p[3] >= 128).collect();
    if !fg.iter().any(|&b| b) {
        return out;
    }
    let bg_seed: Vec<bool> = fg.iter().map(|&b| !b).collect();
    let (dist_from_bg, _) = edt_2d(&bg_seed, h, w);
    let core_fg: Vec<bool> = (0..hw).map(|p| fg[p] && dist_from_bg[p] >= rim_px as f32).collect();
    if !core_fg.iter().any(|&b| b) {
        return out;
    }
    let (_, core_src) = edt_2d(&core_fg, h, w);
    let raw = rgba.as_raw();
    let out_raw = out.as_mut();
    for p in 0..hw {
        let a = raw[p * 4 + 3];
        if a == 0 || dist_from_bg[p] >= rim_px as f32 {
            continue;
        }
        let anc = core_src[p];
        let cur = [raw[p * 4] as f32, raw[p * 4 + 1] as f32, raw[p * 4 + 2] as f32];
        let ac = [
            raw[anc * 4] as f32,
            raw[anc * 4 + 1] as f32,
            raw[anc * 4 + 2] as f32,
        ];
        let lum_cur = 0.299 * cur[0] + 0.587 * cur[1] + 0.114 * cur[2];
        let lum_anc = 0.299 * ac[0] + 0.587 * ac[1] + 0.114 * ac[2];
        let diff = lum_cur - lum_anc;
        if diff > luma_thresh {
            let blend = (0.65 + 0.30 * ((diff - luma_thresh) / 40.0)).clamp(0.0, 0.95);
            for k in 0..3 {
                out_raw[p * 4 + k] =
                    (cur[k] * (1.0 - blend) + ac[k] * blend).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Convert an RGB image with near-white border background to RGBA.
pub fn rgba_with_white_bg_mask(img: &DynamicImage) -> RgbaImage {
    if matches!(img, DynamicImage::ImageRgba8(_)) {
        return img.to_rgba8();
    }
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let mut near_white = vec![false; h * w];
    for (p, px) in rgb.pixels().enumerate() {
        let mn = px[0].min(px[1]).min(px[2]);
        let mx = px[0].max(px[1]).max(px[2]);
        near_white[p] = mn >= 245 && (mx - mn) <= 10;
    }
    let (_, labels) = connected_components_4(&near_white, h, w);
    let mut border_lbls = HashSet::new();
    for x in 0..w {
        let l0 = labels[x];
        if l0 > 0 {
            border_lbls.insert(l0);
        }
        let l1 = labels[(h - 1) * w + x];
        if l1 > 0 {
            border_lbls.insert(l1);
        }
    }
    for y in 0..h {
        let l0 = labels[y * w];
        if l0 > 0 {
            border_lbls.insert(l0);
        }
        let l1 = labels[y * w + (w - 1)];
        if l1 > 0 {
            border_lbls.insert(l1);
        }
    }
    let mut out = RgbaImage::new(w as u32, h as u32);
    for (p, (src, dst)) in rgb.pixels().zip(out.pixels_mut()).enumerate() {
        let a = if border_lbls.contains(&labels[p]) { 0 } else { 255 };
        *dst = Rgba([src[0], src[1], src[2], a]);
    }
    out
}

/// Prepare 1024x1024 white-backed reference image for Hunyuan3D-2 Paint.
pub fn prep_paint_ref(img: &DynamicImage) -> RgbImage {
    silhouette_rgb(img, 1024, 10, 15.0)
}

pub fn silhouette_rgb(img: &DynamicImage, size: u32, rim_width: usize, threshold: f32) -> RgbImage {
    let mut rgba = rgba_with_white_bg_mask(img);
    if rgba.width() != size || rgba.height() != size {
        rgba = DynamicImage::ImageRgba8(rgba)
            .resize_exact(size, size, FilterType::Lanczos3)
            .to_rgba8();
    }
    rgba = despike_silhouette_rim(&rgba, rim_width, threshold);
    let mut out = RgbImage::new(size, size);
    for (src, dst) in rgba.pixels().zip(out.pixels_mut()) {
        let a = src[3] as f32 / 255.0;
        *dst = Rgb([
            (src[0] as f32 * a + 255.0 * (1.0 - a)).round().clamp(0.0, 255.0) as u8,
            (src[1] as f32 * a + 255.0 * (1.0 - a)).round().clamp(0.0, 255.0) as u8,
            (src[2] as f32 * a + 255.0 * (1.0 - a)).round().clamp(0.0, 255.0) as u8,
        ]);
    }
    out
}

/// Upscale a view to `target_size x target_size` with LANCZOS + unsharp mask.
pub fn upscale_view(img: &RgbImage, target_size: u32) -> RgbImage {
    if img.width() == target_size && img.height() == target_size {
        return img.clone();
    }
    let grow = target_size > img.width();
    let up = DynamicImage::ImageRgb8(img.clone())
        .resize_exact(target_size, target_size, FilterType::Lanczos3)
        .to_rgb8();
    if !grow {
        return up;
    }
    // UnsharpMask(radius=1.2, percent=45, threshold=3)
    let blurred = imageops::blur(&up, 1.2);
    let mut out = up.clone();
    for (o, (s, b)) in out.as_mut().iter_mut().zip(up.as_raw().iter().zip(blurred.as_raw().iter())) {
        let diff = *s as i32 - *b as i32;
        if diff.abs() >= 3 {
            *o = (*s as f32 + 0.45 * diff as f32).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Clamp hallucinated lateral (90°/270°) stripes against Y-matched front/back albedo (used for HunyuanPaint).
pub fn guard_side_views_by_yslice(
    painted: &[RgbImage],
    views: &[(f32, f32)],
    pos_imgs: &[RgbImage],
    depth_imgs: &[GrayImage],
) -> Vec<RgbImage> {
    let ref_indices: Vec<usize> = views
        .iter()
        .enumerate()
        .filter(|(i, &(e, a))| {
            *i < painted.len() && e.abs() < 1.0 && ((a - 0.0).abs() < 1.0 || (a - 180.0).abs() < 1.0)
        })
        .map(|(i, _)| i)
        .collect();
    let side_indices: Vec<usize> = views
        .iter()
        .enumerate()
        .filter(|(i, &(e, a))| {
            *i < painted.len()
                && e.abs() < 1.0
                && ((a - 90.0).abs() < 1.0 || (a - 270.0).abs() < 1.0 || (a + 90.0).abs() < 1.0)
        })
        .map(|(i, _)| i)
        .collect();
    transfer_slice_colors(painted, pos_imgs, depth_imgs, &ref_indices, &side_indices, SliceColorOptions {
        slices: 24, erode: 10.0, soft_erode: 4.0, distance: 0.16, blend: 0.85,
    })
}

pub struct SliceColorOptions {
    pub slices: usize,
    pub erode: f32,
    pub soft_erode: f32,
    pub distance: f32,
    pub blend: f32,
}

pub fn transfer_slice_colors(
    painted: &[RgbImage],
    pos_imgs: &[RgbImage],
    depth_imgs: &[GrayImage],
    ref_indices: &[usize],
    side_indices: &[usize],
    options: SliceColorOptions,
) -> Vec<RgbImage> {
    if pos_imgs.len() < painted.len() || depth_imgs.len() < painted.len() {
        return painted.to_vec();
    }
    let SliceColorOptions { slices: n_slices, erode: erode_px, soft_erode, distance: dist_thresh, blend } = options;
    if ref_indices.is_empty() || side_indices.is_empty() {
        return painted.to_vec();
    }

    let mut y_lo = f32::INFINITY;
    let mut y_hi = f32::NEG_INFINITY;
    struct RefViewData {
        rgb: Vec<[f32; 3]>,
        pos_y: Vec<f32>,
        core: Vec<bool>,
        soft_core: Vec<bool>,
    }
    let mut ref_data = Vec::new();
    for &i in ref_indices {
        let (w, h) = (painted[i].width() as usize, painted[i].height() as usize);
        let hw = h * w;
        let pos_rs = DynamicImage::ImageRgb8(pos_imgs[i].clone())
            .resize_exact(w as u32, h as u32, FilterType::Nearest)
            .to_rgb8();
        let dep_rs = DynamicImage::ImageLuma8(depth_imgs[i].clone())
            .resize_exact(w as u32, h as u32, FilterType::Nearest)
            .to_luma8();
        let fg: Vec<bool> = dep_rs.pixels().map(|p| p[0] > 0).collect();
        if !fg.iter().any(|&b| b) {
            continue;
        }
        let bg: Vec<bool> = fg.iter().map(|&b| !b).collect();
        let (dist, _) = edt_2d(&bg, h, w);
        let mut rgb = Vec::with_capacity(hw);
        let mut pos_y = Vec::with_capacity(hw);
        let mut core = vec![false; hw];
        let mut soft_core = vec![false; hw];
        let px_scale = (w as f32 / 1024.0).clamp(0.25, 2.0);
        let eff_erode = erode_px * px_scale;
        let eff_soft = soft_erode * px_scale;
        for p in 0..hw {
            let pr = painted[i].as_raw();
            rgb.push([
                pr[p * 3] as f32 / 255.0,
                pr[p * 3 + 1] as f32 / 255.0,
                pr[p * 3 + 2] as f32 / 255.0,
            ]);
            let py = pos_rs.as_raw()[p * 3 + 2] as f32 / 255.0;
            pos_y.push(py);
            if fg[p] {
                y_lo = y_lo.min(py);
                y_hi = y_hi.max(py);
                core[p] = dist[p] >= eff_erode;
                soft_core[p] = dist[p] >= eff_soft;
            }
        }
        ref_data.push(RefViewData {
            rgb,
            pos_y,
            core,
            soft_core,
        });
    }
    if ref_data.is_empty() || !y_lo.is_finite() {
        return painted.to_vec();
    }
    let y_span = (y_hi - y_lo).max(1e-4);

    let mut slice_palettes: Vec<Vec<[f32; 3]>> = vec![Vec::new(); n_slices];
    for rd in &ref_data {
        let mut bins_core: Vec<Vec<[f32; 3]>> = vec![Vec::new(); n_slices];
        let mut bins_soft: Vec<Vec<[f32; 3]>> = vec![Vec::new(); n_slices];
        for p in 0..rd.rgb.len() {
            let b = (((rd.pos_y[p] - y_lo) / y_span * n_slices as f32) as isize)
                .clamp(0, n_slices as isize - 1) as usize;
            if rd.core[p] {
                bins_core[b].push(rd.rgb[p]);
            } else if rd.soft_core[p] {
                bins_soft[b].push(rd.rgb[p]);
            }
        }
        for b in 0..n_slices {
            let src = if !bins_core[b].is_empty() {
                &bins_core[b]
            } else {
                &bins_soft[b]
            };
            if src.is_empty() {
                continue;
            }
            if src.len() <= 64 {
                slice_palettes[b].extend_from_slice(src);
            } else {
                for k in 0..64 {
                    let idx = k * (src.len() - 1) / 63;
                    slice_palettes[b].push(src[idx]);
                }
            }
        }
    }

    let mut out = painted.to_vec();
    let thresh_sq = dist_thresh * dist_thresh;
    for &i in side_indices {
        let (w, h) = (out[i].width() as usize, out[i].height() as usize);
        let hw = h * w;
        let pos_rs = DynamicImage::ImageRgb8(pos_imgs[i].clone())
            .resize_exact(w as u32, h as u32, FilterType::Nearest)
            .to_rgb8();
        let dep_rs = DynamicImage::ImageLuma8(depth_imgs[i].clone())
            .resize_exact(w as u32, h as u32, FilterType::Nearest)
            .to_luma8();
        let raw = out[i].as_mut();
        for p in 0..hw {
            if dep_rs.as_raw()[p] == 0 {
                continue;
            }
            let py = pos_rs.as_raw()[p * 3 + 2] as f32 / 255.0;
            let b = (((py - y_lo) / y_span * n_slices as f32) as isize)
                .clamp(0, n_slices as isize - 1) as usize;
            let cur = [
                raw[p * 3] as f32 / 255.0,
                raw[p * 3 + 1] as f32 / 255.0,
                raw[p * 3 + 2] as f32 / 255.0,
            ];
            let mut best_d2 = f32::INFINITY;
            let mut best_c = cur;
            let b0 = b.saturating_sub(1);
            let b1 = (b + 1).min(n_slices - 1);
            for nb in b0..=b1 {
                for &pc in &slice_palettes[nb] {
                    let dr = cur[0] - pc[0];
                    let dg = cur[1] - pc[1];
                    let db = cur[2] - pc[2];
                    let d2 = dr * dr + dg * dg + db * db;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_c = pc;
                    }
                }
            }
            if best_d2.is_finite() && best_d2 > thresh_sq {
                for k in 0..3 {
                    let v = cur[k] * (1.0 - blend) + best_c[k] * blend;
                    raw[p * 3 + k] = (v * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    out
}

/// Depth edges (silhouette rim + depth jumps >= `jump`) matching `pipelines._depth_edges`.
fn depth_edges(depth: &[u8], h: usize, w: usize, jump: i16) -> Vec<bool> {
    let hw = h * w;
    let fg: Vec<bool> = depth.iter().map(|&d| d > 0).collect();
    let dil = dilate_u8_3x3(depth, h, w);
    let er = erode_bool(&fg, h, w, 1);
    let mut ed = vec![false; hw];
    for p in 0..hw {
        if fg[p] && (!er[p] || (dil[p] as i16 - depth[p] as i16) >= jump) {
            ed[p] = true;
        }
    }
    ed
}

/// EDGE-HOLD noise mask: `strength` within `band` px of mesh edge, easing to 1.0 over `feather`.
pub fn refine_hold_mask(
    depth: &GrayImage,
    band: f32,
    feather: f32,
    strength: f32,
) -> Option<Vec<f32>> {
    let (w, h) = (depth.width() as usize, depth.height() as usize);
    let raw = depth.as_raw();
    if !raw.iter().any(|&v| v > 0) {
        return None;
    }
    let ed = depth_edges(raw, h, w, 8);
    let (dist, _) = edt_2d(&ed, h, w);
    let inv_f = 1.0 / feather.max(1.0);
    Some(
        dist.into_iter()
            .map(|d| {
                let ramp = ((d - band) * inv_f).clamp(0.0, 1.0);
                strength + (1.0 - strength) * ramp
            })
            .collect(),
    )
}

/// EDGE-HOLD square crop box `(x0, y0, side)` around object.
pub fn refine_crop_box(depth: &GrayImage, margin: i32) -> Option<(i32, i32, u32)> {
    let (w, h) = (depth.width() as i32, depth.height() as i32);
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, -1i32, -1i32);
    for (x, y, p) in depth.enumerate_pixels() {
        if p[0] > 0 {
            let xi = x as i32;
            let yi = y as i32;
            min_x = min_x.min(xi);
            min_y = min_y.min(yi);
            max_x = max_x.max(xi);
            max_y = max_y.max(yi);
        }
    }
    if max_x < min_x {
        return None;
    }
    let side = ((max_y - min_y).max(max_x - min_x) + 2 * margin).max(1) as u32;
    let cx = 0.5 * (min_x + max_x) as f32;
    let cy = 0.5 * (min_y + max_y) as f32;
    let x0 = (cx - side as f32 * 0.5).round() as i32;
    let y0 = (cy - side as f32 * 0.5).round() as i32;
    Some((x0, y0, side))
}

pub fn crop_square_rgb_filter(
    img: &RgbImage,
    box_xy: (i32, i32, u32),
    out_w: u32,
    out_h: u32,
    filter: FilterType,
) -> RgbImage {
    let (x0, y0, side) = box_xy;
    let corner = *img.get_pixel(3.min(img.width() - 1), 3.min(img.height() - 1));
    let mut canvas = RgbImage::from_pixel(side, side, corner);
    let sx0 = x0.max(0);
    let sy0 = y0.max(0);
    let sx1 = (x0 + side as i32).min(img.width() as i32);
    let sy1 = (y0 + side as i32).min(img.height() as i32);
    for y in sy0..sy1 {
        for x in sx0..sx1 {
            canvas.put_pixel((x - x0) as u32, (y - y0) as u32, *img.get_pixel(x as u32, y as u32));
        }
    }
    DynamicImage::ImageRgb8(canvas)
        .resize_exact(out_w, out_h, filter)
        .to_rgb8()
}

pub fn crop_square_rgb(img: &RgbImage, box_xy: (i32, i32, u32), out_w: u32, out_h: u32) -> RgbImage {
    crop_square_rgb_filter(img, box_xy, out_w, out_h, FilterType::Lanczos3)
}

pub fn crop_square_luma(img: &GrayImage, box_xy: (i32, i32, u32), out_w: u32, out_h: u32) -> GrayImage {
    let (x0, y0, side) = box_xy;
    let corner = *img.get_pixel(3.min(img.width() - 1), 3.min(img.height() - 1));
    let mut canvas = GrayImage::from_pixel(side, side, corner);
    let sx0 = x0.max(0);
    let sy0 = y0.max(0);
    let sx1 = (x0 + side as i32).min(img.width() as i32);
    let sy1 = (y0 + side as i32).min(img.height() as i32);
    for y in sy0..sy1 {
        for x in sx0..sx1 {
            canvas.put_pixel((x - x0) as u32, (y - y0) as u32, *img.get_pixel(x as u32, y as u32));
        }
    }
    DynamicImage::ImageLuma8(canvas)
        .resize_exact(out_w, out_h, FilterType::Triangle)
        .to_luma8()
}

pub fn paste_square(base: &RgbImage, crop: &RgbImage, box_xy: (i32, i32, u32)) -> RgbImage {
    let (x0, y0, side) = box_xy;
    let mut out = base.clone();
    let c_rs = DynamicImage::ImageRgb8(crop.clone())
        .resize_exact(side, side, FilterType::Lanczos3)
        .to_rgb8();
    let sx0 = x0.max(0);
    let sy0 = y0.max(0);
    let sx1 = (x0 + side as i32).min(base.width() as i32);
    let sy1 = (y0 + side as i32).min(base.height() as i32);
    for y in sy0..sy1 {
        for x in sx0..sx1 {
            out.put_pixel(x as u32, y as u32, *c_rs.get_pixel((x - x0) as u32, (y - y0) as u32));
        }
    }
    out
}

/// Build ControlNet guidance map (`depth` | `canny` | `softedge` | `lineart`).
pub fn generate_cn_map(
    cn_type: &str,
    normal: &RgbImage,
    position: &RgbImage,
    depth: Option<&GrayImage>,
) -> RgbImage {
    let (w, h) = (normal.width() as usize, normal.height() as usize);
    if cn_type.eq_ignore_ascii_case("depth") {
        let mut out = RgbImage::new(w as u32, h as u32);
        if let Some(d) = depth {
            let d_rs = if d.width() == normal.width() && d.height() == normal.height() {
                d.clone()
            } else {
                DynamicImage::ImageLuma8(d.clone())
                    .resize_exact(w as u32, h as u32, FilterType::Triangle)
                    .to_luma8()
            };
            for (p, dst) in d_rs.pixels().zip(out.pixels_mut()) {
                *dst = Rgb([p[0], p[0], p[0]]);
            }
        } else {
            for (p, dst) in position.pixels().zip(out.pixels_mut()) {
                let g = (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32).round() as u8;
                *dst = Rgb([g, g, g]);
            }
        }
        return out;
    }
    // Grayscale Sobel magnitude on normal map for canny/softedge/lineart
    let gray: Vec<u8> = normal
        .pixels()
        .map(|p| (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32).round() as u8)
        .collect();
    let edges = canny_u8(&gray, h, w, 50.0, 150.0);
    let mut out = RgbImage::new(w as u32, h as u32);
    for (e, dst) in edges.into_iter().zip(out.pixels_mut()) {
        *dst = Rgb([e, e, e]);
    }
    out
}

/// Leak fix: paint that crossed an occlusion edge in a painted view. Where a nearer surface
/// overlaps a farther one (a depth drop of more than `LEAK_DEPTH_STEP` within `LEAK_RADIUS` px), the
/// painting often carries the farther object's colour a few pixels onto the nearer one (a tail
/// painted over an arm's outline). A near-side pixel close to the drop that looks like a mix of its
/// own surface colour (grown inward from the surface away from the edge) and the farther objects'
/// colour (the background excluded: `bg_guard` handles that) gets its own surface colour, when the
/// mixed run touches the drop. Works at the depth map's size; returns `img` unchanged when there is
/// nothing to clean.
pub fn clean_view_leaks(img: &RgbImage, depth: &GrayImage) -> RgbImage {
    const LEAK_RADIUS: i32 = 5;
    const LEAK_DEPTH_STEP: i16 = 8;
    const LEAK_MIN_SEP: f32 = 15.0; // Lab distance between the two colours before a mix can be told
    const LEAK_MIN_ALPHA: f32 = 0.1; // how far towards the far colour a pixel must be
    let (w, h) = (depth.width() as usize, depth.height() as usize);
    if w == 0 || h == 0 {
        return img.clone();
    }
    let small = if img.dimensions() == depth.dimensions() {
        img.clone()
    } else {
        imageops::resize(img, w as u32, h as u32, FilterType::Triangle)
    };
    let r = LEAK_RADIUS;
    let thr = LEAK_DEPTH_STEP;
    let d: Vec<i16> = depth.as_raw().iter().map(|&v| v as i16).collect();
    // Nearest-to-farthest drop inside the (2r+1)² window: separable min filter.
    let mut rowmin = vec![0i16; w * h];
    for y in 0..h {
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(r as usize), (x + r as usize).min(w - 1));
            rowmin[y * w + x] = (x0..=x1).map(|xx| d[y * w + xx]).min().unwrap_or(0);
        }
    }
    let mut band = vec![false; w * h];
    let mut any = false;
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(r as usize), (y + r as usize).min(h - 1));
        for x in 0..w {
            let p = y * w + x;
            if d[p] == 0 {
                continue;
            }
            let m = (y0..=y1).map(|yy| rowmin[yy * w + x]).min().unwrap_or(0);
            if d[p] - m > thr {
                band[p] = true;
                any = true;
            }
        }
    }
    if !any {
        return img.clone();
    }
    let lab: Vec<[f32; 3]> = small.pixels().map(|px| srgb_u8_to_lab(px[0], px[1], px[2])).collect();
    // Own-surface colour: grow the colours from outside the band inward through depth-continuous
    // neighbours.
    let mut known: Vec<bool> = (0..w * h).map(|p| d[p] > 0 && !band[p]).collect();
    let mut c_in = vec![[0f32; 3]; w * h];
    for p in 0..w * h {
        if known[p] {
            c_in[p] = lab[p];
        }
    }
    let band_px: Vec<usize> = (0..w * h).filter(|&p| band[p]).collect();
    for _ in 0..(2 * r + 2) {
        let mut new: Vec<(usize, [f32; 3])> = Vec::new();
        for &p in &band_px {
            if known[p] {
                continue;
            }
            let (x, y) = ((p % w) as i32, (p / w) as i32);
            let mut acc = [0f32; 3];
            let mut cnt = 0f32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (qx, qy) = (x + dx, y + dy);
                    if (dx == 0 && dy == 0) || qx < 0 || qy < 0 || qx >= w as i32 || qy >= h as i32 {
                        continue;
                    }
                    let q = qy as usize * w + qx as usize;
                    if known[q] && (d[q] - d[p]).abs() <= thr {
                        for c in 0..3 {
                            acc[c] += c_in[q][c];
                        }
                        cnt += 1.0;
                    }
                }
            }
            if cnt > 0.0 {
                new.push((p, [acc[0] / cnt, acc[1] / cnt, acc[2] / cnt]));
            }
        }
        if new.is_empty() {
            break;
        }
        for (p, c) in new {
            c_in[p] = c;
            known[p] = true;
        }
    }
    // A band pixel is a mix of c_in and the farther objects' mean colour c_out (within radius r).
    let mut leak = vec![false; w * h];
    for &p in &band_px {
        if !known[p] {
            continue;
        }
        let (x, y) = ((p % w) as i32, (p / w) as i32);
        let mut acc = [0f32; 3];
        let mut cnt = 0f32;
        for dy in -r..=r {
            for dx in -r..=r {
                let (qx, qy) = (x + dx, y + dy);
                if dx * dx + dy * dy > r * r || qx < 0 || qy < 0 || qx >= w as i32 || qy >= h as i32 {
                    continue;
                }
                let q = qy as usize * w + qx as usize;
                if d[q] > 0 && d[q] < d[p] - thr {
                    for c in 0..3 {
                        acc[c] += lab[q][c];
                    }
                    cnt += 1.0;
                }
            }
        }
        if cnt == 0.0 {
            continue;
        }
        let ci = c_in[p];
        let v = [acc[0] / cnt - ci[0], acc[1] / cnt - ci[1], acc[2] / cnt - ci[2]];
        let vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        let sep = vv.sqrt();
        let e = [lab[p][0] - ci[0], lab[p][1] - ci[1], lab[p][2] - ci[2]];
        let alpha = (e[0] * v[0] + e[1] * v[1] + e[2] * v[2]) / vv.max(1e-6);
        let perp = ((e[0] - alpha * v[0]).powi(2) + (e[1] - alpha * v[1]).powi(2) + (e[2] - alpha * v[2]).powi(2)).sqrt();
        leak[p] = sep > LEAK_MIN_SEP && alpha > LEAK_MIN_ALPHA && perp < (0.35 * sep).max(6.0);
    }
    // Keep only mixed runs that touch the drop: seeds next to a much farther pixel, grown r+1 steps.
    let near_drop = |p: usize| {
        let (x, y) = ((p % w) as i32, (p / w) as i32);
        (-1..=1).any(|dy| {
            (-1..=1).any(|dx| {
                let (qx, qy) = (x + dx, y + dy);
                qx >= 0 && qy >= 0 && qx < w as i32 && qy < h as i32 && d[qy as usize * w + qx as usize] < d[p] - thr
            })
        })
    };
    let mut grown: Vec<bool> = (0..w * h).map(|p| leak[p] && near_drop(p)).collect();
    for _ in 0..=r {
        let prev = grown.clone();
        for &p in &band_px {
            if !leak[p] || prev[p] {
                continue;
            }
            let (x, y) = ((p % w) as i32, (p / w) as i32);
            grown[p] = (-1..=1).any(|dy| {
                (-1..=1).any(|dx| {
                    let (qx, qy) = (x + dx, y + dy);
                    qx >= 0 && qy >= 0 && qx < w as i32 && qy < h as i32 && prev[qy as usize * w + qx as usize]
                })
            });
        }
    }
    if !grown.iter().any(|&b| b) {
        return img.clone();
    }
    let mut fixed = small.clone();
    for &p in &band_px {
        if grown[p] {
            fixed.put_pixel((p % w) as u32, (p / w) as u32, Rgb(lab_to_srgb_u8(c_in[p])));
        }
    }
    if img.dimensions() == depth.dimensions() {
        return fixed;
    }
    // Painted at another size: scale the fixed pixels back and replace only those.
    let (iw, ih) = img.dimensions();
    let big = imageops::resize(&fixed, iw, ih, FilterType::Triangle);
    let mut out = img.clone();
    for y in 0..ih {
        let sy = ((y as u64 * h as u64) / ih as u64) as usize;
        for x in 0..iw {
            let sx = ((x as u64 * w as u64) / iw as u64) as usize;
            if grown[sy * w + sx] {
                out.put_pixel(x, y, *big.get_pixel(x, y));
            }
        }
    }
    out
}

/// REFINE-GUARD: replace refined pixels that drifted > `de` CIELAB
/// from both all painted-view colors and the corresponding painted pixel.
pub fn guard_refine_drift(
    refined: &[RgbImage],
    painted: &[RgbImage],
    depths: &[GrayImage],
    de: f32,
    grow: usize,
    min_blob: usize,
) -> Vec<RgbImage> {
    let n = refined.len();
    if n == 0 || painted.len() < n || depths.len() < n {
        return refined.to_vec();
    }
    // Collect quantized (4-level) painted foreground palette in CIELAB at 256px
    let mut uniq_keys: HashSet<u32> = HashSet::new();
    for i in 0..n {
        let p256 = DynamicImage::ImageRgb8(painted[i].clone())
            .resize_exact(256, 256, FilterType::Nearest)
            .to_rgb8();
        let d256 = DynamicImage::ImageLuma8(depths[i].clone())
            .resize_exact(256, 256, FilterType::Nearest)
            .to_luma8();
        for (px, dp) in p256.pixels().zip(d256.pixels()) {
            if dp[0] > 0 {
                let r = (px[0] / 4) * 4 + 2;
                let g = (px[1] / 4) * 4 + 2;
                let b = (px[2] / 4) * 4 + 2;
                uniq_keys.insert(((r as u32) << 16) | ((g as u32) << 8) | b as u32);
            }
        }
    }
    if uniq_keys.is_empty() {
        return refined.to_vec();
    }
    // Sorted so the KD-tree (and its tie-breaks) does not depend on the hash seed of this process.
    let mut uniq_sorted: Vec<u32> = uniq_keys.into_iter().collect();
    uniq_sorted.sort_unstable();
    let pal_pts: Vec<[f64; 3]> = uniq_sorted
        .into_iter()
        .map(|k| {
            let lab = srgb_u8_to_lab(((k >> 16) & 255) as u8, ((k >> 8) & 255) as u8, (k & 255) as u8);
            [lab[0] as f64, lab[1] as f64, lab[2] as f64]
        })
        .collect();
    let tree = symfill::KdTree3::build(&pal_pts);
    let de_f64 = de as f64;
    let de_sq = de * de;

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let r_im = &refined[i];
        let (w, h) = (r_im.width() as usize, r_im.height() as usize);
        let hw = h * w;
        let p_im = if painted[i].width() == r_im.width() && painted[i].height() == r_im.height() {
            painted[i].clone()
        } else {
            DynamicImage::ImageRgb8(painted[i].clone())
                .resize_exact(w as u32, h as u32, FilterType::Lanczos3)
                .to_rgb8()
        };
        let d_im = if depths[i].width() == r_im.width() && depths[i].height() == r_im.height() {
            depths[i].clone()
        } else {
            DynamicImage::ImageLuma8(depths[i].clone())
                .resize_exact(w as u32, h as u32, FilterType::Nearest)
                .to_luma8()
        };
        let fg: Vec<bool> = d_im.as_raw().iter().map(|&v| v > 0).collect();
        if !fg.iter().any(|&b| b) {
            out.push(r_im.clone());
            continue;
        }
        let r_raw = r_im.as_raw();
        let p_raw = p_im.as_raw();
        let mut far = vec![false; hw];
        for idx in 0..hw {
            if !fg[idx] {
                continue;
            }
            let lr = srgb_u8_to_lab(r_raw[idx * 3], r_raw[idx * 3 + 1], r_raw[idx * 3 + 2]);
            let lp = srgb_u8_to_lab(p_raw[idx * 3], p_raw[idx * 3 + 1], p_raw[idx * 3 + 2]);
            if lab_dist_sq(lr, lp) <= de_sq {
                continue;
            }
            let (dist, _) = tree.nearest_one([lr[0] as f64, lr[1] as f64, lr[2] as f64]);
            if dist > de_f64 {
                far[idx] = true;
            }
        }
        if far.iter().any(|&b| b) {
            let (_, cc_lbl, cc_areas) = connected_components_8(&far, h, w);
            for idx in 0..hw {
                if far[idx] && cc_areas[cc_lbl[idx] as usize] < min_blob {
                    far[idx] = false;
                }
            }
            if grow > 0 && far.iter().any(|&b| b) {
                let grown = dilate_bool(&far, h, w, grow);
                for idx in 0..hw {
                    far[idx] = grown[idx] && fg[idx];
                }
            }
        }
        let mut fixed = r_im.clone();
        let f_raw = fixed.as_mut();
        for idx in 0..hw {
            if far[idx] {
                f_raw[idx * 3] = p_raw[idx * 3];
                f_raw[idx * 3 + 1] = p_raw[idx * 3 + 1];
                f_raw[idx * 3 + 2] = p_raw[idx * 3 + 2];
            }
        }
        out.push(fixed);
    }
    out
}

// --- Bake View Prep Helpers (`_view_bg_mask`, `_dilate_view_fg`, `_view_edge_trust`) ---

fn median_u8_hist(vals: &[u8]) -> u8 {
    if vals.is_empty() {
        return 128;
    }
    let mut hist = [0usize; 256];
    for &v in vals {
        hist[v as usize] += 1;
    }
    let n = vals.len();
    let lo_target = (n - 1) / 2;
    let hi_target = n / 2;
    let mut acc = 0usize;
    let mut lo = 255u16;
    let mut hi = 255u16;
    let mut got_lo = false;
    for (i, &c) in hist.iter().enumerate() {
        acc += c;
        if !got_lo && acc > lo_target {
            lo = i as u16;
            got_lo = true;
        }
        if acc > hi_target {
            hi = i as u16;
            break;
        }
    }
    ((lo + hi) / 2) as u8
}

/// Detect background-coloured holes left inside the mesh silhouette.
fn view_bg_mask(img: &RgbImage, depth: &GrayImage) -> Option<Vec<bool>> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let hw = h * w;
    let d_rs = if depth.width() == img.width() && depth.height() == img.height() {
        depth.clone()
    } else {
        DynamicImage::ImageLuma8(depth.clone())
            .resize_exact(w as u32, h as u32, FilterType::Nearest)
            .to_luma8()
    };
    let fg: Vec<bool> = d_rs.as_raw().iter().map(|&v| v > 0).collect();
    let fg_count = fg.iter().filter(|&&b| b).count();
    if fg_count == 0 {
        return None;
    }

    let fg_dil = dilate_bool(&fg, h, w, 8);
    let raw = img.as_raw();
    let mut far_r = Vec::new();
    let mut far_g = Vec::new();
    let mut far_b = Vec::new();
    for p in 0..hw {
        if !fg_dil[p] {
            far_r.push(raw[p * 3]);
            far_g.push(raw[p * 3 + 1]);
            far_b.push(raw[p * 3 + 2]);
        }
    }
    let bg_col = if far_r.len() > 500 {
        [
            median_u8_hist(&far_r) as i16,
            median_u8_hist(&far_g) as i16,
            median_u8_hist(&far_b) as i16,
        ]
    } else {
        let mut c = [0i16; 3];
        let pts = [
            (2.min(w - 1), 2.min(h - 1)),
            (w.saturating_sub(3), 2.min(h - 1)),
            (2.min(w - 1), h.saturating_sub(3)),
            (w.saturating_sub(3), h.saturating_sub(3)),
        ];
        for ch in 0..3 {
            let mut vals: [i16; 4] = [0; 4];
            for (k, &(px, py)) in pts.iter().enumerate() {
                vals[k] = raw[(py * w + px) * 3 + ch] as i16;
            }
            vals.sort_unstable();
            c[ch] = (vals[1] + vals[2]) / 2;
        }
        c
    };

    let tol = 20i16;
    let sat_max = 24i16;
    let mut bg_like = vec![false; hw];
    let mut cand = vec![false; hw];
    let mut any_cand = false;
    for p in 0..hw {
        let r = raw[p * 3] as i16;
        let g = raw[p * 3 + 1] as i16;
        let b = raw[p * 3 + 2] as i16;
        let near = (r - bg_col[0]).abs() <= tol
            && (g - bg_col[1]).abs() <= tol
            && (b - bg_col[2]).abs() <= tol
            && (r.max(g).max(b) - r.min(g).min(b)) <= sat_max;
        bg_like[p] = near;
        if near && fg[p] {
            cand[p] = true;
            any_cand = true;
        }
    }
    if !any_cand {
        return None;
    }

    let (n_cc, lbl, areas) = connected_components_8(&cand, h, w);
    let outer: Vec<bool> = (0..hw).map(|p| bg_like[p] && !fg[p]).collect();
    let outer_dil = dilate_bool(&outer, h, w, 1);
    let max_area = ((0.015 * fg_count as f64) as usize).max(16);
    let mut open_ids = vec![false; n_cc];
    for p in 0..hw {
        if cand[p] && outer_dil[p] {
            let id = lbl[p] as usize;
            if id > 0 && areas[id] <= max_area {
                open_ids[id] = true;
            }
        }
    }
    let mut mask = vec![false; hw];
    let mut any_open = false;
    for p in 0..hw {
        if open_ids[lbl[p] as usize] {
            mask[p] = true;
            any_open = true;
        }
    }
    if !any_open {
        return None;
    }
    let grown = dilate_bool(&mask, h, w, 2);
    for p in 0..hw {
        mask[p] = grown[p] && fg[p];
    }
    if mask.iter().any(|&b| b) {
        Some(mask)
    } else {
        None
    }
}

/// Extend foreground colours over the silhouette collar & background holes,
/// returning `(prepped_rgb, src_depth_hp, hp_interior)` where `src_depth_hp[p]` is the normalized
/// `[0, 1]` high-poly depth of the pixel that supplied `prepped_rgb[p]` (`-1.0` for far background).
fn dilate_view_fg(
    img: &RgbImage,
    depth: &GrayImage,
    erode_px: usize,
    dilate_px: f32,
    hole_mask: Option<&[bool]>,
) -> (RgbImage, Vec<f32>, Vec<bool>) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let hw = h * w;
    let d_rs = if depth.width() == img.width() && depth.height() == img.height() {
        depth.clone()
    } else {
        DynamicImage::ImageLuma8(depth.clone())
            .resize_exact(w as u32, h as u32, FilterType::Nearest)
            .to_luma8()
    };
    let d_raw = d_rs.as_raw();
    let fg: Vec<bool> = d_raw.iter().map(|&v| v > 0).collect();
    let fg_er = erode_bool(&fg, h, w, erode_px);
    let mut src = fg_er.clone();
    if let Some(hm) = hole_mask {
        for p in 0..hw {
            if hm[p] && fg[p] {
                src[p] = false;
            }
        }
    }
    if !src.iter().any(|&b| b) {
        let sd: Vec<f32> = d_raw
            .iter()
            .map(|&v| if v > 0 { v as f32 / 255.0 } else { -1.0 })
            .collect();
        return (img.clone(), sd, fg);
    }

    let (dist, nearest) = edt_2d(&src, h, w);
    let mut out = img.clone();
    let orig = img.as_raw();
    let dst = out.as_mut();
    let mut src_depth = vec![-1.0f32; hw];
    for p in 0..hw {
        let is_hole = hole_mask.map(|hm| hm[p] && fg[p]).unwrap_or(false);
        if fg_er[p] && !is_hole {
            src_depth[p] = d_raw[p] as f32 / 255.0;
        } else if (!fg_er[p] && dist[p] <= dilate_px) || is_hole {
            let s = nearest[p];
            dst[p * 3] = orig[s * 3];
            dst[p * 3 + 1] = orig[s * 3 + 1];
            dst[p * 3 + 2] = orig[s * 3 + 2];
            src_depth[p] = d_raw[s] as f32 / 255.0;
        }
    }
    (out, src_depth, src)
}

/// Robustly fit `hp_depth ≈ a * lp_depth + b` over overlapping interior foreground pixels.
/// Compensates for different per-view `[d_min, d_max]` depth normalization bounds between
/// high-poly layout rendering and low-poly projection.
fn fit_depth_affine(
    lp_vis: &[u8],
    lp_depth: &[f32],
    hp_interior: &[bool],
    hp_depth: &[f32],
    size: usize,
) -> Option<(f32, f32)> {
    let stride = if size > 256 { 2 } else { 1 };
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for y in (0..size).step_by(stride) {
        let row = y * size;
        for x in (0..size).step_by(stride) {
            let p = row + x;
            if lp_vis[p] > 0 && hp_interior[p] && hp_depth[p] >= 0.0 {
                xs.push(lp_depth[p]);
                ys.push(hp_depth[p]);
            }
        }
    }
    if xs.len() < 32 {
        return None;
    }

    let fit_ols = |thr: Option<(f32, f32, f32)>| -> Option<(f32, f32)> {
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut cnt = 0usize;
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            if let Some((a0, b0, lim)) = thr {
                if (a0 * x + b0 - y).abs() >= lim {
                    continue;
                }
            }
            sx += x as f64;
            sy += y as f64;
            cnt += 1;
        }
        if cnt < 32 {
            return None;
        }
        let inv = 1.0 / cnt as f64;
        let xm = sx * inv;
        let ym = sy * inv;
        let mut vx = 0.0f64;
        let mut cxy = 0.0f64;
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            if let Some((a0, b0, lim)) = thr {
                if (a0 * x + b0 - y).abs() >= lim {
                    continue;
                }
            }
            let dx = x as f64 - xm;
            let dy = y as f64 - ym;
            vx += dx * dx;
            cxy += dx * dy;
        }
        let a = if vx * inv > 1e-6 {
            (cxy / vx).clamp(0.25, 4.0)
        } else {
            1.0
        };
        let b = ym - a * xm;
        Some((a as f32, b as f32))
    };

    let (mut a, mut b) = fit_ols(None)?;
    for &lim in &[0.15f32, 0.06, 0.03] {
        if let Some((na, nb)) = fit_ols(Some((a, b, lim))) {
            a = na;
            b = nb;
        }
    }
    Some((a, b))
}

/// EDGE-TRUST per-pixel weight factor.
fn view_edge_trust(
    depth: &GrayImage,
    out_w: usize,
    out_h: usize,
    band_px: f32,
    floor: f32,
) -> Option<Vec<f32>> {
    let (dw, dh) = (depth.width() as usize, depth.height() as usize);
    let raw = depth.as_raw();
    if !raw.iter().any(|&v| v > 0) {
        return None;
    }
    let ed = depth_edges(raw, dh, dw, 8);
    let (dist, _) = edt_2d(&ed, dh, dw);
    let band = (band_px * dh as f32 / 1024.0).max(1.0);
    let ramp: Vec<f32> = dist
        .into_iter()
        .map(|d| floor + (1.0 - floor) * (d / band).clamp(0.0, 1.0))
        .collect();
    if dw == out_w && dh == out_h {
        return Some(ramp);
    }
    // Bilinear resize to (out_h, out_w)
    let mut out = vec![1.0f32; out_h * out_w];
    let sy_scale = dh as f32 / out_h as f32;
    let sx_scale = dw as f32 / out_w as f32;
    for y in 0..out_h {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (dh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(dh - 1);
        let dy = fy - y0 as f32;
        for x in 0..out_w {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (dw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(dw - 1);
            let dx = fx - x0 as f32;
            let v00 = ramp[y0 * dw + x0];
            let v01 = ramp[y0 * dw + x1];
            let v10 = ramp[y1 * dw + x0];
            let v11 = ramp[y1 * dw + x1];
            let v0 = v00 + (v01 - v00) * dx;
            let v1 = v10 + (v11 - v10) * dx;
            out[y * out_w + x] = v0 + (v1 - v0) * dy;
        }
    }
    Some(out)
}

// --- View Palette Fitting & Snapping ---

struct DetRng(u64);
impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

fn sample_weighted_view_colors(
    textures: &[Vec<f32>],
    weights: &[Vec<f32>],
    max_samples: usize,
) -> Vec<[f32; 3]> {
    let mut cols = Vec::new();
    let mut cdf = Vec::new();
    let mut total_w = 0.0f64;
    for (tex, w) in textures.iter().zip(weights.iter()) {
        for (p, &wt) in w.iter().enumerate() {
            if wt > 1e-3 {
                total_w += wt as f64;
                cols.push([tex[p * 3], tex[p * 3 + 1], tex[p * 3 + 2]]);
                cdf.push(total_w);
            }
        }
    }
    if cols.is_empty() || total_w <= 0.0 {
        return Vec::new();
    }
    let n = max_samples.min(cols.len());
    let mut rng = DetRng::new(0);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let u = rng.next_f64() * total_w;
        let idx = match cdf.binary_search_by(|c| c.total_cmp(&u)) {
            Ok(i) => i.min(cols.len() - 1),
            Err(i) => i.min(cols.len() - 1),
        };
        out.push(cols[idx]);
    }
    out
}

/// Deterministic Oklab Salience Medoids palette across all view projections weighted by bake trust.
fn views_kmeans_palette(textures: &[Vec<f32>], weights: &[Vec<f32>], k: usize) -> Vec<[u8; 3]> {
    let samples = sample_weighted_view_colors(textures, weights, 60_000);
    if samples.is_empty() {
        return vec![[0, 0, 0]];
    }
    let mut hist_map: HashMap<u32, f64> = HashMap::with_capacity(4096);
    for c in samples {
        let r = (c[0] * 255.0).round().clamp(0.0, 255.0) as u8;
        let g = (c[1] * 255.0).round().clamp(0.0, 255.0) as u8;
        let b = (c[2] * 255.0).round().clamp(0.0, 255.0) as u8;
        let key = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
        *hist_map.entry(key).or_insert(0.0) += 1.0;
    }
    let mut hist: Vec<([u8; 3], f64)> = hist_map
        .into_iter()
        .map(|(key, w)| ([((key >> 16) & 255) as u8, ((key >> 8) & 255) as u8, (key & 255) as u8], w))
        .collect();
    hist.sort_unstable_by_key(|(c, _)| ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32));
    crate::pixel_post::extract_palette_oklab_weighted(&hist, k)
}

/// Extend fixed `pal` with `extra` CIELAB colours fitted to views.
fn extend_palette_from_views(
    textures: &[Vec<f32>],
    weights: &[Vec<f32>],
    pal: &[[u8; 3]],
    extra: usize,
) -> Vec<[u8; 3]> {
    if extra == 0 || pal.is_empty() {
        return pal.to_vec();
    }
    let samples = sample_weighted_view_colors(textures, weights, 60_000);
    if samples.is_empty() {
        return pal.to_vec();
    }
    let x_lab: Vec<[f32; 3]> = samples
        .iter()
        .map(|c| {
            srgb_u8_to_lab(
                (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            )
        })
        .collect();
    let fixed: Vec<[f32; 3]> = pal
        .iter()
        .map(|c| srgb_u8_to_lab(c[0], c[1], c[2]))
        .collect();

    let mut d_min = vec![f64::INFINITY; x_lab.len()];
    for (i, xl) in x_lab.iter().enumerate() {
        let mut best = f32::INFINITY;
        for fl in &fixed {
            best = best.min(lab_dist_sq(*xl, *fl));
        }
        d_min[i] = best as f64;
    }

    let mut rng = DetRng::new(0);
    let mut free: Vec<[f32; 3]> = Vec::with_capacity(extra);
    for _ in 0..extra {
        let sum: f64 = d_min.iter().sum();
        if sum <= 1e-12 {
            break;
        }
        let mut target = rng.next_f64() * sum;
        let mut chosen = x_lab.len() - 1;
        for (i, &d2) in d_min.iter().enumerate() {
            target -= d2;
            if target <= 0.0 {
                chosen = i;
                break;
            }
        }
        let c = x_lab[chosen];
        free.push(c);
        for (i, xl) in x_lab.iter().enumerate() {
            let d2 = lab_dist_sq(*xl, c) as f64;
            if d2 < d_min[i] {
                d_min[i] = d2;
            }
        }
    }

    let nf = fixed.len();
    for _ in 0..25 {
        let mut sums = vec![[0.0f64; 3]; free.len()];
        let mut cnts = vec![0usize; free.len()];
        for xl in &x_lab {
            let mut best = 0usize;
            let mut best_d2 = f32::INFINITY;
            for (ci, fl) in fixed.iter().enumerate() {
                let d2 = lab_dist_sq(*xl, *fl);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = ci;
                }
            }
            for (fi, fr) in free.iter().enumerate() {
                let d2 = lab_dist_sq(*xl, *fr);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = nf + fi;
                }
            }
            if best >= nf {
                let j = best - nf;
                sums[j][0] += xl[0] as f64;
                sums[j][1] += xl[1] as f64;
                sums[j][2] += xl[2] as f64;
                cnts[j] += 1;
            }
        }
        let mut moved = 0.0f32;
        for j in 0..free.len() {
            if cnts[j] > 0 {
                let inv = 1.0 / cnts[j] as f64;
                let nc = [
                    (sums[j][0] * inv) as f32,
                    (sums[j][1] * inv) as f32,
                    (sums[j][2] * inv) as f32,
                ];
                moved = moved
                    .max((nc[0] - free[j][0]).abs())
                    .max((nc[1] - free[j][1]).abs())
                    .max((nc[2] - free[j][2]).abs());
                free[j] = nc;
            }
        }
        if moved < 0.2 {
            break;
        }
    }

    let mut out = pal.to_vec();
    let mut seen: HashSet<[u8; 3]> = out.iter().copied().collect();
    for fr in free {
        let rgb = lab_to_srgb_u8(fr);
        if seen.insert(rgb) {
            out.push(rgb);
        }
    }
    out
}

fn snap_view_textures_to_palette(
    textures: &mut [Vec<f32>],
    weights: &[Vec<f32>],
    pal: &[[u8; 3]],
) {
    if pal.is_empty() {
        return;
    }
    let pal_lab: Vec<[f32; 3]> = pal
        .iter()
        .map(|c| srgb_u8_to_lab(c[0], c[1], c[2]))
        .collect();
    let pal_f32: Vec<[f32; 3]> = pal
        .iter()
        .map(|c| [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0])
        .collect();
    let mut cache: HashMap<u32, usize> = HashMap::new();
    for (tex, w) in textures.iter_mut().zip(weights.iter()) {
        for (p, &wt) in w.iter().enumerate() {
            if wt <= 0.0 {
                continue;
            }
            let r = (tex[p * 3].clamp(0.0, 1.0) * 255.0).round() as u8;
            let g = (tex[p * 3 + 1].clamp(0.0, 1.0) * 255.0).round() as u8;
            let b = (tex[p * 3 + 2].clamp(0.0, 1.0) * 255.0).round() as u8;
            let key = ((r as u32) << 16) | ((g as u32) << 8) | b as u32;
            let pi = *cache.entry(key).or_insert_with(|| {
                let lab = srgb_u8_to_lab(r, g, b);
                let mut best = 0usize;
                let mut best_d2 = f32::INFINITY;
                for (i, pl) in pal_lab.iter().enumerate() {
                    let d2 = lab_dist_sq(lab, *pl);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best = i;
                    }
                }
                best
            });
            tex[p * 3] = pal_f32[pi][0];
            tex[p * 3 + 1] = pal_f32[pi][1];
            tex[p * 3 + 2] = pal_f32[pi][2];
        }
    }
}

fn nearest_view_merge(
    textures: &[Vec<f32>],
    weights: &[Vec<f32>],
    hw: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut best_w = vec![0.0f32; hw];
    let mut best_c = vec![0.0f32; hw * 3];
    for (tex, w) in textures.iter().zip(weights.iter()) {
        for p in 0..hw {
            if w[p] > best_w[p] {
                best_w[p] = w[p];
                best_c[p * 3] = tex[p * 3];
                best_c[p * 3 + 1] = tex[p * 3 + 1];
                best_c[p * 3 + 2] = tex[p * 3 + 2];
            }
        }
    }
    (best_c, best_w)
}

// --- UV Texel Surface, Splat-Gap Fill & Head-On Geodesic Flat Fill ---

struct TexelSurface {
    fid: Vec<i32>,            // [h * w], -1 = gutter
    pos: Vec<[f32; 3]>,       // [h * w], 3D point in normalized swizzled mesh frame
    face_normals: Vec<[f32; 3]>,
    welded_faces: Vec<[usize; 3]>,
    n_welded: usize,
}

fn build_texel_surface(
    vtx_pos: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
    tex_res: usize,
) -> Result<TexelSurface, String> {
    let nv = vtx_pos.len();
    let nf = indices.len() / 3;
    let pos_idx: Vec<i32> = indices.iter().map(|&v| v as i32).collect();

    // Rasterize UV triangles directly in glTF UV space (row 0 = v=0, row H-1 = v=1)
    let mut uv_clip = Vec::with_capacity(nv * 4);
    for uv in uvs {
        uv_clip.push(uv[0] * 2.0 - 1.0);
        uv_clip.push(uv[1] * 2.0 - 1.0);
        uv_clip.push(0.0);
        uv_clip.push(1.0);
    }
    let rast = rasterize(&uv_clip, &pos_idx, tex_res, tex_res)?;
    let flat_pos: Vec<f32> = vtx_pos.iter().flat_map(|p| p.iter().copied()).collect();
    let interp_pos = interpolate(
        nv,
        nf,
        3,
        tex_res,
        tex_res,
        &flat_pos,
        &rast.findices,
        &rast.barycentric,
        &pos_idx,
    )?;

    let hw = tex_res * tex_res;
    let mut fid = vec![-1i32; hw];
    let mut pos = vec![[0.0f32; 3]; hw];
    for p in 0..hw {
        let f_raw = rast.findices[p];
        if f_raw > 0 && ((f_raw - 1) as usize) < nf {
            fid[p] = f_raw - 1;
            pos[p] = [interp_pos[p * 3], interp_pos[p * 3 + 1], interp_pos[p * 3 + 2]];
        }
    }

    let mut face_normals = Vec::with_capacity(nf);
    for tri in indices.chunks_exact(3) {
        let a = vtx_pos[tri[0] as usize];
        let b = vtx_pos[tri[1] as usize];
        let c = vtx_pos[tri[2] as usize];
        let cr = cross3f(
            [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
            [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
        );
        face_normals.push(norm3f(cr));
    }

    // Weld coincident 3D vertices (1e-5 precision matching `pipelines._bake_texel_surface`)
    let mut weld_map: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut weld_of = Vec::with_capacity(nv);
    for &p in vtx_pos {
        let key = (
            (p[0] as f64 * 1e5).round() as i64,
            (p[1] as f64 * 1e5).round() as i64,
            (p[2] as f64 * 1e5).round() as i64,
        );
        let next_id = weld_map.len();
        let id = *weld_map.entry(key).or_insert(next_id);
        weld_of.push(id);
    }
    let welded_faces: Vec<[usize; 3]> = indices
        .chunks_exact(3)
        .map(|t| [weld_of[t[0] as usize], weld_of[t[1] as usize], weld_of[t[2] as usize]])
        .collect();

    Ok(TexelSurface {
        fid,
        pos,
        face_normals,
        welded_faces,
        n_welded: weld_map.len(),
    })
}

/// Fill 1-2 texel axis-UV splat pinholes inside seen areas.
fn fill_splat_gaps(tex: &mut [u8], seen: &mut [bool], charts: &[u32], h: usize, w: usize) {
    let hw = h * w;
    // 5x5 morphological closing = dilate(2) -> erode(2)
    let closed = erode_bool(&dilate_bool(seen, h, w, 2), h, w, 2);
    let mut todo = vec![false; hw];
    let mut any = false;
    for p in 0..hw {
        if closed[p] && !seen[p] && charts[p] > 0 {
            todo[p] = true;
            any = true;
        }
    }
    if !any {
        return;
    }
    let offs: &[(isize, isize)] = &[
        (0, 1),
        (0, -1),
        (1, 0),
        (-1, 0),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
        (0, 2),
        (0, -2),
        (2, 0),
        (-2, 0),
    ];
    let mut done = seen.to_vec();
    for _ in 0..2 {
        for &(dy, dx) in offs {
            for y in 0..h {
                let sy = y as isize + dy;
                if sy < 0 || sy >= h as isize {
                    continue;
                }
                for x in 0..w {
                    let p = y * w + x;
                    if !todo[p] {
                        continue;
                    }
                    let sx = x as isize + dx;
                    if sx < 0 || sx >= w as isize {
                        continue;
                    }
                    let sp = sy as usize * w + sx as usize;
                    if seen[sp] && charts[sp] == charts[p] {
                        tex[p * 3] = tex[sp * 3];
                        tex[p * 3 + 1] = tex[sp * 3 + 1];
                        tex[p * 3 + 2] = tex[sp * 3 + 2];
                        done[p] = true;
                        todo[p] = false;
                    }
                }
            }
        }
        seen.copy_from_slice(&done);
    }
}

/// Fast coarse harmonic diffusion guide for unseen regions (1/4 resolution, zero OpenCV Telea).
fn build_smooth_guide(tex: &[u8], known: &[bool], h: usize, w: usize) -> Vec<u8> {
    let sh = (h / 4).max(8);
    let sw = (w / 4).max(8);
    let shw = sh * sw;
    let mut g_known = vec![false; shw];
    let mut g_col = vec![[0.0f32; 3]; shw];

    for sy in 0..sh {
        let y0 = sy * h / sh;
        let y1 = ((sy + 1) * h / sh).max(y0 + 1).min(h);
        for sx in 0..sw {
            let x0 = sx * w / sw;
            let x1 = ((sx + 1) * w / sw).max(x0 + 1).min(w);
            let mut sum = [0.0f32; 3];
            let mut cnt = 0usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = y * w + x;
                    if known[p] {
                        sum[0] += tex[p * 3] as f32;
                        sum[1] += tex[p * 3 + 1] as f32;
                        sum[2] += tex[p * 3 + 2] as f32;
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                let sp = sy * sw + sx;
                g_known[sp] = true;
                g_col[sp] = [sum[0] / cnt as f32, sum[1] / cnt as f32, sum[2] / cnt as f32];
            }
        }
    }
    if !g_known.iter().any(|&b| b) {
        return tex.to_vec();
    }
    // Seed unknown coarse pixels via EDT nearest known, then 24 Jacobi harmonic smoothing passes
    let (_, nearest) = edt_2d(&g_known, sh, sw);
    for sp in 0..shw {
        if !g_known[sp] {
            g_col[sp] = g_col[nearest[sp]];
        }
    }
    let mut next = g_col.clone();
    for _ in 0..24 {
        for y in 0..sh {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(sh - 1);
            for x in 0..sw {
                let sp = y * sw + x;
                if g_known[sp] {
                    continue;
                }
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(sw - 1);
                let c0 = g_col[ym * sw + x];
                let c1 = g_col[yp * sw + x];
                let c2 = g_col[y * sw + xm];
                let c3 = g_col[y * sw + xp];
                next[sp] = [
                    0.25 * (c0[0] + c1[0] + c2[0] + c3[0]),
                    0.25 * (c0[1] + c1[1] + c2[1] + c3[1]),
                    0.25 * (c0[2] + c1[2] + c2[2] + c3[2]),
                ];
            }
        }
        g_col.copy_from_slice(&next);
    }

    // Bilinear upsample back to (h, w)
    let mut out = tex.to_vec();
    for y in 0..h {
        let fy = ((y as f32 + 0.5) * sh as f32 / h as f32 - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let dy = fy - y0 as f32;
        for x in 0..w {
            let p = y * w + x;
            if known[p] {
                continue;
            }
            let fx = ((x as f32 + 0.5) * sw as f32 / w as f32 - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let dx = fx - x0 as f32;
            let c00 = g_col[y0 * sw + x0];
            let c01 = g_col[y0 * sw + x1];
            let c10 = g_col[y1 * sw + x0];
            let c11 = g_col[y1 * sw + x1];
            for ch in 0..3 {
                let v0 = c00[ch] + (c01[ch] - c00[ch]) * dx;
                let v1 = c10[ch] + (c11[ch] - c10[ch]) * dx;
                out[p * 3 + ch] = (v0 + (v1 - v0) * dy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[derive(Copy, Clone)]
struct DijkEntry {
    dist: f32,
    node: usize,
    src_texel: usize,
}
impl PartialEq for DijkEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist
    }
}
impl Eq for DijkEntry {}
impl Ord for DijkEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other.dist.total_cmp(&self.dist)
    }
}
impl PartialOrd for DijkEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// --- Harmonic material fill ---

/// Materials of the harmonic fill: the boundary colours are clustered into this many in CIELAB.
const HARMONIC_MATERIALS: usize = 10;
/// Conjugate-gradient iterations of each harmonic solve (the warm start makes 100 look converged).
const HARMONIC_ITERS: usize = 100;
/// The harmonic fill's graph links UV-island rims meeting in 3D only when their faces' normals agree
/// at least this much: the two sides of a thin shell (a coat and its lining) stay apart.
const HARMONIC_SEAM_COS: f32 = 0.3;

/// The fill graph's free nodes as a symmetric positive (semi-)definite system: the graph Laplacian
/// restricted to them, with their edges to fixed nodes moved to the right-hand side.
struct FreeSystem {
    row_ptr: Vec<usize>,
    cols: Vec<u32>,
    w: Vec<f32>,
    diag: Vec<f32>,
}

impl FreeSystem {
    fn n(&self) -> usize {
        self.diag.len()
    }

    /// Row `i` of `A x` for `k` interleaved columns (`x[i * k + c]`).
    fn row(&self, i: usize, x: &[f32], k: usize, o: &mut [f32]) {
        let d = self.diag[i];
        for c in 0..k {
            o[c] = d * x[i * k + c];
        }
        for e in self.row_ptr[i]..self.row_ptr[i + 1] {
            let j = self.cols[e] as usize;
            let we = self.w[e];
            for c in 0..k {
                o[c] -= we * x[j * k + c];
            }
        }
    }
}

/// Rows per reduction chunk of the CG solver: sums add fixed chunks in order, so results never depend
/// on the thread count.
const CG_CHUNK: usize = 8192;

/// Run `f(first_row, rows, slices, sums)` over `CG_CHUNK`-row chunks of `M` arrays of `k` interleaved
/// columns, in parallel. `f` adds `n_sums * k` partial sums into `sums`; their totals come back.
fn cg_pass<const M: usize, F>(n: usize, k: usize, n_sums: usize, arrays: [&mut [f32]; M], f: F) -> Vec<f64>
where
    F: Fn(usize, usize, &mut [&mut [f32]; M], &mut [f64]) + Sync,
{
    let n_chunks = n.div_ceil(CG_CHUNK);
    let ns = n_sums * k;
    let mut parts = vec![0.0f64; n_chunks * ns];
    let mut chunks = arrays.map(|a| a.chunks_mut(CG_CHUNK * k));
    let mut jobs: Vec<(usize, [&mut [f32]; M], &mut [f64])> = Vec::with_capacity(n_chunks);
    let mut part_it = parts.chunks_mut(ns.max(1));
    for ci in 0..n_chunks {
        let sl: [&mut [f32]; M] = std::array::from_fn(|m| chunks[m].next().expect("cg chunk"));
        let part: &mut [f64] = if ns > 0 { part_it.next().expect("cg part") } else { &mut [] };
        jobs.push((ci * CG_CHUNK, sl, part));
    }
    let nt = super::par::threads().min(n_chunks).max(1);
    let per = n_chunks.div_ceil(nt).max(1);
    std::thread::scope(|s| {
        let f = &f;
        let mut handles = Vec::new();
        while !jobs.is_empty() {
            let rest = jobs.split_off(per.min(jobs.len()));
            let mine = std::mem::replace(&mut jobs, rest);
            handles.push(s.spawn(move || {
                for (r0, mut sl, part) in mine {
                    let rows = (n - r0).min(CG_CHUNK);
                    f(r0, rows, &mut sl, part);
                }
            }));
        }
        for h in handles {
            if let Err(e) = h.join() {
                std::panic::resume_unwind(e);
            }
        }
    });
    let mut acc = vec![0.0f64; ns];
    for ch in parts.chunks(ns.max(1)).take(if ns > 0 { n_chunks } else { 0 }) {
        for (a, v) in acc.iter_mut().zip(ch) {
            *a += v;
        }
    }
    acc
}

/// Jacobi-preconditioned conjugate gradients on `k` columns at once (each its own step sizes), from
/// the warm start in `x`.
fn cg_columns(sys: &FreeSystem, b: &[f32], x: &mut [f32], k: usize, max_iter: usize, tol: f64) {
    let n = sys.n();
    if n == 0 {
        return;
    }
    let inv_d: Vec<f32> = sys.diag.iter().map(|&d| if d > 0.0 { 1.0 / d } else { 0.0 }).collect();
    let mut r = vec![0.0f32; n * k];
    let mut z = vec![0.0f32; n * k];
    // r = b - A x, z = D^-1 r; sums |b|^2, r.r, r.z
    let xs: &[f32] = x;
    let s0 = cg_pass(n, k, 3, [&mut r, &mut z], |r0, rows, [r, z], part| {
        let mut ax = vec![0.0f32; k];
        for i in 0..rows {
            let g = r0 + i;
            sys.row(g, xs, k, &mut ax);
            for c in 0..k {
                let o = i * k + c;
                let bv = b[g * k + c];
                r[o] = bv - ax[c];
                z[o] = r[o] * inv_d[g];
                part[c] += bv as f64 * bv as f64;
                part[k + c] += r[o] as f64 * r[o] as f64;
                part[2 * k + c] += r[o] as f64 * z[o] as f64;
            }
        }
    });
    let bnorm: Vec<f64> = s0[..k].iter().map(|v| v.sqrt().max(1e-12)).collect();
    let mut active: Vec<bool> = (0..k).map(|c| s0[k + c].sqrt() / bnorm[c] > tol).collect();
    let mut rz: Vec<f64> = s0[2 * k..].to_vec();
    let mut p = z.clone();
    let mut q = vec![0.0f32; n * k];
    let mut it_done = 0;
    for _ in 0..max_iter {
        if !active.iter().any(|&a| a) {
            break;
        }
        it_done += 1;
        // q = A p; sums p.q
        let ps: &[f32] = &p;
        let pq = cg_pass(n, k, 1, [&mut q], |r0, rows, [q], part| {
            for i in 0..rows {
                let g = r0 + i;
                let o = &mut q[i * k..(i + 1) * k];
                sys.row(g, ps, k, o);
                for c in 0..k {
                    part[c] += ps[g * k + c] as f64 * o[c] as f64;
                }
            }
        });
        let alpha: Vec<f32> = (0..k)
            .map(|c| if active[c] && pq[c].abs() > 1e-30 { (rz[c] / pq[c]) as f32 } else { 0.0 })
            .collect();
        // x += a p, r -= a q, z = D^-1 r; sums r.r, r.z
        let qs: &[f32] = &q;
        let s1 = cg_pass(n, k, 2, [&mut *x, &mut r, &mut z], |r0, rows, [x, r, z], part| {
            for i in 0..rows {
                let g = r0 + i;
                for c in 0..k {
                    let o = i * k + c;
                    x[o] += alpha[c] * ps[g * k + c];
                    r[o] -= alpha[c] * qs[g * k + c];
                    z[o] = r[o] * inv_d[g];
                    part[c] += r[o] as f64 * r[o] as f64;
                    part[k + c] += r[o] as f64 * z[o] as f64;
                }
            }
        });
        let mut beta = vec![0.0f32; k];
        for c in 0..k {
            if !active[c] {
                continue;
            }
            if s1[c].sqrt() / bnorm[c] <= tol {
                active[c] = false;
                continue;
            }
            beta[c] = if rz[c].abs() > 1e-30 { (s1[k + c] / rz[c]) as f32 } else { 0.0 };
            rz[c] = s1[k + c];
        }
        // p = z + beta p (converged columns keep their direction; their alpha is 0 from now on)
        let zs: &[f32] = &z;
        cg_pass(n, k, 0, [&mut p], |r0, rows, [p], _| {
            for i in 0..rows {
                for c in 0..k {
                    if active[c] {
                        let o = i * k + c;
                        p[o] = zs[(r0 + i) * k + c] + beta[c] * p[o];
                    }
                }
            }
        });
    }
    if std::env::var_os("POLYSPRITE_BAKE_TIMING").is_some() {
        eprintln!("[BAKE-TIMING]       cg {} cols, {} unknowns: {} iterations", k, n, it_done);
    }
}

/// Deterministic k-means (k-means++ seeding) of CIELAB colours.
fn kmeans_lab(pts: &[[f32; 3]], k: usize, iters: usize) -> Vec<[f32; 3]> {
    if pts.is_empty() {
        return Vec::new();
    }
    let k = k.min(pts.len());
    let mut rng = DetRng::new(0x5EED_F111);
    let mut cent = vec![pts[(rng.next_u64() % pts.len() as u64) as usize]];
    let mut d2: Vec<f32> = pts.iter().map(|&q| lab_dist_sq(q, cent[0])).collect();
    while cent.len() < k {
        let total: f64 = d2.iter().map(|&v| v as f64).sum();
        if total <= 1e-9 {
            break;
        }
        let mut t = rng.next_f64() * total;
        let mut pick = pts.len() - 1;
        for (i, &v) in d2.iter().enumerate() {
            t -= v as f64;
            if t <= 0.0 {
                pick = i;
                break;
            }
        }
        cent.push(pts[pick]);
        for (i, &q) in pts.iter().enumerate() {
            d2[i] = d2[i].min(lab_dist_sq(q, pts[pick]));
        }
    }
    let nearest = |q: [f32; 3], cent: &[[f32; 3]]| -> usize {
        let mut best = 0;
        let mut bd = f32::INFINITY;
        for (j, &c) in cent.iter().enumerate() {
            let d = lab_dist_sq(q, c);
            if d < bd {
                bd = d;
                best = j;
            }
        }
        best
    };
    for _ in 0..iters {
        let mut sum = vec![[0.0f64; 3]; cent.len()];
        let mut cnt = vec![0usize; cent.len()];
        for &q in pts {
            let j = nearest(q, &cent);
            for a in 0..3 {
                sum[j][a] += q[a] as f64;
            }
            cnt[j] += 1;
        }
        let mut moved = false;
        for j in 0..cent.len() {
            if cnt[j] > 0 {
                let nc = [
                    (sum[j][0] / cnt[j] as f64) as f32,
                    (sum[j][1] / cnt[j] as f64) as f32,
                    (sum[j][2] / cnt[j] as f64) as f32,
                ];
                if lab_dist_sq(nc, cent[j]) > 1e-4 {
                    moved = true;
                }
                cent[j] = nc;
            }
        }
        if !moved {
            break;
        }
    }
    cent
}

/// Fill the free nodes of the surface graph. Boundary colours (fixed nodes next to free ones) are
/// clustered into materials; each free node joins the material whose harmonic indicator is largest
/// there (diffusion along the surface: the material that surrounds it, not just the nearest texel), then
/// takes a harmonic fill of that material's own boundary colours with edges between materials cut, so
/// neighbouring materials never blend into mud. Returns a colour per node (fixed nodes keep theirs).
fn harmonic_fill(
    tex: &[u8],
    nodes: &[usize],
    adj: &[Vec<(usize, f32)>],
    is_free: &[bool],
    warm_src: &[usize],
    timing: bool,
) -> Vec<[u8; 3]> {
    let (n_mat, iters) = (HARMONIC_MATERIALS, HARMONIC_ITERS);
    let mut stage_t0 = std::time::Instant::now();
    let mut stage = |name: &str| {
        if timing {
            eprintln!("[BAKE-TIMING]     harmonic {:<13} {:>8.1} ms", name, stage_t0.elapsed().as_secs_f64() * 1000.0);
        }
        stage_t0 = std::time::Instant::now();
    };
    let n_nodes = nodes.len();
    let col_of = |p: usize| [tex[p * 3], tex[p * 3 + 1], tex[p * 3 + 2]];
    let mut out: Vec<[u8; 3]> = nodes.iter().map(|&p| col_of(p)).collect();
    // free index
    let mut fidx = vec![u32::MAX; n_nodes];
    let mut free_nodes = Vec::new();
    for ni in 0..n_nodes {
        if is_free[ni] {
            fidx[ni] = free_nodes.len() as u32;
            free_nodes.push(ni);
        }
    }
    let nf = free_nodes.len();
    if nf == 0 {
        return out;
    }
    // materials from the boundary colours
    let mut boundary = Vec::new();
    for ni in 0..n_nodes {
        if !is_free[ni] && adj[ni].iter().any(|&(nj, _)| is_free[nj]) {
            boundary.push(ni);
        }
    }
    if boundary.is_empty() {
        return out;
    }
    let lab_node = |ni: usize| {
        let c = col_of(nodes[ni]);
        srgb_u8_to_lab(c[0], c[1], c[2])
    };
    let stride = (boundary.len() / 60000).max(1);
    let sample: Vec<[f32; 3]> = boundary.iter().step_by(stride).map(|&ni| lab_node(ni)).collect();
    let cent = kmeans_lab(&sample, n_mat, 25);
    let km = cent.len();
    let nearest = |l: [f32; 3]| -> usize {
        let mut best = 0;
        let mut bd = f32::INFINITY;
        for (j, &c) in cent.iter().enumerate() {
            let d = lab_dist_sq(l, c);
            if d < bd {
                bd = d;
                best = j;
            }
        }
        best
    };
    let mut mat = vec![usize::MAX; n_nodes];
    for ni in 0..n_nodes {
        if !is_free[ni] {
            mat[ni] = nearest(lab_node(ni));
        }
    }
    let warm_mat: Vec<usize> = free_nodes
        .iter()
        .map(|&ni| {
            let sp = warm_src[ni];
            let c = if sp < tex.len() / 3 { col_of(sp) } else { col_of(nodes[ni]) };
            nearest(srgb_u8_to_lab(c[0], c[1], c[2]))
        })
        .collect();

    // the system on free nodes; `same` restricts it to edges inside one material
    let build = |same: Option<&[usize]>| -> (FreeSystem, Vec<(usize, usize, f32)>) {
        let mut row_ptr = Vec::with_capacity(nf + 1);
        let mut cols = Vec::new();
        let mut wv = Vec::new();
        let mut diag = Vec::with_capacity(nf);
        let mut fixed = Vec::new(); // (free row, fixed node, weight)
        row_ptr.push(0);
        for (fi, &ni) in free_nodes.iter().enumerate() {
            let mut d = 0.0f32;
            for &(nj, dist) in &adj[ni] {
                if let Some(m) = same {
                    if m[ni] != m[nj] {
                        continue;
                    }
                }
                let we = 1.0 / dist.max(1e-7);
                d += we;
                if is_free[nj] {
                    cols.push(fidx[nj]);
                    wv.push(we);
                } else {
                    fixed.push((fi, nj, we));
                }
            }
            diag.push(d * (1.0 + 1e-6) + 1e-12);
            row_ptr.push(cols.len());
        }
        (FreeSystem { row_ptr, cols, w: wv, diag }, fixed)
    };

    // 1. material indicators, a few columns at a time to bound memory
    stage("materials");
    let (sys, fixed) = build(None);
    if timing {
        eprintln!("[BAKE-TIMING]     harmonic free {} of {} nodes, {} materials", nf, n_nodes, km);
    }
    stage("system");
    let mut best = vec![f32::NEG_INFINITY; nf];
    let mut win: Vec<usize> = warm_mat.clone();
    let chunk = 5usize;
    let mut c0 = 0;
    while c0 < km {
        let k = chunk.min(km - c0);
        let mut b = vec![0.0f32; nf * k];
        for &(fi, nj, we) in &fixed {
            let m = mat[nj];
            if m >= c0 && m < c0 + k {
                b[fi * k + (m - c0)] += we;
            }
        }
        let mut x = vec![0.0f32; nf * k];
        for fi in 0..nf {
            let m = warm_mat[fi];
            if m >= c0 && m < c0 + k {
                x[fi * k + (m - c0)] = 1.0;
            }
        }
        cg_columns(&sys, &b, &mut x, k, iters, 1e-3);
        for fi in 0..nf {
            for c in 0..k {
                let v = x[fi * k + c];
                if v > best[fi] {
                    best[fi] = v;
                    win[fi] = c0 + c;
                }
            }
        }
        c0 += k;
    }
    drop(sys);
    for (fi, &ni) in free_nodes.iter().enumerate() {
        mat[ni] = win[fi];
    }
    stage("indicators");

    // 2. colour within each material
    let (sys, fixed) = build(Some(&mat));
    let mut b = vec![0.0f32; nf * 3];
    for &(fi, nj, we) in &fixed {
        let c = col_of(nodes[nj]);
        for a in 0..3 {
            b[fi * 3 + a] += we * c[a] as f32;
        }
    }
    let mut x = vec![0.0f32; nf * 3];
    for (fi, &ni) in free_nodes.iter().enumerate() {
        let sp = warm_src[ni];
        let c = if sp < tex.len() / 3 { col_of(sp) } else { col_of(nodes[ni]) };
        for a in 0..3 {
            x[fi * 3 + a] = c[a] as f32;
        }
    }
    cg_columns(&sys, &b, &mut x, 3, iters, 1e-3);
    stage("colour");
    for (fi, &ni) in free_nodes.iter().enumerate() {
        out[ni] = [
            x[fi * 3].round().clamp(0.0, 255.0) as u8,
            x[fi * 3 + 1].round().clamp(0.0, 255.0) as u8,
            x[fi * 3 + 2].round().clamp(0.0, 255.0) as u8,
        ];
    }
    out
}

/// Multi-source geodesic surface fill + local-boundary guide + Lab color merge + majority filter.
fn flat_fill_unseen(
    tex: &mut [u8],
    seen_in: &[bool],
    mirrored: Option<&[bool]>,
    src_ok: Option<&[bool]>,
    surf: &TexelSurface,
    h: usize,
    w: usize,
    use_guide: bool,
    use_merge: bool,
    harmonic: bool,
) -> Vec<bool> {
    let timing = std::env::var_os("POLYSPRITE_BAKE_TIMING").is_some();
    let hw = h * w;
    let mut eff_seen = vec![false; hw];
    let mut todo = vec![false; hw];
    let mut filled = vec![false; hw];
    let mut any_todo = false;
    let mut any_seen = false;
    for p in 0..hw {
        let isl = surf.fid[p] >= 0;
        let is_mir = mirrored.map(|m| m[p]).unwrap_or(false);
        let s = (seen_in[p] || (is_mir && isl)) && isl;
        eff_seen[p] = s;
        if isl {
            filled[p] = true;
            if s {
                any_seen = true;
            } else {
                todo[p] = true;
                any_todo = true;
            }
        }
    }
    if !any_todo || !any_seen {
        return filled;
    }

    // FILL-HEADON: copy only from head-on seen (or mirrored) texels. The harmonic fill averages many
    // sources, so it keeps every seen texel.
    let mut base = eff_seen.clone();
    let mut walk = todo.clone();
    if let Some(ok_mask) = src_ok.filter(|_| !harmonic) {
        let mut headon_base = vec![false; hw];
        let mut any_ho = false;
        for p in 0..hw {
            let is_mir = mirrored.map(|m| m[p]).unwrap_or(false);
            if eff_seen[p] && (ok_mask[p] || is_mir) {
                headon_base[p] = true;
                any_ho = true;
            }
        }
        if any_ho {
            base = headon_base;
            for p in 0..hw {
                walk[p] = todo[p] || (eff_seen[p] && !base[p]);
            }
        }
    }

    // Only the rim of `base` can be nearest to an unseen texel along the surface
    let base_er = erode_bool(&base, h, w, 1);
    let src: Vec<bool> = (0..hw).map(|p| base[p] && !base_er[p]).collect();

    // Build face-corner adjacency lookup (faces sharing a welded 3D vertex)
    let nf = surf.welded_faces.len();
    let mut vtx_faces: Vec<Vec<usize>> = vec![Vec::new(); surf.n_welded];
    for (fi, &[a, b, c]) in surf.welded_faces.iter().enumerate() {
        vtx_faces[a].push(fi);
        vtx_faces[b].push(fi);
        vtx_faces[c].push(fi);
    }
    let mut adj_set: HashSet<u64> = HashSet::new();
    for flist in &vtx_faces {
        for &fa in flist {
            for &fb in flist {
                adj_set.insert((fa as u64) * (nf as u64) + (fb as u64));
            }
        }
    }
    let linked = |fa: i32, fb: i32| -> bool {
        if fa < 0 || fb < 0 {
            return false;
        }
        if fa == fb {
            return true;
        }
        adj_set.contains(&((fa as u64) * (nf as u64) + (fb as u64)))
    };

    // Index graph nodes (`walk | src`)
    let mut nid = vec![-1i32; hw];
    let mut nodes = Vec::new();
    for p in 0..hw {
        if walk[p] || src[p] {
            nid[p] = nodes.len() as i32;
            nodes.push(p);
        }
    }
    let n_nodes = nodes.len();
    let seam_cos = if harmonic { HARMONIC_SEAM_COS } else { -0.5 };
    let mut adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_nodes];
    let mut step_lens = Vec::new();

    // UV 8-connected surface edges
    let uv_dirs: &[(isize, isize)] = &[(0, 1), (1, 0), (1, 1), (1, -1)];
    for (ni, &p) in nodes.iter().enumerate() {
        let y = (p / w) as isize;
        let x = (p % w) as isize;
        let fa = surf.fid[p];
        let pa = surf.pos[p];
        for &(dy, dx) in uv_dirs {
            let ny = y + dy;
            let nx = x + dx;
            if ny < 0 || ny >= h as isize || nx < 0 || nx >= w as isize {
                continue;
            }
            let q = ny as usize * w + nx as usize;
            let nj = nid[q];
            if nj < 0 || !linked(fa, surf.fid[q]) {
                continue;
            }
            let pb = surf.pos[q];
            let d = ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2))
                .sqrt()
                + 1e-7;
            adj[ni].push((nj as usize, d));
            adj[nj as usize].push((ni, d));
            step_lens.push(d);
        }
    }

    // Seam edges across UV island rims meeting in 3D
    if !step_lens.is_empty() {
        let mid = step_lens.len() / 2;
        let (_, med, _) = step_lens.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let texel_step = *med as f64;
        if texel_step > 0.0 {
            let isl: Vec<bool> = surf.fid.iter().map(|&f| f >= 0).collect();
            let isl_er = erode_bool(&isl, h, w, 1);
            let mut rim_nodes = Vec::new();
            let mut rim_pts = Vec::new();
            for (ni, &p) in nodes.iter().enumerate() {
                if !isl_er[p] {
                    rim_nodes.push((ni, p));
                    let q = surf.pos[p];
                    rim_pts.push([q[0] as f64, q[1] as f64, q[2] as f64]);
                }
            }
            if rim_nodes.len() > 1 {
                let rim_tree = symfill::KdTree3::build(&rim_pts);
                let seam_r = 2.5 * texel_step;
                let mut nb = Vec::new();
                for (idx_a, &(ni, pa_idx)) in rim_nodes.iter().enumerate() {
                    let fa = surf.fid[pa_idx];
                    let fna = surf.face_normals[fa as usize];
                    rim_tree.radius_query(rim_pts[idx_a], seam_r, &mut nb);
                    for &idx_b in &nb {
                        if idx_b <= idx_a {
                            continue;
                        }
                        let (nj, pb_idx) = rim_nodes[idx_b];
                        let fb = surf.fid[pb_idx];
                        if fa == fb || !linked(fa, fb) {
                            continue;
                        }
                        if dot3f(fna, surf.face_normals[fb as usize]) <= seam_cos {
                            continue;
                        }
                        let pa = surf.pos[pa_idx];
                        let pb = surf.pos[pb_idx];
                        let d = ((pa[0] - pb[0]).powi(2)
                            + (pa[1] - pb[1]).powi(2)
                            + (pa[2] - pb[2]).powi(2))
                        .sqrt()
                            + 1e-7;
                        adj[ni].push((nj, d));
                        adj[nj].push((ni, d));
                    }
                }
            }
        }
    }

    // Multi-source Dijkstra from all `src` nodes
    let mut dist = vec![f32::INFINITY; n_nodes];
    let mut source_texel = vec![usize::MAX; n_nodes];
    let mut heap = BinaryHeap::new();
    for (ni, &p) in nodes.iter().enumerate() {
        if src[p] {
            dist[ni] = 0.0;
            source_texel[ni] = p;
            heap.push(DijkEntry {
                dist: 0.0,
                node: ni,
                src_texel: p,
            });
        }
    }
    while let Some(DijkEntry {
        dist: d,
        node: u,
        src_texel: st,
    }) = heap.pop()
    {
        if d > dist[u] {
            continue;
        }
        for &(v, w_e) in &adj[u] {
            let nd = d + w_e;
            if nd < dist[v] {
                dist[v] = nd;
                source_texel[v] = st;
                heap.push(DijkEntry {
                    dist: nd,
                    node: v,
                    src_texel: st,
                });
            }
        }
    }

    // Collect `todo` texels and apply 3D normal-aware KD-tree fallback for unreachable islands
    let mut qi_all = Vec::new();
    let mut pick_all = Vec::new();
    let mut unreached = Vec::new();
    for (ni, &p) in nodes.iter().enumerate() {
        if todo[p] {
            let idx_in_q = qi_all.len();
            qi_all.push(p);
            let s = source_texel[ni];
            pick_all.push(s);
            if s == usize::MAX {
                unreached.push(idx_in_q);
            }
        }
    }

    if !unreached.is_empty() {
        let mut src_idx_list = Vec::new();
        let mut src_pts = Vec::new();
        for p in 0..hw {
            if src[p] {
                src_idx_list.push(p);
                let q = surf.pos[p];
                src_pts.push([q[0] as f64, q[1] as f64, q[2] as f64]);
            }
        }
        if !src_pts.is_empty() {
            let tree = symfill::KdTree3::build(&src_pts);
            let k_q = 16usize.min(src_pts.len());
            let mut knn = Vec::with_capacity(k_q);
            let min_cos = 100.0f32.to_radians().cos();
            for &qi_pos in &unreached {
                let p = qi_all[qi_pos];
                let q = surf.pos[p];
                let fn_p = surf.face_normals[surf.fid[p] as usize];
                tree.nearest_k([q[0] as f64, q[1] as f64, q[2] as f64], k_q, &mut knn);
                let mut chosen = src_idx_list[knn[0].1];
                for &(_, sj) in &knn {
                    let sp = src_idx_list[sj];
                    if dot3f(fn_p, surf.face_normals[surf.fid[sp] as usize]) >= min_cos {
                        chosen = sp;
                        break;
                    }
                }
                pick_all[qi_pos] = chosen;
            }
        }
    }

    let mut cols: Vec<[u8; 3]> = pick_all
        .iter()
        .map(|&sp| {
            if sp < hw {
                [tex[sp * 3], tex[sp * 3 + 1], tex[sp * 3 + 2]]
            } else {
                [128, 128, 128]
            }
        })
        .collect();

    if harmonic {
        // Warm start of every free node: its geodesic source.
        let mut warm_src = vec![usize::MAX; n_nodes];
        for (ni, &p) in nodes.iter().enumerate() {
            if walk[p] {
                warm_src[ni] = source_texel[ni];
            }
        }
        for (qi_pos, &p) in qi_all.iter().enumerate() {
            warm_src[nid[p] as usize] = pick_all[qi_pos];
        }
        let is_free: Vec<bool> = nodes.iter().map(|&p| walk[p]).collect();
        let out = harmonic_fill(tex, &nodes, &adj, &is_free, &warm_src, timing);
        for &p in &qi_all {
            let c = out[nid[p] as usize];
            tex[p * 3..p * 3 + 3].copy_from_slice(&c);
        }
        return filled;
    }

    // Local-boundary smooth guide snap per 8-connected unseen component
    if use_guide {
        let mut g_known = eff_seen.clone();
        if let Some(ok_mask) = src_ok {
            for p in 0..hw {
                let is_mir = mirrored.map(|m| m[p]).unwrap_or(false);
                if g_known[p] && !ok_mask[p] && !is_mir {
                    g_known[p] = false;
                }
            }
        }
        if g_known.iter().any(|&b| b) {
            let guide = build_smooth_guide(tex, &g_known, h, w);
            let (n_cc, cc_map, _) = connected_components_8(&todo, h, w);
            let mut comp_members: Vec<Vec<usize>> = vec![Vec::new(); n_cc];
            for (qi_pos, &p) in qi_all.iter().enumerate() {
                comp_members[cc_map[p] as usize].push(qi_pos);
            }
            for members in comp_members.iter().skip(1) {
                if members.is_empty() {
                    continue;
                }
                let mut counts: HashMap<u32, usize> = HashMap::new();
                for &qi_pos in members {
                    let c = cols[qi_pos];
                    let k = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | c[2] as u32;
                    *counts.entry(k).or_insert(0) += 1;
                }
                let mut ranked: Vec<(u32, usize)> = counts.into_iter().collect();
                // `counts` iterates in a per-process random order, so ties need a fixed rule. Higher
                // colour key first.
                ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
                ranked.truncate(16);
                let cands: Vec<[u8; 3]> = ranked
                    .iter()
                    .map(|&(k, _)| [((k >> 16) & 255) as u8, ((k >> 8) & 255) as u8, (k & 255) as u8])
                    .collect();
                if cands.len() == 1 {
                    for &qi_pos in members {
                        cols[qi_pos] = cands[0];
                    }
                } else {
                    let cands_lab: Vec<[f32; 3]> = cands
                        .iter()
                        .map(|c| srgb_u8_to_lab(c[0], c[1], c[2]))
                        .collect();
                    for &qi_pos in members {
                        let p = qi_all[qi_pos];
                        let gl = srgb_u8_to_lab(guide[p * 3], guide[p * 3 + 1], guide[p * 3 + 2]);
                        let mut best = 0usize;
                        let mut best_d2 = f32::INFINITY;
                        for (ci, cl) in cands_lab.iter().enumerate() {
                            let d2 = lab_dist_sq(gl, *cl);
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best = ci;
                            }
                        }
                        cols[qi_pos] = cands[best];
                    }
                }
            }
        }
    }

    // CIELAB color merge (`tol = 6.0`) + categorical majority filter (`win = 15, iters = 2, min_area = 64`)
    if use_merge && !cols.is_empty() {
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for &c in &cols {
            let k = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | c[2] as u32;
            *counts.entry(k).or_insert(0) += 1;
        }
        let mut ranked: Vec<(u32, usize)> = counts.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut leaders: Vec<[u8; 3]> = Vec::new();
        let mut leaders_lab: Vec<[f32; 3]> = Vec::new();
        let mut key_to_lead: HashMap<u32, i32> = HashMap::new();
        let tol_sq = 6.0f32 * 6.0;
        for (k, _) in ranked {
            let rgb = [((k >> 16) & 255) as u8, ((k >> 8) & 255) as u8, (k & 255) as u8];
            let lab = srgb_u8_to_lab(rgb[0], rgb[1], rgb[2]);
            let mut best = None;
            let mut best_d2 = f32::INFINITY;
            for (li, ll) in leaders_lab.iter().enumerate() {
                let d2 = lab_dist_sq(lab, *ll);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = Some(li);
                }
            }
            if let Some(li) = best {
                if best_d2 <= tol_sq {
                    key_to_lead.insert(k, li as i32);
                    continue;
                }
            }
            let li = leaders.len() as i32;
            leaders.push(rgb);
            leaders_lab.push(lab);
            key_to_lead.insert(k, li);
        }

        let mut lbl_map = vec![-1i32; hw];
        for (qi_pos, &p) in qi_all.iter().enumerate() {
            let c = cols[qi_pos];
            let k = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | c[2] as u32;
            lbl_map[p] = key_to_lead[&k];
        }

        // Per-component 15x15 majority vote (2 passes)
        let (n_cc, cc_map, cc_areas) = connected_components_8(&todo, h, w);
        let rad = 7usize;
        for cid in 1..n_cc {
            if cc_areas[cid] < 64 {
                continue;
            }
            let (mut y0, mut y1, mut x0, mut x1) = (h, 0usize, w, 0usize);
            for y in 0..h {
                for x in 0..w {
                    if cc_map[y * w + x] as usize == cid {
                        y0 = y0.min(y);
                        y1 = y1.max(y + 1);
                        x0 = x0.min(x);
                        x1 = x1.max(x + 1);
                    }
                }
            }
            let by0 = y0.saturating_sub(rad);
            let by1 = (y1 + rad).min(h);
            let bx0 = x0.saturating_sub(rad);
            let bx1 = (x1 + rad).min(w);
            let sh = by1 - by0;
            let sw = bx1 - bx0;
            let mut sub = vec![-1i32; sh * sw];
            let mut sub_m = vec![false; sh * sw];
            for y in 0..sh {
                for x in 0..sw {
                    let gp = (by0 + y) * w + (bx0 + x);
                    sub[y * sw + x] = lbl_map[gp];
                    sub_m[y * sw + x] = cc_map[gp] as usize == cid;
                }
            }
            for _ in 0..2 {
                let mut uniq_labs: Vec<i32> = Vec::new();
                for i in 0..sub.len() {
                    if sub_m[i] && sub[i] >= 0 && !uniq_labs.contains(&sub[i]) {
                        uniq_labs.push(sub[i]);
                    }
                }
                if uniq_labs.len() < 2 {
                    break;
                }
                let mut best_v = vec![-1.0f32; sh * sw];
                let mut arg = sub.clone();
                let mut ind = vec![0.0f32; sh * sw];
                for &l in &uniq_labs {
                    for i in 0..sub.len() {
                        ind[i] = if sub_m[i] && sub[i] == l { 1.0 } else { 0.0 };
                    }
                    let votes = box_sum_2d(&ind, sh, sw, rad);
                    for i in 0..sub.len() {
                        if sub_m[i] && votes[i] > best_v[i] {
                            best_v[i] = votes[i];
                            arg[i] = l;
                        }
                    }
                }
                sub = arg;
            }
            for y in 0..sh {
                for x in 0..sw {
                    if sub_m[y * sw + x] {
                        lbl_map[(by0 + y) * w + (bx0 + x)] = sub[y * sw + x];
                    }
                }
            }
        }

        for (qi_pos, &p) in qi_all.iter().enumerate() {
            let l = lbl_map[p];
            if l >= 0 && (l as usize) < leaders.len() {
                cols[qi_pos] = leaders[l as usize];
            }
        }
    }

    for (qi_pos, &p) in qi_all.iter().enumerate() {
        tex[p * 3] = cols[qi_pos][0];
        tex[p * 3 + 1] = cols[qi_pos][1];
        tex[p * 3 + 2] = cols[qi_pos][2];
    }
    filled
}

// --- Full Multi-View Texture Baker (`MeshRender.back_project` + `PipelineManager.bake_texture`) ---

/// Full 2048px multi-view texture bake with exact `MeshRender` frustum, projection guards,
/// view-palette support, `symfill`, head-on geodesic flat fill,
/// Voronoi UV gutter bleed, smooth normal recompute, and `bake_seen` mask generation.
/// Reads the low-poly mesh from `lp_glb` and writes the baked one to `dst_glb` (`bake_views_mesh`
/// does the work on data).
pub fn bake_views_full(
    lp_glb: &Path,
    views_to_bake: &[RgbImage],
    painted_orig: Option<&[RgbImage]>,
    depth_maps: Option<&[GrayImage]>,
    views: &[(f32, f32)],
    view_weights: &[f32],
    cfg: &BakeConfig,
    dst_glb: &Path,
) -> Result<BakeOutput, String> {
    let mesh = read_glb_file(lp_glb)?;
    let (out, glb) = bake_views_mesh(mesh, views_to_bake, painted_orig, depth_maps, views, view_weights, cfg)?;
    if let Some(parent) = dst_glb.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {}", e))?;
    }
    std::fs::write(dst_glb, glb).map_err(|e| format!("write {}: {}", dst_glb.display(), e))?;
    Ok(out)
}

/// `bake_views_full` on data: the low-poly mesh in (with UVs), the bake outputs and the baked mesh's
/// GLB bytes out (the bytes `bake_views_full` writes).
pub fn bake_views_mesh(
    mut mesh: MeshData,
    views_to_bake: &[RgbImage],
    painted_orig: Option<&[RgbImage]>,
    depth_maps: Option<&[GrayImage]>,
    views: &[(f32, f32)],
    view_weights: &[f32],
    cfg: &BakeConfig,
) -> Result<(BakeOutput, Vec<u8>), String> {
    // `POLYSPRITE_BAKE_TIMING=1` prints how long each stage took.
    let timing = std::env::var_os("POLYSPRITE_BAKE_TIMING").is_some();
    let mut stage_t0 = std::time::Instant::now();
    let mut stage = |name: &str| {
        if timing {
            eprintln!("[BAKE-TIMING] {:<22} {:>8.1} ms", name, stage_t0.elapsed().as_secs_f64() * 1000.0);
        }
        stage_t0 = std::time::Instant::now();
    };
    if mesh.uvs.len() != mesh.positions.len() {
        return Err("Low-poly mesh has no UVs — unwrap before baking.".to_string());
    }

    let n_views = views_to_bake.len().min(views.len());
    if n_views == 0 {
        return Err("No views provided to bake.".to_string());
    }

    let frame = cfg
        .layout_frame
        .unwrap_or_else(|| compute_layout_frame(&mesh.positions));
    let vtx_pos = normalized_swizzled_verts(&mesh.positions, frame);
    let pos_idx: Vec<i32> = mesh.indices.iter().map(|&v| v as i32).collect();
    let flat_uv: Vec<f32> = mesh.uvs.iter().flat_map(|u| u.iter().copied()).collect();
    let nv = vtx_pos.len();
    let nf = mesh.indices.len() / 3;
    let tex_res = cfg.tex_res.max(64);
    let bake_size = cfg.bake_size.max(64);
    let hw_tex = tex_res * tex_res;

    // Optional REFINE-GUARD before upscaling
    let guarded_views: Vec<RgbImage> = if cfg.refine_guard {
        if let (Some(orig), Some(deps)) = (painted_orig, depth_maps) {
            if orig.len() >= n_views && deps.len() >= n_views {
                guard_refine_drift(&views_to_bake[..n_views], &orig[..n_views], &deps[..n_views], 20.0, 3, 4)
            } else {
                views_to_bake[..n_views].to_vec()
            }
        } else {
            views_to_bake[..n_views].to_vec()
        }
    } else {
        views_to_bake[..n_views].to_vec()
    };

    stage("refine guard");
    let guarded_views: Vec<RgbImage> = match depth_maps {
        Some(deps) if cfg.leak_fix && deps.len() >= n_views => std::thread::scope(|s| {
            let jobs: Vec<_> = guarded_views
                .iter()
                .zip(deps)
                .map(|(v, dm)| s.spawn(move || clean_view_leaks(v, dm)))
                .collect();
            jobs.into_iter().map(|j| j.join().expect("leak fix thread")).collect()
        }),
        _ => guarded_views,
    };
    stage("leak fix");
    // Build UV texel surface once (needed for chart mask, symfill, flat fill, and bake_seen)
    let surf = build_texel_surface(&vtx_pos, &mesh.uvs, &mesh.indices, tex_res)?;

    stage("texel surface");
    let unreliable_k = ((2.0 / 512.0) * bake_size as f32) as usize;
    let occ_rad = ((6.0 * bake_size as f32 / 2048.0).round() as usize).max(3);

    // Views are independent, so each one is projected on its own thread. A view returns its
    // texture, its weight map and (when head-on fill is on) its per-texel head-on score.
    type ViewBake = (Vec<f32>, Vec<f32>, Option<Vec<f32>>);
    let bake_one_view = |vi: usize| -> Result<ViewBake, String> {
        let mut headon: Option<Vec<f32>> = None;
        let (elev, azim) = views[vi];
        let vw_weight = view_weights
            .get(vi)
            .copied()
            .or_else(|| CANONICAL_6_WEIGHTS.get(vi).copied())
            .unwrap_or(0.08);

        let up = upscale_view(&guarded_views[vi], bake_size as u32);
        let depth_pil = depth_maps.and_then(|d| d.get(vi));
        let bg_mask = if cfg.bg_guard {
            depth_pil.and_then(|d| view_bg_mask(&up, d))
        } else {
            None
        };
        let (prepped, hp_src_depth, hp_interior) = if let Some(d) = depth_pil {
            let (img, sd, interior) = dilate_view_fg(&up, d, 3, 16.0, bg_mask.as_deref());
            (img, Some(sd), Some(interior))
        } else {
            (up, None, None)
        };
        let ramp = if cfg.edge_trust || cfg.fill_headon {
            depth_pil.and_then(|d| {
                view_edge_trust(d, bake_size, bake_size, cfg.edge_band, cfg.edge_floor)
            })
        } else {
            None
        };

        // Back-project in exact MeshRender frustum (weld UV-seam vertices so view weights stay
        // continuous across UV chart borders)
        let (pos_clip, pos_cam3, depth_vtx) = project_mesh_render_view(&vtx_pos, elev, azim);
        let cam_nrm = compute_welded_mean_vertex_normals(&pos_cam3, &mesh.indices);
        let flat_cam_nrm: Vec<f32> = cam_nrm.iter().flat_map(|n| n.iter().copied()).collect();

        let blob = render_view_fused(
            0, // backproject mode
            bake_size,
            bake_size,
            nv,
            nf,
            nv,
            &pos_clip,
            &pos_idx,
            &pos_idx,
            &flat_cam_nrm,
            &flat_uv,
            &depth_vtx,
        )?;

        let n_pix = bake_size * bake_size;
        let vis = &blob[..n_pix];
        let cos_bytes = &blob[n_pix..n_pix + n_pix * 4];
        let dep_bytes = &blob[n_pix + n_pix * 4..n_pix + n_pix * 8];
        let uv_bytes = &blob[n_pix + n_pix * 8..n_pix + n_pix * 16];

        let mut cos_2d = vec![0.0f32; n_pix];
        let mut depth_2d = vec![0.0f32; n_pix];
        let mut d_min = f32::INFINITY;
        let mut d_max = f32::NEG_INFINITY;
        let mut any_fg = false;
        for p in 0..n_pix {
            cos_2d[p] = f32::from_le_bytes(cos_bytes[p * 4..p * 4 + 4].try_into().unwrap());
            let d = f32::from_le_bytes(dep_bytes[p * 4..p * 4 + 4].try_into().unwrap());
            depth_2d[p] = d;
            if vis[p] > 0 {
                any_fg = true;
                d_min = d_min.min(d);
                d_max = d_max.max(d);
            }
        }
        if !any_fg {
            d_min = 0.0;
            d_max = 1.0;
        }
        let d_span = (d_max - d_min).max(1e-6);

        let mut depth_u8 = vec![0u8; n_pix];
        let mut depth_norm = vec![0.0f32; n_pix];
        let mut d_valid_hi = vec![-1e4f32; n_pix];
        let mut vis_inv = vec![0.0f32; n_pix];
        for p in 0..n_pix {
            if vis[p] > 0 {
                let dn = (depth_2d[p] - d_min) / d_span;
                depth_norm[p] = dn;
                d_valid_hi[p] = dn;
                depth_u8[p] = (dn.clamp(0.0, 1.0) * 255.0) as u8;
            } else {
                vis_inv[p] = 1.0;
            }
        }

        // Grazing angle cut + smoothstep feather. When view 0 has an explicit weight boost (> 1.0),
        // widen its grazing cutoff smoothly up to 82 deg so curved front surfaces do not drop to 0.0
        // at 65 deg and hand off to side views.
        let view_angle_deg = if vi == 0 && vw_weight > 1.0 {
            let t = ((vw_weight - 1.0) / 7.0).clamp(0.0, 1.0);
            cfg.angle_deg + t * (82.0 - cfg.angle_deg).max(0.0)
        } else {
            cfg.angle_deg
        };
        let v_cos_thres = view_angle_deg.to_radians().cos();
        let v_cos_hi = (view_angle_deg - cfg.feather_deg).max(0.0).to_radians().cos();
        if cfg.feather_deg > 0.0 {
            let denom = (v_cos_hi - v_cos_thres).max(1e-6);
            for c in &mut cos_2d {
                let t = ((*c - v_cos_thres) / denom).clamp(0.0, 1.0);
                *c *= t * t * (3.0 - 2.0 * t);
            }
        } else {
            for c in &mut cos_2d {
                if *c < v_cos_thres {
                    *c = 0.0;
                }
            }
        }

        // Depth-Canny + silhouette + occlusion-cliff guards
        let sketch_u8 = canny_u8(&depth_u8, bake_size, bake_size, 30.0, 80.0);
        let sketch_f: Vec<f32> = sketch_u8.iter().map(|&v| v as f32 / 255.0).collect();

        let vis_sum5 = box_sum_2d(&vis_inv, bake_size, bake_size, 2);
        let edge_sum5 = box_sum_2d(&sketch_f, bake_size, bake_size, 2);
        let nb_max = dilate_f32(&d_valid_hi, bake_size, bake_size, 1, -1e4);
        let cliff_occ: Vec<bool> = (0..n_pix)
            .map(|p| vis[p] > 0 && (nb_max[p] - depth_norm[p]) > 0.12)
            .collect();
        let d_occ_hi = dilate_f32(&d_valid_hi, bake_size, bake_size, occ_rad, -1e4);
        let cliff_band = dilate_bool(&cliff_occ, bake_size, bake_size, occ_rad);

        let occ_u = box_sum_2d(&vis_inv, bake_size, bake_size, unreliable_k);
        let edge_u = box_sum_2d(&sketch_f, bake_size, bake_size, unreliable_k);
        let k_area = ((unreliable_k * 2 + 1) * (unreliable_k * 2 + 1)) as f32;

        // Two-sided HP-vs-LP depth agreement check: aligns LP normalized depth to the HP layout
        // depth map and rejects pixels where coarse LP geometry overhangs onto a surface behind it
        // or is recessed behind an occluding HP surface.
        const DEPTH_MISMATCH_TOL: f32 = 0.07;
        let depth_affine = match (&hp_src_depth, &hp_interior) {
            (Some(hp_d), Some(hp_int)) => {
                fit_depth_affine(vis, &depth_norm, hp_int, hp_d, bake_size)
            }
            _ => None,
        };

        let raw_rgb = prepped.as_raw();
        let has_bg = bg_mask.is_some();
        let has_ramp = ramp.is_some();
        let n_ch = 4 + usize::from(has_bg) + usize::from(has_ramp); // RGB + cos + optional bg + optional ramp
        let mut coords = Vec::with_capacity(n_pix);
        let mut packed = Vec::with_capacity(n_pix * n_ch);

        for p in 0..n_pix {
            if vis[p] == 0 {
                continue;
            }
            let bad_occ = cliff_band[p] && (d_occ_hi[p] - depth_norm[p]) > 0.08;
            let depth_mismatch = if let (Some(ref hp_d), Some((da, db))) = (&hp_src_depth, depth_affine) {
                let hd = hp_d[p];
                hd < 0.0 || ((da * depth_norm[p] + db) - hd).abs() > DEPTH_MISMATCH_TOL
            } else {
                false
            };
            let hard_guard = vis_sum5[p] == 0.0 && edge_sum5[p] == 0.0 && !bad_occ && !depth_mismatch;
            if !hard_guard {
                continue;
            }
            let vis_final = if cfg.feather_deg > 0.0 {
                let vs = (1.0 - occ_u[p] / k_area).clamp(0.0, 1.0);
                let es = (1.0 - edge_u[p] / k_area).clamp(0.0, 1.0);
                vs * es
            } else if occ_u[p] == 0.0 && edge_u[p] == 0.0 {
                1.0
            } else {
                0.0
            };
            if vis_final <= 1e-3 {
                continue;
            }
            let u = f32::from_le_bytes(uv_bytes[p * 8..p * 8 + 4].try_into().unwrap());
            let v = f32::from_le_bytes(uv_bytes[p * 8 + 4..p * 8 + 8].try_into().unwrap());
            if !u.is_finite() || !v.is_finite() {
                continue;
            }
            let c_eff = cos_2d[p] * vis_final;
            coords.push(v.clamp(0.0, 1.0));
            coords.push(u.clamp(0.0, 1.0));
            packed.push(raw_rgb[p * 3] as f32 / 255.0);
            packed.push(raw_rgb[p * 3 + 1] as f32 / 255.0);
            packed.push(raw_rgb[p * 3 + 2] as f32 / 255.0);
            packed.push(c_eff);
            if let Some(ref bm) = bg_mask {
                packed.push(if bm[p] { 1.0 } else { 0.0 });
            }
            if let Some(ref rm) = ramp {
                packed.push(rm[p]);
            }
        }

        let mut pt = vec![0.0f32; hw_tex * 3];
        let mut pw = vec![0.0f32; hw_tex];
        if !coords.is_empty() {
            let n_pts = coords.len() / 2;
            let splatted = splat2d(tex_res, tex_res, n_pts, n_ch, &coords, &packed)?;
            let bg_ch = 4usize;
            let ramp_ch = 4 + usize::from(has_bg);
            if cfg.fill_headon && has_ramp && headon.is_none() {
                headon = Some(vec![0.0f32; hw_tex]);
            }
            for p in 0..hw_tex {
                let base = p * n_ch;
                pt[p * 3] = splatted[base];
                pt[p * 3 + 1] = splatted[base + 1];
                pt[p * 3 + 2] = splatted[base + 2];
                let mut pcm = splatted[base + 3];
                if has_bg && splatted[base + bg_ch] > 0.05 {
                    pcm = 0.0;
                }
                let rt = if has_ramp {
                    splatted[base + ramp_ch].clamp(0.0, 1.0)
                } else {
                    1.0
                };
                if cfg.fill_headon && has_ramp {
                    if let Some(ref mut ho) = headon {
                        ho[p] = pcm * rt;
                    }
                }
                let et = if cfg.edge_trust && has_ramp { rt } else { 1.0 };
                pw[p] = vw_weight * pcm.powf(cfg.cos_exp) * et;
            }
        }
        Ok((pt, pw, headon))
    };

    // Each view holds a few hundred MB of full-resolution temporaries, so the default cap is 4.
    let bake_threads = std::env::var("POLYSPRITE_BAKE_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| super::par::threads().min(4));
    let mut textures: Vec<Vec<f32>> = Vec::with_capacity(n_views);
    let mut cos_maps: Vec<Vec<f32>> = Vec::with_capacity(n_views);
    let mut headon: Option<Vec<f32>> = None;
    for res in super::par::par_map(n_views, bake_threads, &bake_one_view) {
        let (pt, pw, view_headon) = res?;
        if let Some(vh) = view_headon {
            // Folded in view order, starting from zero, exactly as the serial loop did.
            let ho = headon.get_or_insert_with(|| vec![0.0f32; hw_tex]);
            for (h, &v) in ho.iter_mut().zip(vh.iter()) {
                *h = h.max(v);
            }
        }
        textures.push(pt);
        cos_maps.push(pw);
    }

    stage("project views");
    // View palette fitting & optional pre-merge view snap
    let used_pal: Option<Vec<[u8; 3]>> = if let Some(ref vp) = cfg.view_palette {
        if !vp.is_empty() {
            if cfg.view_palette_extra > 0 {
                Some(extend_palette_from_views(
                    &textures,
                    &cos_maps,
                    vp,
                    cfg.view_palette_extra,
                ))
            } else {
                Some(vp.clone())
            }
        } else {
            None
        }
    } else if cfg.view_palette_auto > 0 {
        Some(views_kmeans_palette(&textures, &cos_maps, cfg.view_palette_auto))
    } else {
        None
    };

    if let Some(ref pal) = used_pal {
        if cfg.snap_views {
            snap_view_textures_to_palette(&mut textures, &cos_maps, pal);
        }
    }

    // Down-weight the top and bottom views (pole_weight)
    if (cfg.pole_weight - 1.0).abs() > 1e-6 {
        for (vi, wv) in cos_maps.iter_mut().enumerate() {
            if vi < views.len() && views[vi].0.abs() >= 89.0 {
                for w in wv.iter_mut() {
                    *w *= cfg.pole_weight;
                }
            }
        }
    }

    stage("view palette");

    // Merge views (feathered outlier-guarded `fast_bake_merge` or hard-seam `nearest`)
    let (merged, trust) = if cfg.seam_mode.eq_ignore_ascii_case("nearest") {
        nearest_view_merge(&textures, &cos_maps, hw_tex)
    } else {
        let mut flat_tex = Vec::with_capacity(n_views * hw_tex * 3);
        let mut flat_w = Vec::with_capacity(n_views * hw_tex);
        for vi in 0..n_views {
            flat_tex.extend_from_slice(&textures[vi]);
            flat_w.extend_from_slice(&cos_maps[vi]);
        }
        fast_bake_merge(n_views, hw_tex, 3, &flat_tex, &flat_w)?
    };

    let mut seen: Vec<bool> = trust.iter().map(|&t| t > 1e-8).collect();
    let round_snap = used_pal.is_some() && cfg.snap_views;
    let mut tex_u8 = vec![0u8; hw_tex * 3];
    for p in 0..hw_tex * 3 {
        let v = (merged[p] * 255.0).clamp(0.0, 255.0);
        tex_u8[p] = if round_snap { v.round() as u8 } else { v as u8 };
    }

    stage("merge views");
    // Chart-aware speckle strip
    let uv_valid: Vec<bool> = surf.fid.iter().map(|&f| f >= 0).collect();
    let (chart_num, chart_labels, chart_areas) =
        connected_components_8(&uv_valid, tex_res, tex_res);
    let mut baked_per_chart = vec![0usize; chart_num];
    for p in 0..hw_tex {
        if uv_valid[p] && seen[p] {
            baked_per_chart[chart_labels[p] as usize] += 1;
        }
    }
    let scale_area = (tex_res as f32 / 2048.0).powi(2);
    let min_chart_area = ((256.0 * scale_area).round() as usize).max(64);
    let min_speckle_area = ((24.0 * scale_area).round() as usize).max(6);
    let eligible_chart: Vec<bool> = (0..chart_num)
        .map(|c| {
            c > 0
                && chart_areas[c] >= min_chart_area
                && (baked_per_chart[c] as f32 / chart_areas[c].max(1) as f32) < 0.70
        })
        .collect();
    let (_, cc_labels, cc_areas) = connected_components_8(&seen, tex_res, tex_res);
    for p in 0..hw_tex {
        if seen[p]
            && cc_areas[cc_labels[p] as usize] < min_speckle_area
            && eligible_chart[chart_labels[p] as usize]
        {
            seen[p] = false;
        }
    }

    // Splat pinhole gap fill
    if cfg.gap_fill {
        fill_splat_gaps(&mut tex_u8, &mut seen, &chart_labels, tex_res, tex_res);
    }

    stage("speckle strip");
    // Symmetry fill (mirror unseen texels from seen twins)
    let sym_mask: Option<Vec<bool>> = if cfg.symfill && cfg.flat_fill {
        let faces_usize: Vec<[usize; 3]> = mesh
            .indices
            .chunks_exact(3)
            .map(|t| [t[0] as usize, t[1] as usize, t[2] as usize])
            .collect();
        let (filled_rgb, mir, _st) = symfill::mirror_fill(
            &tex_u8,
            &seen,
            &surf.fid,
            &surf.pos,
            &surf.face_normals,
            &vtx_pos,
            &faces_usize,
        );
        tex_u8 = filled_rgb;
        Some(mir)
    } else {
        None
    };

    stage("symmetry fill");
    // Head-on geodesic flat fill for remaining unseen island texels
    let filled = if cfg.flat_fill {
        let src_ok: Option<Vec<bool>> = headon.as_ref().map(|ho| {
            ho.iter()
                .map(|&v| v >= cfg.fill_headon_cos)
                .collect()
        });
        flat_fill_unseen(
            &mut tex_u8,
            &seen,
            sym_mask.as_deref(),
            src_ok.as_deref(),
            &surf,
            tex_res,
            tex_res,
            cfg.fill_guide,
            cfg.flat_fill_merge,
            cfg.fill_mode == FillMode::Harmonic,
        )
    } else {
        seen.clone()
    };

    stage("flat fill");
    // Build `bake_seen.png` hidden-area mask before gutter bleed
    let mut bake_seen = GrayImage::from_pixel(tex_res as u32, tex_res as u32, Luma([BAKE_SEEN_GUTTER]));
    let bs_raw = bake_seen.as_mut();
    for p in 0..hw_tex {
        if !filled[p] {
            bs_raw[p] = BAKE_SEEN_GUTTER;
        } else if seen[p] {
            bs_raw[p] = BAKE_SEEN_SEEN;
        } else if sym_mask.as_ref().map(|m| m[p]).unwrap_or(false) {
            bs_raw[p] = BAKE_SEEN_MIRRORED;
        } else {
            bs_raw[p] = BAKE_SEEN_UNSEEN;
        }
    }

    // Rim & gutter Voronoi nearest-copy bleed
    if filled.iter().any(|&b| b) {
        let inner = erode_bool(&filled, tex_res, tex_res, 1);
        let inner_dil = dilate_bool(&inner, tex_res, tex_res, 2);
        let use_seed: Vec<bool> = (0..hw_tex)
            .map(|p| inner[p] || (filled[p] && !inner_dil[p]))
            .collect();
        if !use_seed.iter().all(|&b| b) {
            let (_, nearest) = edt_2d(&use_seed, tex_res, tex_res);
            let snapshot = tex_u8.clone();
            for p in 0..hw_tex {
                if !use_seed[p] {
                    let s = nearest[p];
                    tex_u8[p * 3] = snapshot[s * 3];
                    tex_u8[p * 3 + 1] = snapshot[s * 3 + 1];
                    tex_u8[p * 3 + 2] = snapshot[s * 3 + 2];
                }
            }
        }
    }

    let atlas = RgbImage::from_raw(tex_res as u32, tex_res as u32, tex_u8)
        .ok_or("failed assembling baked atlas")?;
    let mut png = Vec::new();
    DynamicImage::ImageRgb8(atlas.clone())
        .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
        .map_err(|e| format!("encode baked atlas: {}", e))?;

    stage("gutter bleed + png");
    // Recompute smooth vertex normals across UV seams
    compute_smooth_normals(&mut mesh);
    mesh.texture_png = Some(png);
    let glb = write_baked_glb(&mesh).map_err(|error| error.message)?;
    stage("write glb");

    Ok((
        BakeOutput {
            atlas,
            bake_seen,
            view_palette: used_pal,
        },
        glb,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_cube_uv() -> MeshData {
        // Simple cube with non-overlapping UVs on front (+Z) and back (-Z) faces
        let positions = vec![
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
        ];
        let uvs = vec![
            [0.05, 0.45],
            [0.45, 0.45],
            [0.45, 0.05],
            [0.05, 0.05],
            [0.55, 0.45],
            [0.95, 0.45],
            [0.95, 0.05],
            [0.55, 0.05],
        ];
        let indices = vec![
            0, 1, 2, 0, 2, 3, // front (+Z)
            4, 6, 5, 4, 7, 6, // back (-Z)
        ];
        MeshData {
            positions,
            normals: Vec::new(),
            uvs,
            indices,
            texture_png: None,
            alpha_cutout: false,
        }
    }

    #[test]
    fn test_layout_white_bg_and_depth() {
        let mesh = unit_cube_uv();
        let res = render_mv_layouts_full(&mesh, DEFAULT_6_VIEWS, 64).expect("layout render");
        assert_eq!(res.normals.len(), 6);
        assert_eq!(res.positions.len(), 6);
        assert_eq!(res.depths.len(), 6);
        // Corner pixel (0, 0) must be pure white (255, 255, 255) for normals & positions, 0 for depth
        assert_eq!(res.normals[0].get_pixel(0, 0), &Rgb([255, 255, 255]));
        assert_eq!(res.positions[0].get_pixel(0, 0), &Rgb([255, 255, 255]));
        assert_eq!(res.depths[0].get_pixel(0, 0), &Luma([0]));
        // Center pixel of front view must be foreground (non-white position, non-zero depth)
        assert_ne!(res.positions[0].get_pixel(32, 32), &Rgb([255, 255, 255]));
    }

    #[test]
    fn test_camera_info_and_active_views() {
        assert_eq!(camera_info_for(0, 0), 21);
        assert_eq!(camera_info_for(90, 0), 43);
        let (views, weights) = build_active_views();
        assert_eq!(views.len(), 6);
        assert_eq!(weights.len(), 6);
    }

    #[test]
    fn test_edt_2d_exact() {
        let mut seed = vec![false; 25];
        seed[2 * 5 + 2] = true;
        let (d, src) = edt_2d(&seed, 5, 5);
        assert!((d[0] - (8.0f32).sqrt()).abs() < 1e-4);
        assert_eq!(src[0], 12);
        assert_eq!(d[12], 0.0);
    }

    // --- Reference (pre-optimisation) kernels: the fast versions must match them bit for bit ---

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f01(&mut self) -> f32 {
            (self.next() & 0xFFFF) as f32 / 65535.0
        }
    }

    fn ref_box_sum_2d(src: &[f32], h: usize, w: usize, rad: usize) -> Vec<f32> {
        let mut tmp = vec![0.0f32; h * w];
        let r = rad as isize;
        for y in 0..h {
            let row = y * w;
            let mut acc = 0.0f64;
            for x in 0..=rad.min(w.saturating_sub(1)) {
                acc += src[row + x] as f64;
            }
            for x in 0..w {
                tmp[row + x] = acc as f32;
                let add_x = x as isize + r + 1;
                let sub_x = x as isize - r;
                if add_x >= 0 && (add_x as usize) < w {
                    acc += src[row + add_x as usize] as f64;
                }
                if sub_x >= 0 && (sub_x as usize) < w {
                    acc -= src[row + sub_x as usize] as f64;
                }
            }
        }
        let mut out = vec![0.0f32; h * w];
        for x in 0..w {
            let mut acc = 0.0f64;
            for y in 0..=rad.min(h.saturating_sub(1)) {
                acc += tmp[y * w + x] as f64;
            }
            for y in 0..h {
                out[y * w + x] = acc as f32;
                let add_y = y as isize + r + 1;
                let sub_y = y as isize - r;
                if add_y >= 0 && (add_y as usize) < h {
                    acc += tmp[add_y as usize * w + x] as f64;
                }
                if sub_y >= 0 && (sub_y as usize) < h {
                    acc -= tmp[sub_y as usize * w + x] as f64;
                }
            }
        }
        out
    }

    fn ref_dilate_f32(src: &[f32], h: usize, w: usize, rad: usize, border_val: f32) -> Vec<f32> {
        let mut tmp = vec![border_val; h * w];
        let r = rad as isize;
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let x0 = (x as isize - r).max(0) as usize;
                let x1 = (x as isize + r).min(w as isize - 1) as usize;
                let mut mx = border_val;
                for xx in x0..=x1 {
                    mx = mx.max(src[row + xx]);
                }
                tmp[row + x] = mx;
            }
        }
        let mut out = vec![border_val; h * w];
        for y in 0..h {
            let y0 = (y as isize - r).max(0) as usize;
            let y1 = (y as isize + r).min(h as isize - 1) as usize;
            for x in 0..w {
                let mut mx = border_val;
                for yy in y0..=y1 {
                    mx = mx.max(tmp[yy * w + x]);
                }
                out[y * w + x] = mx;
            }
        }
        out
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    #[test]
    fn box_and_max_filters_match_reference_bits() {
        let mut rng = Lcg(7);
        for &(h, w) in &[(1usize, 1usize), (3, 17), (40, 9), (61, 83), (128, 96)] {
            let src: Vec<f32> = (0..h * w).map(|_| rng.f01() * 3.0 - 1.0).collect();
            let mask: Vec<bool> = (0..h * w).map(|_| rng.next() % 3 != 0).collect();
            let mask_f: Vec<f32> = mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
            for &rad in &[0usize, 1, 2, 6, 50, 200] {
                assert_eq!(bits(&box_sum_2d(&src, h, w, rad)), bits(&ref_box_sum_2d(&src, h, w, rad)));
                assert_eq!(
                    bits(&dilate_f32(&src, h, w, rad, -1e4)),
                    bits(&ref_dilate_f32(&src, h, w, rad, -1e4))
                );
                if rad > 0 {
                    let s = ref_box_sum_2d(&mask_f, h, w, rad);
                    let full = ((2 * rad + 1) * (2 * rad + 1)) as f32 - 0.5;
                    let ref_erode: Vec<bool> = s.iter().map(|&v| v >= full).collect();
                    let ref_dilate: Vec<bool> = s.iter().map(|&v| v > 0.5).collect();
                    assert_eq!(erode_bool(&mask, h, w, rad), ref_erode, "erode {h}x{w} r{rad}");
                    assert_eq!(dilate_bool(&mask, h, w, rad), ref_dilate, "dilate {h}x{w} r{rad}");
                }
            }
        }
    }

    #[test]
    fn srgb_to_lab_table_matches_direct_formula() {
        fn lin(c: u8) -> f32 {
            let v = c as f32 / 255.0;
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        }
        fn f_lab(t: f32) -> f32 {
            if t > 0.008856 {
                t.cbrt()
            } else {
                7.787 * t + 16.0 / 116.0
            }
        }
        let mut rng = Lcg(3);
        for i in 0..20000u32 {
            let (r, g, b) = if i < 256 {
                (i as u8, i as u8, i as u8)
            } else {
                let v = rng.next();
                (v as u8, (v >> 8) as u8, (v >> 16) as u8)
            };
            let (rl, gl, bl) = (lin(r), lin(g), lin(b));
            let x = (0.412453 * rl + 0.357580 * gl + 0.180423 * bl) / 0.950456;
            let y = 0.212671 * rl + 0.715160 * gl + 0.072169 * bl;
            let z = (0.019334 * rl + 0.119193 * gl + 0.950227 * bl) / 1.088754;
            let (fx, fy, fz) = (f_lab(x), f_lab(y), f_lab(z));
            let l = if y > 0.008856 { 116.0 * fy - 16.0 } else { 903.3 * y };
            let want = [l, 500.0 * (fx - fy), 200.0 * (fy - fz)];
            assert_eq!(bits(&srgb_u8_to_lab(r, g, b)), bits(&want), "rgb {r},{g},{b}");
        }
    }

    #[test]
    fn bake_views_full_is_identical_serial_and_threaded() {
        let mesh = unit_cube_uv();
        let dir = std::env::temp_dir().join(format!("ps_bake_par_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("cube.glb");
        crate::glb_io::write_glb_file(&src, &mesh).unwrap();

        let res = 192usize;
        let layouts = render_mv_layouts_full(&mesh, DEFAULT_6_VIEWS, res).expect("layouts");
        let mut rng = Lcg(2026);
        let views_rgb: Vec<RgbImage> = (0..6)
            .map(|v| {
                let mut im = RgbImage::new(res as u32, res as u32);
                for (x, y, p) in im.enumerate_pixels_mut() {
                    let n = (rng.next() & 0x1F) as u8;
                    *p = Rgb([
                        (x as u8).wrapping_mul(3).wrapping_add(n),
                        (y as u8).wrapping_mul(2).wrapping_add(v as u8 * 30),
                        ((x + y) as u8).wrapping_add(n),
                    ]);
                }
                im
            })
            .collect();

        let mut cfg = BakeConfig::default();
        cfg.tex_res = 256;
        cfg.bake_size = 256;

        let run = |threads: &str, name: &str| {
            std::env::set_var("POLYSPRITE_BAKE_THREADS", threads);
            let dst = dir.join(name);
            let out = bake_views_full(
                &src,
                &views_rgb,
                Some(&views_rgb),
                Some(&layouts.depths),
                DEFAULT_6_VIEWS,
                CANONICAL_6_WEIGHTS,
                &cfg,
                &dst,
            )
            .expect("bake");
            (out.atlas.into_raw(), out.bake_seen.into_raw(), std::fs::read(&dst).unwrap())
        };
        let serial = run("1", "serial.glb");
        let fnv = serial.0.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3));
        eprintln!("[bake-test] 256px cube atlas fnv1a = {fnv:016x}");
        let serial_again = run("1", "serial2.glb");
        assert!(serial.0 == serial_again.0, "atlas differs between two serial runs");
        let threaded = run("4", "threaded.glb");
        std::env::remove_var("POLYSPRITE_BAKE_THREADS");
        let _ = std::fs::remove_dir_all(&dir);

        assert!(serial.0.iter().any(|&v| v != serial.0[0]), "atlas should not be flat");
        assert!(serial.0 == threaded.0, "atlas differs between 1 and 4 threads");
        assert!(serial.1 == threaded.1, "bake_seen differs between 1 and 4 threads");
        assert!(serial.2 == threaded.2, "output GLB differs between 1 and 4 threads");
    }

    /// A `w`x`h` grid graph (4-neighbours, unit length) whose left column is red and right column is
    /// blue, everything in between grey and free.
    fn two_material_grid(w: usize, h: usize) -> (Vec<u8>, Vec<usize>, Vec<Vec<(usize, f32)>>, Vec<bool>) {
        let n = w * h;
        let mut tex = vec![128u8; n * 3];
        let mut free = vec![true; n];
        let mut adj = vec![Vec::new(); n];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if x == 0 || x == w - 1 {
                    free[i] = false;
                    tex[i * 3..i * 3 + 3].copy_from_slice(if x == 0 { &[200, 30, 30] } else { &[30, 30, 200] });
                }
                if x + 1 < w {
                    adj[i].push((i + 1, 1.0));
                    adj[i + 1].push((i, 1.0));
                }
                if y + 1 < h {
                    adj[i].push((i + w, 1.0));
                    adj[i + w].push((i, 1.0));
                }
            }
        }
        (tex, (0..n).collect(), adj, free)
    }

    #[test]
    fn harmonic_fill_splits_materials_without_blending() {
        let (w, h) = (40, 12);
        let (tex, nodes, adj, free) = two_material_grid(w, h);
        // a wrong warm start (everything red) must not decide the result
        let warm = vec![0usize; w * h];
        let out = harmonic_fill(&tex, &nodes, &adj, &free, &warm, false);
        for y in 0..h {
            for x in 0..w {
                let c = out[y * w + x];
                let want: [u8; 3] = if x < w / 2 { [200, 30, 30] } else { [30, 30, 200] };
                assert_eq!(c, want, "texel ({x}, {y}) should be pure {}", if x < w / 2 { "red" } else { "blue" });
            }
        }
    }

    #[test]
    fn leak_fix_cleans_far_paint_on_the_near_side_only() {
        // A near square (depth 200) over a far slab (depth 100): red near, blue far, and the painting
        // carries the blue 2 px onto the square's left edge (pure, then half mixed).
        let (w, h) = (64u32, 64u32);
        let mut depth = GrayImage::new(w, h);
        let mut img = RgbImage::from_pixel(w, h, Rgb([128, 128, 128]));
        for y in 8..56 {
            for x in 4..60 {
                depth.put_pixel(x, y, Luma([100]));
                img.put_pixel(x, y, Rgb([30, 40, 200]));
            }
        }
        for y in 16..48 {
            for x in 20..44 {
                depth.put_pixel(x, y, Luma([200]));
                img.put_pixel(x, y, Rgb([200, 40, 30]));
            }
            img.put_pixel(20, y, Rgb([30, 40, 200]));
            img.put_pixel(21, y, Rgb([115, 40, 115]));
        }
        let out = clean_view_leaks(&img, &depth);
        for y in 18..46 {
            for x in [20u32, 21] {
                let p = out.get_pixel(x, y);
                assert!(p[0] > 170 && p[2] < 70, "({x},{y}) still leaked: {p:?}");
            }
            // the far slab and the square's inside keep their paint
            assert_eq!(out.get_pixel(12, y), img.get_pixel(12, y));
            assert_eq!(out.get_pixel(30, y), img.get_pixel(30, y));
        }
        // a clean painting comes back unchanged, and so does one at twice the depth map's size
        let mut clean = img.clone();
        for y in 16..48 {
            clean.put_pixel(20, y, Rgb([200, 40, 30]));
            clean.put_pixel(21, y, Rgb([200, 40, 30]));
        }
        assert_eq!(clean_view_leaks(&clean, &depth), clean);
        let big = imageops::resize(&img, 2 * w, 2 * h, FilterType::Nearest);
        let out2 = clean_view_leaks(&big, &depth);
        let p = out2.get_pixel(41, 64);
        assert!(p[0] > 170 && p[2] < 70, "upscaled view still leaked: {p:?}");
        assert_eq!(out2.get_pixel(24, 64), big.get_pixel(24, 64));
    }

    #[test]
    fn harmonic_fill_is_identical_serial_and_threaded() {
        // more rows than one CG chunk, a curved boundary so the solve has real work to do
        let (w, h) = (64, 300);
        let (mut tex, nodes, adj, mut free) = two_material_grid(w, h);
        for y in (0..h).step_by(7) {
            let i = y * w + (y * 13) % w;
            free[i] = false;
            tex[i * 3..i * 3 + 3].copy_from_slice(&[(y % 251) as u8, 180, 60]);
        }
        let warm: Vec<usize> = (0..w * h).map(|i| if i % w < w / 2 { (i / w) * w } else { (i / w) * w + w - 1 }).collect();
        let run = |threads: &str| {
            std::env::set_var("POLYSPRITE_THREADS", threads);
            harmonic_fill(&tex, &nodes, &adj, &free, &warm, false)
        };
        let serial = run("1");
        let threaded = run("4");
        std::env::remove_var("POLYSPRITE_THREADS");
        assert!(serial == threaded, "harmonic fill differs between 1 and 4 threads");
    }

    #[test]
    fn cpu_bake_uv_top_down_matches_gltf_and_texel_surface() {
        // Backlog #42 regression test: verify UV (u, v) maps consistently to glTF top-down
        // image space (v=0 -> row 0 top, v=1 -> row H-1 bottom) across build_texel_surface,
        // bake_views_mesh (splat2d + speckle strip + flat fill + bake_seen),
        // detail_texel::rasterize_uv_faces, and hidden_fill::mask_fits.
        //
        // Gently curved front patch (+Z) occupying ONLY the top-left UV quadrant
        // u in [0.05, 0.45], v in [0.05, 0.45], with +Y (top) at v=0.05 and -Y (bottom) at v=0.45.
        // Slight Z curvature gives real depth span (avoiding zero-span float noise on a single
        // flat plane) while leaving the entire bottom half of the atlas (v in [0.55, 0.95]) empty
        // gutter, so any vertical UV flip would invert island placement and misalign seen texels
        // vs build_texel_surface.
        let mut positions = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        let grid = 8usize;
        for gy in 0..=grid {
            let fy = gy as f32 / grid as f32; // 0 = top (+Y), 1 = bottom (-Y)
            for gx in 0..=grid {
                let fx = gx as f32 / grid as f32; // 0 = left (-X), 1 = right (+X)
                let x = -0.45 + 0.90 * fx;
                let y = 0.45 - 0.90 * fy;
                let z = 0.35 + 0.15 * (1.0 - (x * x + y * y));
                positions.push([x, y, z]);
                uvs.push([0.05 + 0.40 * fx, 0.05 + 0.40 * fy]);
            }
        }
        let stride = (grid + 1) as u32;
        for gy in 0..grid as u32 {
            for gx in 0..grid as u32 {
                let tl = gy * stride + gx;
                let tr = tl + 1;
                let bl = tl + stride;
                let br = bl + 1;
                indices.extend_from_slice(&[tl, bl, br, tl, br, tr]);
            }
        }
        let mesh = MeshData {
            positions,
            normals: Vec::new(),
            uvs,
            indices,
            texture_png: None,
            alpha_cutout: false,
        };
        let res = 128usize;
        let frame = compute_layout_frame(&mesh.positions);
        let vtx_pos = normalized_swizzled_verts(&mesh.positions, frame);

        let surf = build_texel_surface(&vtx_pos, &mesh.uvs, &mesh.indices, res).expect("texel surface");
        let p_top = (0.15 * res as f32) as usize * res + (0.25 * res as f32) as usize;
        let p_bot = (0.35 * res as f32) as usize * res + (0.25 * res as f32) as usize;
        let p_gutter = (0.80 * res as f32) as usize * res + (0.25 * res as f32) as usize;
        assert!(surf.fid[p_top] >= 0, "top of front UV quad must be inside island");
        assert!(surf.fid[p_bot] >= 0, "bottom of front UV quad must be inside island");
        assert_eq!(surf.fid[p_gutter], -1, "lower-left quadrant must be empty gutter (not flipped)");

        let layouts = render_mv_layouts_full(&mesh, DEFAULT_6_VIEWS, res).expect("layouts");
        // Front view: white background outside silhouette; inside foreground, top half RED
        // (235, 30, 30) and bottom half BLUE (30, 50, 235). Other views stay white background.
        let mut front = RgbImage::from_pixel(res as u32, res as u32, Rgb([255, 255, 255]));
        for y in 0..res as u32 {
            let col = if y < (res / 2) as u32 {
                Rgb([235, 30, 30])
            } else {
                Rgb([30, 50, 235])
            };
            for x in 0..res as u32 {
                if layouts.depths[0].get_pixel(x, y)[0] > 0 {
                    front.put_pixel(x, y, col);
                }
            }
        }
        let blank = RgbImage::from_pixel(res as u32, res as u32, Rgb([255, 255, 255]));
        let views_rgb = vec![front, blank.clone(), blank.clone(), blank.clone(), blank.clone(), blank];

        let mut cfg = BakeConfig::default();
        cfg.tex_res = res;
        cfg.bake_size = res;
        cfg.symfill = false;

        let (out, glb) = bake_views_mesh(
            mesh.clone(),
            &views_rgb,
            Some(&views_rgb),
            Some(&layouts.depths),
            DEFAULT_6_VIEWS,
            CANONICAL_6_WEIGHTS,
            &cfg,
        )
        .expect("bake_views_mesh");

        // 1. Atlas colours match glTF top-down UV space: v=0.15 (+Y top) -> RED, v=0.35 (-Y bot) -> BLUE.
        let px_top = out.atlas.get_pixel((0.25 * res as f32) as u32, (0.15 * res as f32) as u32);
        let px_bot = out.atlas.get_pixel((0.25 * res as f32) as u32, (0.35 * res as f32) as u32);
        assert!(
            px_top[0] > 200 && px_top[2] < 60,
            "expected RED at (u=0.25, v=0.15), got {:?}",
            px_top
        );
        assert!(
            px_bot[2] > 200 && px_bot[0] < 60,
            "expected BLUE at (u=0.25, v=0.35), got {:?}",
            px_bot
        );

        // 2. bake_seen aligns with build_texel_surface: top-left quad SEEN, bottom-left GUTTER.
        assert_eq!(out.bake_seen.as_raw()[p_top], BAKE_SEEN_SEEN);
        assert_eq!(out.bake_seen.as_raw()[p_bot], BAKE_SEEN_SEEN);
        assert_eq!(out.bake_seen.as_raw()[p_gutter], BAKE_SEEN_GUTTER);

        // 3. hidden_fill::mask_fits agrees with the same top-down UV layout.
        let glb_surf = crate::glb_patch::read_surface(&glb).expect("read_surface");
        assert!(
            crate::hidden_fill::mask_fits(out.bake_seen.as_raw(), res, res, &glb_surf, 0.85),
            "bake_seen mask must fit glTF UV islands without vertical flip"
        );

        // 4. Headless preview of the baked GLB renders RED on top and BLUE on bottom (no UV flip).
        let rendered = crate::preview3d::render_views(
            &glb,
            &["front"],
            64,
            "texture",
            false,
            None,
            0.0,
            1,
            None,
        )
        .expect("preview3d render");
        let prev = &rendered.tiles[0].1;
        let prev_top = prev.get_pixel(32, 22);
        let prev_bot = prev.get_pixel(32, 42);
        assert!(
            prev_top[0] > prev_top[2] + 80,
            "preview front top must be RED, got {:?}",
            prev_top
        );
        assert!(
            prev_bot[2] > prev_bot[0] + 80,
            "preview front bottom must be BLUE, got {:?}",
            prev_bot
        );
    }

    #[test]
    fn test_median_u8_hist_odd_and_even() {
        assert_eq!(median_u8_hist(&[]), 128);
        assert_eq!(median_u8_hist(&[42]), 42);
        assert_eq!(median_u8_hist(&[1, 2, 100]), 2);
        assert_eq!(median_u8_hist(&[10, 20]), 15);
        assert_eq!(median_u8_hist(&[0, 0, 255, 255]), 127);
        assert_eq!(median_u8_hist(&[10, 10, 30, 50]), 20);
    }

    /// Timing report for the optimised kernels against their reference versions.
    /// Run with: `cargo test --release --lib -- --ignored --nocapture perf_report_bake_kernels`
    #[test]
    #[ignore]
    fn perf_report_bake_kernels() {
        use std::time::Instant;
        let ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.0;
        let mut rng = Lcg(11);

        let (h, w) = (2048usize, 2048usize);
        let src: Vec<f32> = (0..h * w).map(|_| if rng.next() % 4 == 0 { 1.0 } else { 0.0 }).collect();
        let mask: Vec<bool> = src.iter().map(|&v| v > 0.5).collect();
        for &rad in &[2usize, 8] {
            let t = Instant::now();
            let a = ref_box_sum_2d(&src, h, w, rad);
            let t_ref = ms(t);
            let t = Instant::now();
            let b = box_sum_2d(&src, h, w, rad);
            let t_new = ms(t);
            assert_eq!(bits(&a), bits(&b));
            eprintln!("[perf] box_sum_2d 2048^2 r{rad}: ref {t_ref:.1} ms -> new {t_new:.1} ms");
        }
        {
            let t = Instant::now();
            let f: Vec<f32> = mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
            let a: Vec<bool> = ref_box_sum_2d(&f, h, w, 6).into_iter().map(|v| v > 0.5).collect();
            let t_ref = ms(t);
            let t = Instant::now();
            let b = dilate_bool(&mask, h, w, 6);
            let t_new = ms(t);
            assert!(a == b);
            eprintln!("[perf] dilate_bool 2048^2 r6: ref {t_ref:.1} ms -> new {t_new:.1} ms");
        }
        {
            let t = Instant::now();
            let a = ref_dilate_f32(&src, h, w, 6, -1e4);
            let t_ref = ms(t);
            let t = Instant::now();
            let b = dilate_f32(&src, h, w, 6, -1e4);
            let t_new = ms(t);
            assert_eq!(bits(&a), bits(&b));
            eprintln!("[perf] dilate_f32 2048^2 r6: ref {t_ref:.1} ms -> new {t_new:.1} ms");
        }
        {
            let mesh = unit_cube_uv();
            let dir = std::env::temp_dir().join(format!("ps_bake_perf_{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let glb = dir.join("cube.glb");
            crate::glb_io::write_glb_file(&glb, &mesh).unwrap();
            let res = 1024usize;
            let layouts = render_mv_layouts_full(&mesh, DEFAULT_6_VIEWS, res).expect("layouts");
            let views_rgb: Vec<RgbImage> = (0..6)
                .map(|v| {
                    let mut im = RgbImage::new(res as u32, res as u32);
                    for (x, y, p) in im.enumerate_pixels_mut() {
                        *p = Rgb([(x / 4) as u8, (y / 4) as u8, (v * 40) as u8]);
                    }
                    im
                })
                .collect();
            let mut cfg = BakeConfig::default();
            cfg.tex_res = 2048;
            cfg.bake_size = 2048;
            let mut outs = Vec::new();
            for threads in ["1", "4"] {
                std::env::set_var("POLYSPRITE_BAKE_THREADS", threads);
                let t = Instant::now();
                let out = bake_views_full(
                    &glb,
                    &views_rgb,
                    Some(&views_rgb),
                    Some(&layouts.depths),
                    DEFAULT_6_VIEWS,
                    CANONICAL_6_WEIGHTS,
                    &cfg,
                    &dir.join(format!("out_{threads}.glb")),
                )
                .expect("bake");
                eprintln!(
                    "[perf] bake_views_full 6 views, 1024 -> 2048 bake, 2048 atlas, {threads} view thread(s): {:.2} s",
                    t.elapsed().as_secs_f64()
                );
                outs.push(out.atlas.into_raw());
            }
            std::env::remove_var("POLYSPRITE_BAKE_THREADS");
            let _ = std::fs::remove_dir_all(&dir);
            assert!(outs[0] == outs[1]);
        }
    }

    #[test]
    fn fit_depth_affine_handles_scale_shift_and_outliers() {
        let size = 32usize;
        let hw = size * size;
        let mut lp_vis = vec![0u8; hw];
        let mut lp_depth = vec![0.0f32; hw];
        let mut hp_int = vec![false; hw];
        let mut hp_depth = vec![-1.0f32; hw];

        // True relation: hp = 1.5 * lp - 0.45, with 5% gross overhang/occluder outliers
        for y in 4..28 {
            for x in 4..28 {
                let p = y * size + x;
                lp_vis[p] = 1;
                hp_int[p] = true;
                let d_lp = 0.35 + 0.55 * (x - 4) as f32 / 24.0;
                lp_depth[p] = d_lp;
                let true_hp = (1.5 * d_lp - 0.45).clamp(0.0, 1.0);
                hp_depth[p] = if (x + y) % 20 == 0 {
                    (true_hp - 0.35).max(0.02)
                } else {
                    true_hp
                };
            }
        }
        let (a, b) = fit_depth_affine(&lp_vis, &lp_depth, &hp_int, &hp_depth, size)
            .expect("affine depth fit");
        assert!((a - 1.5).abs() < 0.03, "expected slope ~1.5, got {a}");
        assert!((b + 0.45).abs() < 0.03, "expected bias ~-0.45, got {b}");
    }

}
