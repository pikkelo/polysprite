//! 3D Knife & CSG Cuts: plane slabs, oriented boxes, and cylinders (`Separate` shell or `Carve`
//! subtraction), raw/aligned coordinate transforms, unified SDF grid carving, mesh-side separation
//! checks, and `hp_knife.npz` sidecar persistence.

use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::error::KernelError;
use super::npz_io::{
    atomic_write_bytes, npy_from_f16_from_f32, npy_from_f64, npy_from_i32_scalar, npy_from_string,
    read_npz_bytes, write_npz_bytes,
};

pub const KNIFE_FILE_NAME: &str = "hp_knife.npz";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CutOp {
    #[default]
    Separate,
    Carve,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BoxTag {
    #[default]
    Box,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CylinderTag {
    #[default]
    Cylinder,
}

fn default_true() -> bool {
    true
}
fn default_gap() -> f64 {
    0.012
}
fn default_axis_x() -> [f64; 3] {
    [1.0, 0.0, 0.0]
}
fn default_axis_y() -> [f64; 3] {
    [0.0, 1.0, 0.0]
}
fn default_axis_z() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

// ---------------------------------------------------------------------------
// Raw SDF-space cuts (as carved on the HY3D or CPU-SDF grid)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlaneCutRaw {
    pub eye: [f64; 3],
    pub r0: [f64; 3],
    pub r1: [f64; 3],
    pub dmin: f64,
    pub dmax: f64,
    pub gap: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoxCutRaw {
    pub kind: BoxTag,
    #[serde(default)]
    pub mode: CutOp,
    pub center: [f64; 3],
    pub half: [f64; 3],
    #[serde(default = "default_axis_x")]
    pub axis_u: [f64; 3],
    #[serde(default = "default_axis_y")]
    pub axis_v: [f64; 3],
    #[serde(default = "default_axis_z")]
    pub axis_w: [f64; 3],
    #[serde(default = "default_gap")]
    pub gap: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CylinderCutRaw {
    pub kind: CylinderTag,
    #[serde(default)]
    pub mode: CutOp,
    pub center: [f64; 3],
    pub axis: [f64; 3],
    pub radius: f64,
    pub half_height: f64,
    #[serde(default = "default_gap")]
    pub gap: f64,
}

/// A knife or CSG primitive cut in raw SDF grid space (`carve_sdf_grid`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum KnifeCutRaw {
    Box(BoxCutRaw),
    Cylinder(CylinderCutRaw),
    Plane(PlaneCutRaw),
}

// ---------------------------------------------------------------------------
// Aligned-space cuts (as edited in the UI and persisted in hp_knife.npz)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlaneCut {
    pub eye: [f64; 3],
    pub r0: [f64; 3],
    pub r1: [f64; 3],
    pub dmin: f64,
    pub dmax: f64,
    pub gap: f64,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoxCut {
    pub kind: BoxTag,
    #[serde(default)]
    pub mode: CutOp,
    pub center: [f64; 3],
    pub half: [f64; 3],
    #[serde(default = "default_axis_x")]
    pub axis_u: [f64; 3],
    #[serde(default = "default_axis_y")]
    pub axis_v: [f64; 3],
    #[serde(default = "default_axis_z")]
    pub axis_w: [f64; 3],
    #[serde(default = "default_gap")]
    pub gap: f64,
    #[serde(default)]
    pub mirror_x: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CylinderCut {
    pub kind: CylinderTag,
    #[serde(default)]
    pub mode: CutOp,
    pub center: [f64; 3],
    pub axis: [f64; 3],
    pub radius: f64,
    pub half_height: f64,
    #[serde(default = "default_gap")]
    pub gap: f64,
    #[serde(default)]
    pub mirror_x: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum KnifeCut {
    Box(BoxCut),
    Cylinder(CylinderCut),
    Plane(PlaneCut),
}

impl KnifeCut {
    pub fn enabled(&self) -> bool {
        match self {
            KnifeCut::Plane(c) => c.enabled,
            KnifeCut::Box(c) => c.enabled,
            KnifeCut::Cylinder(c) => c.enabled,
        }
    }
}

#[derive(Clone, Debug)]
pub struct KnifeSource {
    pub latents: Vec<f32>,
    pub latent_shape: Vec<usize>,
    pub octree: usize,
    pub to_aligned: [f64; 16],
    pub cuts: Vec<KnifeCut>,
    pub shape_model: String,
}

pub fn knife_src_path(outfit_dir: &Path) -> PathBuf {
    outfit_dir.join(KNIFE_FILE_NAME)
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[inline]
fn unit3(v: [f64; 3]) -> Option<[f64; 3]> {
    let l = norm3(v);
    if !l.is_finite() || l < 1e-10 {
        return None;
    }
    Some([v[0] / l, v[1] / l, v[2] / l])
}

#[inline]
fn xform_point(m: &[f64; 16], p: [f64; 3]) -> [f64; 3] {
    [
        m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
        m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
        m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
    ]
}

#[inline]
fn xform_vec(m: &[f64; 16], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[4] * v[0] + m[5] * v[1] + m[6] * v[2],
        m[8] * v[0] + m[9] * v[1] + m[10] * v[2],
    ]
}

fn plane_frame(cut: &PlaneCut) -> Option<([f64; 3], [f64; 3], [f64; 3], [f64; 3])> {
    let r0 = unit3(cut.r0)?;
    let r1 = unit3(cut.r1)?;
    let n = unit3(cross(r0, r1))?;
    Some((cut.eye, r0, r1, n))
}

fn mat3_det(m: &[f64; 16]) -> f64 {
    m[0] * (m[5] * m[10] - m[6] * m[9])
        - m[1] * (m[4] * m[10] - m[6] * m[8])
        + m[2] * (m[4] * m[9] - m[5] * m[8])
}

/// Invert a 4×4 affine matrix (last row `[0, 0, 0, 1]`).
fn invert_affine_mat4(m: &[f64; 16]) -> Result<[f64; 16], String> {
    let a = m[0]; let b = m[1]; let c = m[2];
    let d = m[4]; let e = m[5]; let f = m[6];
    let g = m[8]; let h = m[9]; let i = m[10];
    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let c10 = -(b * i - c * h);
    let c11 = a * i - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;
    let det = a * c00 + b * c01 + c * c02;
    if det.abs() <= 1e-18 {
        return Err("Singular alignment matrix".into());
    }
    let inv = 1.0 / det;
    let r00 = c00 * inv; let r01 = c10 * inv; let r02 = c20 * inv;
    let r10 = c01 * inv; let r11 = c11 * inv; let r12 = c21 * inv;
    let r20 = c02 * inv; let r21 = c12 * inv; let r22 = c22 * inv;
    let tx = m[3]; let ty = m[7]; let tz = m[11];
    let itx = -(r00 * tx + r01 * ty + r02 * tz);
    let ity = -(r10 * tx + r11 * ty + r12 * tz);
    let itz = -(r20 * tx + r21 * ty + r22 * tz);
    Ok([
        r00, r01, r02, itx,
        r10, r11, r12, ity,
        r20, r21, r22, itz,
        0.0, 0.0, 0.0, 1.0,
    ])
}

fn mat4_mul(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0f64; 16];
    for r in 0..4 {
        for c in 0..4 {
            for k in 0..4 {
                out[r * 4 + c] += a[r * 4 + k] * b[k * 4 + c];
            }
        }
    }
    out
}

/// Move aligned-space cuts by 4×4 `mat` when the mesh is re-aligned (`knife3d.transform_cuts`).
pub fn transform_cuts(cuts: &[KnifeCut], mat: &[f64; 16]) -> Vec<KnifeCut> {
    let scale = mat3_det(mat).abs().cbrt();
    let scale = if scale > 1e-12 { scale } else { 1.0 };
    cuts.iter()
        .map(|cut| match cut {
            KnifeCut::Plane(c) => {
                let eye = xform_point(mat, c.eye);
                let r0 = xform_vec(mat, c.r0);
                let r1 = xform_vec(mat, c.r1);
                let l0 = norm3(r0).max(1e-12);
                let l1 = norm3(r1).max(1e-12);
                KnifeCut::Plane(PlaneCut {
                    eye,
                    r0: [r0[0] / l0, r0[1] / l0, r0[2] / l0],
                    r1: [r1[0] / l1, r1[1] / l1, r1[2] / l1],
                    dmin: c.dmin * scale,
                    dmax: c.dmax * scale,
                    gap: c.gap * scale,
                    enabled: c.enabled,
                })
            }
            KnifeCut::Box(c) => {
                let u = xform_vec(mat, c.axis_u);
                let v = xform_vec(mat, c.axis_v);
                let w = xform_vec(mat, c.axis_w);
                let lu = norm3(u).max(1e-12);
                let lv = norm3(v).max(1e-12);
                let lw = norm3(w).max(1e-12);
                KnifeCut::Box(BoxCut {
                    kind: BoxTag::Box,
                    mode: c.mode,
                    center: xform_point(mat, c.center),
                    half: [c.half[0] * lu, c.half[1] * lv, c.half[2] * lw],
                    axis_u: [u[0] / lu, u[1] / lu, u[2] / lu],
                    axis_v: [v[0] / lv, v[1] / lv, v[2] / lv],
                    axis_w: [w[0] / lw, w[1] / lw, w[2] / lw],
                    gap: c.gap * scale,
                    mirror_x: c.mirror_x,
                    enabled: c.enabled,
                })
            }
            KnifeCut::Cylinder(c) => {
                let ax = xform_vec(mat, c.axis);
                let la = norm3(ax).max(1e-12);
                KnifeCut::Cylinder(CylinderCut {
                    kind: CylinderTag::Cylinder,
                    mode: c.mode,
                    center: xform_point(mat, c.center),
                    axis: [ax[0] / la, ax[1] / la, ax[2] / la],
                    radius: c.radius * scale,
                    half_height: c.half_height * la,
                    gap: c.gap * scale,
                    mirror_x: c.mirror_x,
                    enabled: c.enabled,
                })
            }
        })
        .collect()
}

fn push_box_raw(out: &mut Vec<KnifeCutRaw>, a_inv: &[f64; 16], scale: f64, c: &BoxCut) {
    let u = xform_vec(a_inv, c.axis_u);
    let v = xform_vec(a_inv, c.axis_v);
    let w = xform_vec(a_inv, c.axis_w);
    let lu = norm3(u).max(1e-12);
    let lv = norm3(v).max(1e-12);
    let lw = norm3(w).max(1e-12);
    // For Separate, shift the cut shell outward by +0.5*gap so the full wireframe volume is preserved
    // and the gap carves into the surrounding mesh instead of shrinking the separated piece.
    let pad = if c.mode == CutOp::Separate { 0.5 * c.gap } else { 0.0 };
    out.push(KnifeCutRaw::Box(BoxCutRaw {
        kind: BoxTag::Box,
        mode: c.mode,
        center: xform_point(a_inv, c.center),
        half: [(c.half[0] + pad) * lu, (c.half[1] + pad) * lv, (c.half[2] + pad) * lw],
        axis_u: [u[0] / lu, u[1] / lu, u[2] / lu],
        axis_v: [v[0] / lv, v[1] / lv, v[2] / lv],
        axis_w: [w[0] / lw, w[1] / lw, w[2] / lw],
        gap: c.gap / scale,
    }));
}

fn push_cyl_raw(out: &mut Vec<KnifeCutRaw>, a_inv: &[f64; 16], scale: f64, c: &CylinderCut) {
    let ax = xform_vec(a_inv, c.axis);
    let la = norm3(ax).max(1e-12);
    let pad = if c.mode == CutOp::Separate { 0.5 * c.gap } else { 0.0 };
    out.push(KnifeCutRaw::Cylinder(CylinderCutRaw {
        kind: CylinderTag::Cylinder,
        mode: c.mode,
        center: xform_point(a_inv, c.center),
        axis: [ax[0] / la, ax[1] / la, ax[2] / la],
        radius: (c.radius + pad) / scale,
        half_height: (c.half_height + pad) * la,
        gap: c.gap / scale,
    }));
}

fn mirror_box_x(c: &BoxCut) -> BoxCut {
    BoxCut {
        kind: BoxTag::Box,
        mode: c.mode,
        center: [-c.center[0], c.center[1], c.center[2]],
        half: c.half,
        axis_u: [-c.axis_u[0], c.axis_u[1], c.axis_u[2]],
        axis_v: [-c.axis_v[0], c.axis_v[1], c.axis_v[2]],
        axis_w: [-c.axis_w[0], c.axis_w[1], c.axis_w[2]],
        gap: c.gap,
        mirror_x: false,
        enabled: c.enabled,
    }
}

fn mirror_cyl_x(c: &CylinderCut) -> CylinderCut {
    CylinderCut {
        kind: CylinderTag::Cylinder,
        mode: c.mode,
        center: [-c.center[0], c.center[1], c.center[2]],
        axis: [-c.axis[0], c.axis[1], c.axis[2]],
        radius: c.radius,
        half_height: c.half_height,
        gap: c.gap,
        mirror_x: false,
        enabled: c.enabled,
    }
}

/// Map aligned-space cuts back to raw SDF grid space (`knife3d.cuts_to_raw`).
/// Expands `mirror_x` boxes and cylinders into their original + X-mirrored pair.
pub fn cuts_to_raw(cuts: &[KnifeCut], to_aligned: &[f64; 16]) -> Result<Vec<KnifeCutRaw>, String> {
    let a_inv = invert_affine_mat4(to_aligned)?;
    let scale = mat3_det(to_aligned).abs().cbrt();
    let scale = if scale > 1e-12 { scale } else { 1.0 };
    let mut out = Vec::with_capacity(cuts.len());
    for cut in cuts {
        match cut {
            KnifeCut::Plane(c) => {
                let eye = xform_point(&a_inv, c.eye);
                let r0 = xform_vec(&a_inv, c.r0);
                let r1 = xform_vec(&a_inv, c.r1);
                let l0 = norm3(r0).max(1e-12);
                let l1 = norm3(r1).max(1e-12);
                out.push(KnifeCutRaw::Plane(PlaneCutRaw {
                    eye,
                    r0: [r0[0] / l0, r0[1] / l0, r0[2] / l0],
                    r1: [r1[0] / l1, r1[1] / l1, r1[2] / l1],
                    dmin: c.dmin / scale,
                    dmax: c.dmax / scale,
                    gap: c.gap / scale,
                }));
            }
            KnifeCut::Box(c) => {
                push_box_raw(&mut out, &a_inv, scale, c);
                if c.mirror_x && c.center[0].abs() > 1e-4 {
                    let mir = mirror_box_x(c);
                    push_box_raw(&mut out, &a_inv, scale, &mir);
                }
            }
            KnifeCut::Cylinder(c) => {
                push_cyl_raw(&mut out, &a_inv, scale, c);
                if c.mirror_x && c.center[0].abs() > 1e-4 {
                    let mir = mirror_cyl_x(c);
                    push_cyl_raw(&mut out, &a_inv, scale, &mir);
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Analytical SDFs (positive inside, negative outside) + unified grid carver
// ---------------------------------------------------------------------------

/// Exact signed distance to an oriented box (`> 0` inside, `< 0` outside).
#[inline]
fn box_sdf_inside_pos(
    dx: f64,
    dy: f64,
    dz: f64,
    u: [f64; 3],
    v: [f64; 3],
    w: [f64; 3],
    half: [f64; 3],
) -> f64 {
    let lx = (dx * u[0] + dy * u[1] + dz * u[2]).abs() - half[0];
    let ly = (dx * v[0] + dy * v[1] + dz * v[2]).abs() - half[1];
    let lz = (dx * w[0] + dy * w[1] + dz * w[2]).abs() - half[2];
    let ox = lx.max(0.0);
    let oy = ly.max(0.0);
    let oz = lz.max(0.0);
    let outside = (ox * ox + oy * oy + oz * oz).sqrt();
    let inside = lx.max(ly).max(lz).min(0.0);
    -(outside + inside)
}

/// Exact signed distance to a finite cylinder (`> 0` inside, `< 0` outside).
#[inline]
fn cyl_sdf_inside_pos(
    dx: f64,
    dy: f64,
    dz: f64,
    axis: [f64; 3],
    radius: f64,
    half_height: f64,
) -> f64 {
    let h = dx * axis[0] + dy * axis[1] + dz * axis[2];
    let rx = dx - h * axis[0];
    let ry = dy - h * axis[1];
    let rz = dz - h * axis[2];
    let radial = (rx * rx + ry * ry + rz * rz).sqrt();
    let dr = radial - radius;
    let dh = h.abs() - half_height;
    let ox = dr.max(0.0);
    let oy = dh.max(0.0);
    let outside = (ox * ox + oy * oy).sqrt();
    let inside = dr.max(dh).min(0.0);
    -(outside + inside)
}

#[inline]
fn grid_aabb_bounds(
    cmin: [f64; 3],
    cmax: [f64; 3],
    pad: f64,
    bounds64: f64,
    step: f64,
    res: usize,
) -> Option<([usize; 3], [usize; 3])> {
    let mut lo = [0usize; 3];
    let mut hi = [0usize; 3];
    for a in 0..3 {
        let l = ((cmin[a] - pad + bounds64) / step).floor() as isize;
        let h = ((cmax[a] + pad + bounds64) / step).ceil() as isize + 1;
        let lc = l.clamp(0, res as isize) as usize;
        let hc = h.clamp(0, res as isize) as usize;
        if hc <= lc {
            return None;
        }
        lo[a] = lc;
        hi[a] = hc;
    }
    Some((lo, hi))
}

/// Carve plane slabs, boxes, and cylinders into a dense SDF grid (`grid[x * r^2 + y * r + z]`,
/// `> 0` = solid). Shared by both HY3D GPU remesh and CPU-SDF ("Remesh as Solid").
pub fn carve_sdf_grid(grid: &mut [f32], res: usize, bounds: f32, cuts_raw: &[KnifeCutRaw]) -> usize {
    if cuts_raw.is_empty() || res < 2 || grid.len() != res * res * res {
        return 0;
    }
    let bounds64 = bounds as f64;
    let step = (2.0 * bounds64) / ((res - 1) as f64);
    let r2 = res * res;
    let active_thr = -2.0 * step;
    let mut carved = 0usize;

    for cut in cuts_raw {
        match cut {
            KnifeCutRaw::Plane(c) => {
                let (Some(r0), Some(r1)) = (unit3(c.r0), unit3(c.r1)) else { continue };
                let Some(n) = unit3(cross(r0, r1)) else { continue };
                let w0 = cross(n, r0);
                let w1 = cross(r1, n);
                let eye = c.eye;
                let d_min = c.dmin;
                let d_max = c.dmax;
                let gap = c.gap.max(1.5 * step);

                let mut cmin = [f64::INFINITY; 3];
                let mut cmax = [f64::NEG_INFINITY; 3];
                for r in [r0, r1] {
                    for d in [d_min, d_max] {
                        for a in 0..3 {
                            let p = eye[a] + r[a] * d;
                            cmin[a] = cmin[a].min(p);
                            cmax[a] = cmax[a].max(p);
                        }
                    }
                }
                let Some((lo, hi)) = grid_aabb_bounds(cmin, cmax, gap + 3.0 * step, bounds64, step, res) else {
                    continue;
                };
                for x in lo[0]..hi[0] {
                    let dx = x as f64 * step - bounds64 - eye[0];
                    for y in lo[1]..hi[1] {
                        let dy = y as f64 * step - bounds64 - eye[1];
                        let base_xy = x * r2 + y * res;
                        for z in lo[2]..hi[2] {
                            let dz = z as f64 * step - bounds64 - eye[2];
                            let s = dx * n[0] + dy * n[1] + dz * n[2];
                            let a0 = dx * w0[0] + dy * w0[1] + dz * w0[2];
                            let a1 = dx * w1[0] + dy * w1[1] + dz * w1[2];
                            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                            let reg = (0.5 * gap - s.abs())
                                .min(a0)
                                .min(a1)
                                .min(dist - d_min)
                                .min(d_max - dist);
                            if reg > active_thr {
                                let carve_val = (-0.5 * (reg / step)) as f32;
                                let idx = base_xy + z;
                                let cur = grid[idx];
                                if cur > 0.0 && carve_val < 0.0 {
                                    carved += 1;
                                }
                                if carve_val < cur {
                                    grid[idx] = carve_val;
                                }
                            }
                        }
                    }
                }
            }
            KnifeCutRaw::Box(c) => {
                let (Some(u), Some(v), Some(w)) = (unit3(c.axis_u), unit3(c.axis_v), unit3(c.axis_w)) else {
                    continue;
                };
                let half = [c.half[0].max(step), c.half[1].max(step), c.half[2].max(step)];
                let gap = c.gap.max(1.5 * step);
                let mut ext = [0.0f64; 3];
                for a in 0..3 {
                    ext[a] = u[a].abs() * half[0] + v[a].abs() * half[1] + w[a].abs() * half[2];
                }
                let cmin = [c.center[0] - ext[0], c.center[1] - ext[1], c.center[2] - ext[2]];
                let cmax = [c.center[0] + ext[0], c.center[1] + ext[1], c.center[2] + ext[2]];
                let pad = if c.mode == CutOp::Separate { gap + 3.0 * step } else { 3.0 * step };
                let Some((lo, hi)) = grid_aabb_bounds(cmin, cmax, pad, bounds64, step, res) else {
                    continue;
                };
                for x in lo[0]..hi[0] {
                    let dx = x as f64 * step - bounds64 - c.center[0];
                    for y in lo[1]..hi[1] {
                        let dy = y as f64 * step - bounds64 - c.center[1];
                        let base_xy = x * r2 + y * res;
                        for z in lo[2]..hi[2] {
                            let dz = z as f64 * step - bounds64 - c.center[2];
                            let d = box_sdf_inside_pos(dx, dy, dz, u, v, w, half);
                            let reg = match c.mode {
                                CutOp::Carve => d,
                                CutOp::Separate => 0.5 * gap - d.abs(),
                            };
                            if reg > active_thr {
                                let carve_val = (-0.5 * (reg / step)) as f32;
                                let idx = base_xy + z;
                                let cur = grid[idx];
                                if cur > 0.0 && carve_val < 0.0 {
                                    carved += 1;
                                }
                                if carve_val < cur {
                                    grid[idx] = carve_val;
                                }
                            }
                        }
                    }
                }
            }
            KnifeCutRaw::Cylinder(c) => {
                let Some(ax) = unit3(c.axis) else { continue };
                let radius = c.radius.max(step);
                let half_h = c.half_height.max(step);
                let gap = c.gap.max(1.5 * step);
                let mut ext = [0.0f64; 3];
                for a in 0..3 {
                    let perp = (1.0 - ax[a] * ax[a]).max(0.0).sqrt();
                    ext[a] = ax[a].abs() * half_h + perp * radius;
                }
                let cmin = [c.center[0] - ext[0], c.center[1] - ext[1], c.center[2] - ext[2]];
                let cmax = [c.center[0] + ext[0], c.center[1] + ext[1], c.center[2] + ext[2]];
                let pad = if c.mode == CutOp::Separate { gap + 3.0 * step } else { 3.0 * step };
                let Some((lo, hi)) = grid_aabb_bounds(cmin, cmax, pad, bounds64, step, res) else {
                    continue;
                };
                for x in lo[0]..hi[0] {
                    let dx = x as f64 * step - bounds64 - c.center[0];
                    for y in lo[1]..hi[1] {
                        let dy = y as f64 * step - bounds64 - c.center[1];
                        let base_xy = x * r2 + y * res;
                        for z in lo[2]..hi[2] {
                            let dz = z as f64 * step - bounds64 - c.center[2];
                            let d = cyl_sdf_inside_pos(dx, dy, dz, ax, radius, half_h);
                            let reg = match c.mode {
                                CutOp::Carve => d,
                                CutOp::Separate => 0.5 * gap - d.abs(),
                            };
                            if reg > active_thr {
                                let carve_val = (-0.5 * (reg / step)) as f32;
                                let idx = base_xy + z;
                                let cur = grid[idx];
                                if cur > 0.0 && carve_val < 0.0 {
                                    carved += 1;
                                }
                                if carve_val < cur {
                                    grid[idx] = carve_val;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    carved
}

// ---------------------------------------------------------------------------
// Separation check (planes + box/cylinder separate shells)
// ---------------------------------------------------------------------------

fn sides_disconnected(nv: usize, faces: &[[usize; 3]], near: &[bool], side: &[f64], thr: f64) -> bool {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut used_verts: Vec<usize> = Vec::new();
    let mut any_f = false;
    for &[a, b, c] in faces {
        if a < nv && b < nv && c < nv && near[a] && near[b] && near[c] {
            any_f = true;
            adj[a].push(b); adj[b].push(a);
            adj[b].push(c); adj[c].push(b);
            adj[c].push(a); adj[a].push(c);
            used_verts.push(a);
            used_verts.push(b);
            used_verts.push(c);
        }
    }
    if !any_f {
        return true;
    }
    used_verts.sort_unstable();
    used_verts.dedup();

    let mut labels = vec![usize::MAX; nv];
    let mut q = VecDeque::new();
    let mut cid = 0usize;
    for &v0 in &used_verts {
        if labels[v0] != usize::MAX {
            continue;
        }
        labels[v0] = cid;
        q.push_back(v0);
        while let Some(v) = q.pop_front() {
            for &nb in &adj[v] {
                if labels[nb] == usize::MAX {
                    labels[nb] = cid;
                    q.push_back(nb);
                }
            }
        }
        cid += 1;
    }

    let mut pos_labels: HashSet<usize> = HashSet::new();
    let mut neg_labels: HashSet<usize> = HashSet::new();
    for &v in &used_verts {
        if side[v] > thr {
            pos_labels.insert(labels[v]);
        } else if side[v] < -thr {
            neg_labels.insert(labels[v]);
        }
    }
    if pos_labels.is_empty() || neg_labels.is_empty() {
        return true;
    }
    pos_labels.is_disjoint(&neg_labels)
}

/// Check if a cut separated its two sides locally on the carved mesh (`knife3d.cut_is_separated`).
/// Carve (delete) ops are not separation cuts and return `true`.
pub fn cut_is_separated(verts: &[[f32; 3]], faces: &[[usize; 3]], cut: &KnifeCut) -> bool {
    let nv = verts.len();
    match cut {
        KnifeCut::Plane(c) => {
            let Some((eye, r0, r1, n)) = plane_frame(c) else {
                return false;
            };
            let w0 = cross(n, r0);
            let w1 = cross(r1, n);
            let gap = c.gap;
            let band = 0.06f64;
            let margin = 0.04f64;
            let d_min = c.dmin - margin;
            let d_max = c.dmax + margin;

            let mut near = vec![false; nv];
            let mut side = vec![0.0f64; nv];
            let mut any_near = false;
            for (i, p) in verts.iter().enumerate() {
                let dx = p[0] as f64 - eye[0];
                let dy = p[1] as f64 - eye[1];
                let dz = p[2] as f64 - eye[2];
                let s = dx * n[0] + dy * n[1] + dz * n[2];
                let a0 = dx * w0[0] + dy * w0[1] + dz * w0[2];
                let a1 = dx * w1[0] + dy * w1[1] + dz * w1[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let reg = (band - s.abs())
                    .min(a0)
                    .min(a1)
                    .min(dist - d_min)
                    .min(d_max - dist);
                side[i] = s;
                if reg > -margin {
                    near[i] = true;
                    any_near = true;
                }
            }
            if !any_near {
                return true;
            }
            sides_disconnected(nv, faces, &near, &side, gap)
        }
        KnifeCut::Box(c) => {
            if c.mode == CutOp::Carve {
                return true;
            }
            let (Some(u), Some(v), Some(w)) = (unit3(c.axis_u), unit3(c.axis_v), unit3(c.axis_w)) else {
                return false;
            };
            let band = (c.gap * 2.5).max(0.06);
            let h_eff = [c.half[0] + 0.5 * c.gap, c.half[1] + 0.5 * c.gap, c.half[2] + 0.5 * c.gap];
            let mut near = vec![false; nv];
            let mut side = vec![0.0f64; nv];
            let mut any_near = false;
            for (i, p) in verts.iter().enumerate() {
                let d = box_sdf_inside_pos(
                    p[0] as f64 - c.center[0],
                    p[1] as f64 - c.center[1],
                    p[2] as f64 - c.center[2],
                    u, v, w, h_eff,
                );
                side[i] = d;
                if d.abs() < band {
                    near[i] = true;
                    any_near = true;
                }
            }
            if !any_near {
                return true;
            }
            sides_disconnected(nv, faces, &near, &side, c.gap * 0.5)
        }
        KnifeCut::Cylinder(c) => {
            if c.mode == CutOp::Carve {
                return true;
            }
            let Some(ax) = unit3(c.axis) else { return false };
            let band = (c.gap * 2.5).max(0.06);
            let r_eff = c.radius + 0.5 * c.gap;
            let hh_eff = c.half_height + 0.5 * c.gap;
            let mut near = vec![false; nv];
            let mut side = vec![0.0f64; nv];
            let mut any_near = false;
            for (i, p) in verts.iter().enumerate() {
                let d = cyl_sdf_inside_pos(
                    p[0] as f64 - c.center[0],
                    p[1] as f64 - c.center[1],
                    p[2] as f64 - c.center[2],
                    ax, r_eff, hh_eff,
                );
                side[i] = d;
                if d.abs() < band {
                    near[i] = true;
                    any_near = true;
                }
            }
            if !any_near {
                return true;
            }
            sides_disconnected(nv, faces, &near, &side, c.gap * 0.5)
        }
    }
}

/// Encode `KnifeSource` into `.npz` bytes (pure, zero disk I/O).
pub fn encode_source(src: &KnifeSource) -> Result<Vec<u8>, KernelError> {
    encode_source_arrays(src, Vec::new())
}

/// A CPU-solid source carries its original grid in the same archive as its transform and cuts.
pub fn encode_solid_source(src: &KnifeSource, grid: &[f32], bounds: f32) -> Result<Vec<u8>, KernelError> {
    encode_source_arrays(src, vec![
        ("sdf_grid", npy_from_f16_from_f32(grid, &[src.octree, src.octree, src.octree])),
        ("sdf_bounds", crate::npz_io::npy_from_f32(&[bounds], &[])),
    ])
}

fn encode_source_arrays(
    src: &KnifeSource,
    mut entries: Vec<(&str, Vec<u8>)>,
) -> Result<Vec<u8>, KernelError> {
    let cuts_json = serde_json::to_string(&src.cuts).map_err(|e| KernelError::internal(e.to_string()))?;
    let shape = if src.latent_shape.is_empty() {
        vec![src.latents.len() / 64, 64]
    } else {
        src.latent_shape.clone()
    };
    entries.extend([
            ("latents", npy_from_f16_from_f32(&src.latents, &shape)),
            ("octree", npy_from_i32_scalar(src.octree as i32)),
            ("to_aligned", npy_from_f64(&src.to_aligned, &[4, 4])),
            ("cuts", npy_from_string(&cuts_json)),
            ("shape_model", npy_from_string(if src.shape_model.is_empty() { "hy3d" } else { &src.shape_model })),
        ]);
    write_npz_bytes(&entries, false).map_err(KernelError::internal)
}

pub fn decode_solid_grid(bytes: &[u8]) -> Option<(Vec<f32>, f32)> {
    let entries = read_npz_bytes(bytes).ok()?;
    let grid = entries.get("sdf_grid")?.as_f32_vec().ok()?;
    let bounds = *entries.get("sdf_bounds")?.as_f32_vec().ok()?.first()?;
    Some((grid, bounds))
}

/// Decode `KnifeSource` from `.npz` bytes (pure, zero disk I/O).
pub fn decode_source(bytes: &[u8]) -> Option<KnifeSource> {
    let map = read_npz_bytes(bytes).ok()?;
    let lat_arr = map.get("latents")?;
    let latents = lat_arr.as_f32_vec().ok()?;
    let latent_shape = lat_arr.shape.clone();
    let min_res = if map.contains_key("sdf_grid") { 32 } else { 64 };
    let octree = map.get("octree")?.as_i32_scalar().ok()?.max(min_res) as usize;
    let mat_vec = map.get("to_aligned")?.as_f64_vec().ok()?;
    if mat_vec.len() != 16 {
        return None;
    }
    let mut to_aligned = [0.0f64; 16];
    to_aligned.copy_from_slice(&mat_vec);
    let cuts_str = map.get("cuts")?.as_string().ok()?;
    let cuts: Vec<KnifeCut> = serde_json::from_str(&cuts_str).ok()?;
    let shape_model = map
        .get("shape_model")
        .and_then(|a| a.as_string().ok())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "hy3d".to_string());
    Some(KnifeSource {
        latents,
        latent_shape,
        octree,
        to_aligned,
        cuts,
        shape_model,
    })
}

/// Number of applied knife cuts from `.npz` bytes, or `-1` if `None` or unreadable (pure).
pub fn knife_cut_count_bytes(npz_bytes: Option<&[u8]>) -> i32 {
    let Some(bytes) = npz_bytes else {
        return -1;
    };
    match read_npz_bytes(bytes)
        .ok()
        .and_then(|m| m.get("cuts").and_then(|a| a.as_string().ok()))
        .and_then(|s| serde_json::from_str::<Vec<Value>>(&s).ok())
    {
        Some(v) => v.len() as i32,
        None => -1,
    }
}

/// Pure bytes-in/bytes-out transform composition into `hp_knife.npz`.
pub fn compose_transform_bytes(npz_bytes: &[u8], mat: &[f64; 16]) -> Result<Vec<u8>, KernelError> {
    let mut src = decode_source(npz_bytes)
        .ok_or_else(|| KernelError::invalid("knife3d: invalid hp_knife NPZ bytes"))?;
    src.to_aligned = mat4_mul(mat, &src.to_aligned);
    src.cuts = transform_cuts(&src.cuts, mat);
    match decode_solid_grid(npz_bytes) {
        Some((grid, bounds)) => encode_solid_source(&src, &grid, bounds),
        None => encode_source(&src),
    }
}

/// Save `hp_knife.npz` in `.npz` format.
pub fn save_source(path: &Path, src: &KnifeSource) -> Result<(), String> {
    let bytes = encode_source(src).map_err(|e| e.message)?;
    atomic_write_bytes(path, &bytes)
}

/// Load `hp_knife.npz` (`knife3d.load_source`).
pub fn load_source(path: &Path) -> Option<KnifeSource> {
    if !path.is_file() {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    decode_source(&bytes)
}

/// Number of applied knife cuts, or `-1` if this outfit has no cached shape latents
/// (`logic_mesh.get_knife_cut_count`).
pub fn get_knife_cut_count(outfit_dir: &Path) -> i32 {
    let path = knife_src_path(outfit_dir);
    let bytes = std::fs::read(&path).ok();
    knife_cut_count_bytes(bytes.as_deref())
}

/// Compose an alignment delta `mat` into `hp_knife.npz` (`logic_mesh._knife_src_compose`).
pub fn compose_transform(outfit_dir: &Path, mat: &[f64; 16]) {
    let path = knife_src_path(outfit_dir);
    let Ok(bytes) = std::fs::read(&path) else {
        return;
    };
    if let Ok(updated) = compose_transform_bytes(&bytes, mat) {
        let _ = atomic_write_bytes(&path, &updated);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn solid_box_grid(res: usize, bounds: f32, half: f64) -> Vec<f32> {
        let bounds64 = bounds as f64;
        let step = (2.0 * bounds64) / ((res - 1) as f64);
        let mut grid = vec![0.0f32; res * res * res];
        for x in 0..res {
            let vx = x as f64 * step - bounds64;
            for y in 0..res {
                let vy = y as f64 * step - bounds64;
                for z in 0..res {
                    let vz = z as f64 * step - bounds64;
                    let d = box_sdf_inside_pos(vx, vy, vz, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [half, half, half]);
                    grid[x * res * res + y * res + z] = (0.5 * d / step) as f32;
                }
            }
        }
        grid
    }

    #[test]
    fn test_knife_source_roundtrip_and_cuts_to_raw() {
        let tmp = std::env::temp_dir().join("ps_test_knife");
        let _ = fs::create_dir_all(&tmp);
        let mat = [
            2.0, 0.0, 0.0, 0.5,
            0.0, 2.0, 0.0, 1.0,
            0.0, 0.0, 2.0, -0.5,
            0.0, 0.0, 0.0, 1.0,
        ];
        let cut = KnifeCut::Plane(PlaneCut {
            eye: [0.5, 1.0, 1.5],
            r0: [-0.2, 0.0, -1.0],
            r1: [0.2, 0.0, -1.0],
            dmin: 1.0,
            dmax: 3.0,
            gap: 0.02,
            enabled: true,
        });
        let src = KnifeSource {
            latents: vec![0.25f32; 128],
            latent_shape: vec![1, 2, 64],
            octree: 384,
            to_aligned: mat,
            cuts: vec![cut],
            shape_model: "hy3d".into(),
        };
        save_source(&knife_src_path(&tmp), &src).unwrap();
        assert_eq!(get_knife_cut_count(&tmp), 1);
        let loaded = load_source(&knife_src_path(&tmp)).unwrap();
        assert_eq!(loaded.octree, 384);
        assert_eq!(loaded.cuts.len(), 1);
        let raw = cuts_to_raw(&loaded.cuts, &loaded.to_aligned).unwrap();
        match &raw[0] {
            KnifeCutRaw::Plane(p) => {
                assert!((p.eye[0] - 0.0).abs() < 1e-6);
                assert!((p.gap - 0.01).abs() < 1e-6);
            }
            other => panic!("expected plane raw cut, got {:?}", other),
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_csg_box_and_cylinder_carve_separate_and_mirror() {
        let res = 48usize;
        let bounds = 1.0f32;
        let base = solid_box_grid(res, bounds, 0.7);
        let mid = res / 2;
        assert!(base[mid * res * res + mid * res + mid] > 0.0);

        // 1. Box Carve hollows out the center
        let mut g_carve = base.clone();
        let carved = carve_sdf_grid(
            &mut g_carve,
            res,
            bounds,
            &[KnifeCutRaw::Box(BoxCutRaw {
                kind: BoxTag::Box,
                mode: CutOp::Carve,
                center: [0.0, 0.0, 0.0],
                half: [0.3, 0.3, 0.3],
                axis_u: [1.0, 0.0, 0.0],
                axis_v: [0.0, 1.0, 0.0],
                axis_w: [0.0, 0.0, 1.0],
                gap: 0.05,
            })],
        );
        assert!(carved > 100);
        assert!(g_carve[mid * res * res + mid * res + mid] < 0.0, "center should be hollowed");
        // Outer wall at x=+0.55 remains solid
        let ix_wall = ((0.55 + 1.0) / 2.0 * (res - 1) as f64).round() as usize;
        assert!(g_carve[ix_wall * res * res + mid * res + mid] > 0.0);

        // 2. Cylinder Separate keeps center solid, carves shell at radius=0.35, keeps outer solid
        let mut g_sep = base.clone();
        let sep_voxels = carve_sdf_grid(
            &mut g_sep,
            res,
            bounds,
            &[KnifeCutRaw::Cylinder(CylinderCutRaw {
                kind: CylinderTag::Cylinder,
                mode: CutOp::Separate,
                center: [0.0, 0.0, 0.0],
                axis: [0.0, 0.0, 1.0],
                radius: 0.35,
                half_height: 0.9,
                gap: 0.1,
            })],
        );
        assert!(sep_voxels > 100);
        assert!(g_sep[mid * res * res + mid * res + mid] > 0.0, "extracted cylinder interior stays solid");
        let ix_shell = ((0.35 + 1.0) / 2.0 * (res - 1) as f64).round() as usize;
        assert!(g_sep[ix_shell * res * res + mid * res + mid] < 0.0, "cylinder boundary shell is carved");
        assert!(g_sep[ix_wall * res * res + mid * res + mid] > 0.0, "outer host stays solid");

        // 3. Mirror X expands one offset cylinder into two raw cuts
        let cyl = KnifeCut::Cylinder(CylinderCut {
            kind: CylinderTag::Cylinder,
            mode: CutOp::Separate,
            center: [0.4, 0.0, 0.0],
            axis: [1.0, 0.0, 0.0],
            radius: 0.2,
            half_height: 0.15,
            gap: 0.02,
            mirror_x: true,
            enabled: true,
        });
        let id = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let raw = cuts_to_raw(&[cyl], &id).unwrap();
        assert_eq!(raw.len(), 2);
        match (&raw[0], &raw[1]) {
            (KnifeCutRaw::Cylinder(a), KnifeCutRaw::Cylinder(b)) => {
                assert!((a.center[0] - 0.4).abs() < 1e-6);
                assert!((b.center[0] + 0.4).abs() < 1e-6);
                // Separate expands by +0.5*gap so the inner cut wall sits at the drawn wireframe.
                assert!((a.radius - 0.21).abs() < 1e-6);
                assert!((a.half_height - 0.16).abs() < 1e-6);
            }
            _ => panic!("expected 2 mirrored cylinders"),
        }

        // 4. Separate box expands by +0.5*gap while Carve box keeps exact wireframe half-extents.
        let b_sep = KnifeCut::Box(BoxCut {
            kind: BoxTag::Box,
            mode: CutOp::Separate,
            center: [0.0, 0.0, 0.0],
            half: [0.1, 0.2, 0.3],
            axis_u: [1.0, 0.0, 0.0],
            axis_v: [0.0, 1.0, 0.0],
            axis_w: [0.0, 0.0, 1.0],
            gap: 0.02,
            mirror_x: false,
            enabled: true,
        });
        let b_carve = KnifeCut::Box(BoxCut {
            kind: BoxTag::Box,
            mode: CutOp::Carve,
            center: [0.0, 0.0, 0.0],
            half: [0.1, 0.2, 0.3],
            axis_u: [1.0, 0.0, 0.0],
            axis_v: [0.0, 1.0, 0.0],
            axis_w: [0.0, 0.0, 1.0],
            gap: 0.02,
            mirror_x: false,
            enabled: true,
        });
        let r2 = cuts_to_raw(&[b_sep, b_carve], &id).unwrap();
        match (&r2[0], &r2[1]) {
            (KnifeCutRaw::Box(s), KnifeCutRaw::Box(c)) => {
                assert!((s.half[0] - 0.11).abs() < 1e-6 && (s.half[1] - 0.21).abs() < 1e-6);
                assert!((c.half[0] - 0.10).abs() < 1e-6 && (c.half[1] - 0.20).abs() < 1e-6);
            }
            _ => panic!("expected 2 raw boxes"),
        }
    }

    #[test]
    fn test_knife_source_pure_bytes_roundtrip_and_compose() {
        let id = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let src = KnifeSource {
            latents: vec![0.5f32; 128],
            latent_shape: vec![1, 2, 64],
            octree: 256,
            to_aligned: id,
            cuts: vec![KnifeCut::Plane(PlaneCut {
                eye: [0.0, 1.0, 2.0],
                r0: [-0.2, 0.0, -1.0],
                r1: [0.2, 0.0, -1.0],
                dmin: 1.0,
                dmax: 3.0,
                gap: 0.02,
                enabled: true,
            })],
            shape_model: "hy3d".into(),
        };
        let bytes = encode_source(&src).unwrap();
        assert_eq!(knife_cut_count_bytes(None), -1);
        assert_eq!(knife_cut_count_bytes(Some(&bytes)), 1);

        let shift = [
            1.0, 0.0, 0.0, 0.5,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let composed = compose_transform_bytes(&bytes, &shift).unwrap();
        let loaded = decode_source(&composed).unwrap();
        assert!((loaded.to_aligned[3] - 0.5).abs() < 1e-6);
        assert_eq!(loaded.cuts.len(), 1);
    }
}
