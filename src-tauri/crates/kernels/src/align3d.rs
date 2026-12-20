//! Pure-Rust 3D character, secondary-outfit, and prop canonical alignment.
//!
//! Aligns generated/uploaded GLB meshes to ground plane Y=0, centerline X=0/Z=0,
//! canonical scale (`target_height = 1.80m` for characters, base-outfit matching + Z-flip
//! detection for secondary outfits, and min-area-rect yaw + long-axis leveling + weapon
//! tip detection + `dims_m` sizing for props).

use std::collections::HashSet;

use serde_json::{json, Value};


fn percentile(vals: &mut [f32], p: f32) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = (p.clamp(0.0, 100.0) / 100.0) * (vals.len() - 1) as f32;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let f = idx - lo as f32;
    vals[lo] * (1.0 - f) + vals[hi] * f
}

fn percentile_f64(vals: &mut [f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = (p.clamp(0.0, 100.0) / 100.0) * (vals.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let f = idx - lo as f64;
    vals[lo] * (1.0 - f) + vals[hi] * f
}

/// Deterministic area-weighted surface sampling + all vertices (matches `_extract_world_points`).
pub fn sample_dense_points(positions: &[[f32; 3]], indices: &[u32], sample_count: usize) -> Vec<[f32; 3]> {
    let mut pts = positions.to_vec();
    let nf = indices.len() / 3;
    if sample_count == 0 || nf == 0 || positions.is_empty() {
        return pts;
    }
    let mut cdf = Vec::with_capacity(nf);
    let mut total = 0.0f64;
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= positions.len() || b >= positions.len() || c >= positions.len() {
            cdf.push(total);
            continue;
        }
        let p0 = positions[a];
        let p1 = positions[b];
        let p2 = positions[c];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let area = 0.5 * ((cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]) as f64).sqrt();
        total += area;
        cdf.push(total);
    }
    if total <= 1e-12 {
        return pts;
    }
    let mut rng = 0x517cc1b727220a95u64;
    let mut next_f = || -> f64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 11) as f64) / ((1u64 << 53) as f64)
    };
    pts.reserve(sample_count);
    for _ in 0..sample_count {
        let r = next_f() * total;
        let fi = cdf.partition_point(|&v| v < r).min(nf - 1);
        let a = indices[fi * 3] as usize;
        let b = indices[fi * 3 + 1] as usize;
        let c = indices[fi * 3 + 2] as usize;
        if a >= positions.len() || b >= positions.len() || c >= positions.len() {
            continue;
        }
        let r1 = next_f().sqrt() as f32;
        let r2 = next_f() as f32;
        let w0 = 1.0 - r1;
        let w1 = r1 * (1.0 - r2);
        let w2 = r1 * r2;
        let p0 = positions[a];
        let p1 = positions[b];
        let p2 = positions[c];
        pts.push([
            w0 * p0[0] + w1 * p1[0] + w2 * p2[0],
            w0 * p0[1] + w1 * p1[1] + w2 * p2[1],
            w0 * p0[2] + w1 * p1[2] + w2 * p2[2],
        ]);
    }
    pts
}

/// Estimate head crown Y, trimming tall narrow hats/horns/antennas above the head.
pub fn estimate_crown_y(positions: &[[f32; 3]], min_y: f32, max_y: f32) -> (f32, bool) {
    let raw_h = max_y - min_y;
    if raw_h <= 1e-5 || positions.len() < 16 {
        return (max_y, false);
    }
    let num_slices = 100usize;
    let x_min = positions
        .iter()
        .map(|p| p[0])
        .fold(f32::INFINITY, f32::min);
    let bin_w = (raw_h / 80.0).max(1e-5);
    let mut filled_w = vec![0.0f32; num_slices];
    let mut bins = HashSet::<i64>::new();

    for i in 0..num_slices {
        let lo = min_y + raw_h * (i as f32 / num_slices as f32);
        let hi = min_y + raw_h * ((i + 1) as f32 / num_slices as f32);
        bins.clear();
        for p in positions {
            let in_s = if i == num_slices - 1 {
                p[1] >= lo && p[1] <= hi
            } else {
                p[1] >= lo && p[1] < hi
            };
            if in_s {
                bins.insert(((p[0] - x_min) / bin_w).floor() as i64);
            }
        }
        filled_w[i] = bins.len() as f32 * bin_w;
    }

    let u0 = (0.50 * num_slices as f32) as usize;
    let u1 = (0.92 * num_slices as f32) as usize;
    let mut valid: Vec<f32> = filled_w[u0..u1]
        .iter()
        .copied()
        .filter(|&w| w > 0.03 * raw_h && w < 0.35 * raw_h)
        .collect();
    if valid.len() < 4 {
        valid = filled_w
            .iter()
            .copied()
            .filter(|&w| w > 0.02 * raw_h)
            .collect();
    }
    if valid.is_empty() {
        return (max_y, false);
    }
    let w_ref = percentile(&mut valid, 75.0);
    if w_ref <= 1e-5 {
        return (max_y, false);
    }

    let solid_thr = 0.62 * w_ref;
    let mut i_solid: isize = -1;
    for i in (u0..num_slices).rev() {
        if filled_w[i] >= solid_thr {
            i_solid = i as isize;
            break;
        }
    }
    if i_solid < 0 || (i_solid as usize) >= num_slices - 2 {
        return (max_y, false);
    }
    let edge_solid = min_y + raw_h * ((i_solid as usize + 1) as f32 / num_slices as f32);
    let tail_h = max_y - edge_solid;
    if tail_h <= (0.06 * raw_h).max(0.35 * w_ref) {
        return (max_y, false);
    }

    let head_thr = 0.80 * w_ref;
    let search_lo = u0.max((i_solid as usize).saturating_sub((0.30 * num_slices as f32) as usize));
    let mut i_head = i_solid as usize;
    for i in (search_lo..=i_solid as usize).rev() {
        if filled_w[i] > 1.25 * w_ref
            && i + 1 < num_slices
            && filled_w[i + 1] < 0.85 * filled_w[i]
        {
            let e = min_y + raw_h * ((i + 1) as f32 / num_slices as f32);
            return (e.clamp(min_y + 0.1 * raw_h, max_y), true);
        }
        if filled_w[i] >= head_thr && i_head == i_solid as usize {
            i_head = i;
        }
    }
    let dome_pad = (0.22 * w_ref).min(0.04 * raw_h);
    let crown_y = min_y + raw_h * ((i_head + 1) as f32 / num_slices as f32) + dome_pad;
    if crown_y >= max_y - 0.02 * raw_h {
        return (max_y, false);
    }
    (crown_y.clamp(min_y + 0.1 * raw_h, max_y), true)
}

/// Normalized forward/backward Z asymmetry of feet relative to spine.
pub fn compute_foot_z_score(
    verts: &[[f32; 3]],
    min_y: f32,
    eff_h: f32,
    center_x: f32,
    center_z: f32,
) -> f32 {
    if eff_h <= 1e-6 {
        return 0.0;
    }
    let mut z_rel: Vec<f32> = Vec::new();
    for p in verts {
        if p[1] >= min_y
            && p[1] <= min_y + 0.09 * eff_h
            && (p[0] - center_x).abs() <= 0.25 * eff_h
        {
            z_rel.push(p[2] - center_z);
        }
    }
    if z_rel.len() < 4 {
        return 0.0;
    }
    let p95 = percentile(&mut z_rel, 95.0);
    let p05 = percentile(&mut z_rel, 5.0);
    0.5 * (p95 + p05) / eff_h
}

#[derive(Clone, Debug)]
pub struct CharAnalysis {
    pub min_y: f32,
    pub max_y: f32,
    pub raw_height: f32,
    pub crown_y: f32,
    pub crown_height: f32,
    pub effective_height: f32,
    pub crown_trimmed: bool,
    pub center_x: f32,
    pub center_z: f32,
    pub foot_z_score: f32,
}

impl CharAnalysis {
    pub fn to_json(&self) -> Value {
        json!({
            "min_y": self.min_y,
            "max_y": self.max_y,
            "raw_height": self.raw_height,
            "crown_y": self.crown_y,
            "crown_height": self.crown_height,
            "effective_height": self.effective_height,
            "crown_trimmed": self.crown_trimmed,
            "center_x": self.center_x,
            "center_z": self.center_z,
            "foot_z_score": self.foot_z_score,
        })
    }
}

pub fn analyze_character(verts: &[[f32; 3]], dense_pts: &[[f32; 3]], crown_mode: bool) -> CharAnalysis {
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in verts {
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    if !min_y.is_finite() {
        min_y = 0.0;
        max_y = 0.0;
    }
    let raw_height = (max_y - min_y).max(0.0);
    let (crown_y, crown_trimmed) = if crown_mode && raw_height > 1e-6 {
        estimate_crown_y(dense_pts, min_y, max_y)
    } else {
        (max_y, false)
    };
    let crown_height = crown_y - min_y;
    let mut effective_height = if crown_mode { crown_height } else { raw_height };
    if effective_height <= 1e-6 {
        effective_height = raw_height.max(1e-4);
    }

    // Torso band [0.35 * H, 0.80 * H]
    let band_lo = min_y + 0.35 * effective_height;
    let band_hi = min_y + 0.80 * effective_height;
    let mut xs: Vec<f32> = Vec::new();
    let mut zs: Vec<f32> = Vec::new();
    for p in verts {
        if p[1] >= band_lo && p[1] <= band_hi {
            xs.push(p[0]);
            zs.push(p[2]);
        }
    }
    if xs.len() < 4 {
        xs.clear();
        zs.clear();
        for p in dense_pts {
            if p[1] >= band_lo && p[1] <= band_hi {
                xs.push(p[0]);
                zs.push(p[2]);
            }
        }
    }
    if xs.is_empty() {
        xs = verts.iter().map(|p| p[0]).collect();
        zs = verts.iter().map(|p| p[2]).collect();
    }
    let center_x = percentile(&mut xs, 50.0);
    let center_z = percentile(&mut zs, 50.0);
    let foot_z_score = compute_foot_z_score(verts, min_y, effective_height, center_x, center_z);
    CharAnalysis {
        min_y,
        max_y,
        raw_height,
        crown_y,
        crown_height,
        effective_height,
        crown_trimmed,
        center_x,
        center_z,
        foot_z_score,
    }
}

/// Build row-major 4×4 canonical transform matrix (`_apply_canonical_transform`).
pub fn canonical_transform_matrix(
    center_x: f32,
    min_y: f32,
    center_z: f32,
    scale: f32,
    flip_y_180: bool,
) -> ([f64; 16], [f64; 3]) {
    let s = scale as f64;
    let (sx, sz, tx, tz) = if flip_y_180 {
        (-s, -s, center_x as f64 * s, center_z as f64 * s)
    } else {
        (s, s, -(center_x as f64) * s, -(center_z as f64) * s)
    };
    let ty = -(min_y as f64) * s;
    let m = [
        sx,  0.0, 0.0, tx,
        0.0, s,   0.0, ty,
        0.0, 0.0, sz,  tz,
        0.0, 0.0, 0.0, 1.0,
    ];
    (m, [tx, ty, tz])
}

/// Check if secondary outfit is rotated 180° in Y relative to base (`_should_flip_facing`).
pub fn should_flip_facing(
    base_pts: &[[f32; 3]],
    base_m: &CharAnalysis,
    outfit_pts: &[[f32; 3]],
    outfit_m: &CharAnalysis,
    goal_height: f32,
) -> bool {
    let bs = base_m.foot_z_score;
    let os = outfit_m.foot_z_score;
    if bs.abs() <= 0.015 || os.abs() <= 0.015 || (bs * os) >= 0.0 {
        return false;
    }
    let b_scale = if base_m.effective_height > 1e-6 {
        goal_height / base_m.effective_height
    } else {
        1.0
    };
    let o_scale = if outfit_m.effective_height > 1e-6 {
        goal_height / outfit_m.effective_height
    } else {
        1.0
    };
    let to_canon = |pts: &[[f32; 3]], m: &CharAnalysis, s: f32, flip: bool| -> Vec<[f32; 3]> {
        let mut core: Vec<[f32; 3]> = Vec::new();
        for p in pts {
            let mut x = (p[0] - m.center_x) * s;
            let y = (p[1] - m.min_y) * s;
            let mut z = (p[2] - m.center_z) * s;
            if flip {
                x = -x;
                z = -z;
            }
            if y >= 0.0 && y <= 0.98 * goal_height {
                core.push([x, y, z]);
            }
        }
        if core.len() > 1024 {
            let step = (core.len() - 1) as f64 / 1023.0;
            let sub: Vec<[f32; 3]> = (0..1024)
                .map(|i| core[(i as f64 * step).round() as usize])
                .collect();
            return sub;
        }
        core
    };
    let b_core = to_canon(base_pts, base_m, b_scale, false);
    let o_same = to_canon(outfit_pts, outfit_m, o_scale, false);
    let o_flip = to_canon(outfit_pts, outfit_m, o_scale, true);
    if b_core.len() < 8 || o_same.len() < 8 || o_flip.len() < 8 {
        return true;
    }
    let mean_nn = |qs: &[[f32; 3]]| -> f64 {
        let mut sum = 0.0f64;
        for q in qs {
            let mut best = f32::INFINITY;
            for b in &b_core {
                let dx = q[0] - b[0];
                let dy = q[1] - b[1];
                let dz = q[2] - b[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best {
                    best = d2;
                }
            }
            sum += (best as f64).sqrt();
        }
        sum / qs.len() as f64
    };
    let d_same = mean_nn(&o_same);
    let d_flip = mean_nn(&o_flip);
    d_flip <= d_same * 1.02
}

/// Compute 4×4 matrix & metrics to canonicalize a character mesh (`canonicalize_character_glb`).
pub fn character_canonical_matrix(
    positions: &[[f32; 3]],
    indices: &[u32],
    target_height: f32,
) -> ([f64; 16], Value) {
    if positions.is_empty() {
        let id = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        return (
            id,
            json!({"scale_factor": 1.0, "translation": [0.0, 0.0, 0.0], "flipped_z": false}),
        );
    }
    let dense = sample_dense_points(positions, indices, 12000);
    let m = analyze_character(positions, &dense, true);
    let scale = if m.effective_height > 1e-6 {
        target_height.max(0.1) / m.effective_height
    } else {
        1.0
    };
    let (mat, tr) = canonical_transform_matrix(m.center_x, m.min_y, m.center_z, scale, false);
    let metrics = json!({
        "min_y": m.min_y,
        "max_y": m.max_y,
        "raw_height": m.raw_height,
        "crown_y": m.crown_y,
        "crown_height": m.crown_height,
        "effective_height": m.effective_height,
        "crown_trimmed": m.crown_trimmed,
        "center_x": m.center_x,
        "center_z": m.center_z,
        "foot_z_score": m.foot_z_score,
        "scale_factor": scale,
        "translation": [tr[0], tr[1], tr[2]],
        "flipped_z": false,
        "target_height": target_height,
        "aligned_min_y": 0.0,
        "aligned_max_y": m.raw_height * scale,
        "aligned_crown_height": m.effective_height * scale,
        "total_height": m.raw_height * scale,
    });
    (mat, metrics)
}

/// Compute 4×4 matrix & metrics to align a secondary outfit mesh to the Default Outfit base mesh
/// (`align_outfit_glb_to_base`).
pub fn outfit_to_base_matrix(
    outfit_pos: &[[f32; 3]],
    outfit_idx: &[u32],
    base_pos: &[[f32; 3]],
    base_idx: &[u32],
    target_height: Option<f32>,
) -> ([f64; 16], Value) {
    let base_dense = sample_dense_points(base_pos, base_idx, 12000);
    let base_m = analyze_character(base_pos, &base_dense, true);
    let mut goal_h = target_height.unwrap_or(base_m.crown_height);
    if goal_h <= 1e-6 {
        goal_h = 1.80;
    }

    let out_dense = sample_dense_points(outfit_pos, outfit_idx, 12000);
    let out_m = analyze_character(outfit_pos, &out_dense, true);
    let flip = should_flip_facing(&base_dense, &base_m, &out_dense, &out_m, goal_h);
    let scale = if out_m.effective_height > 1e-6 {
        goal_h / out_m.effective_height
    } else {
        1.0
    };
    let (mat, tr) = canonical_transform_matrix(out_m.center_x, out_m.min_y, out_m.center_z, scale, flip);

    let mut om_json = out_m.to_json();
    if let Some(obj) = om_json.as_object_mut() {
        obj.insert("scale_factor".into(), json!(scale));
        obj.insert("translation".into(), json!([tr[0], tr[1], tr[2]]));
        obj.insert("aligned_min_y".into(), json!(0.0));
        obj.insert("aligned_max_y".into(), json!(out_m.raw_height * scale));
        obj.insert("aligned_crown_height".into(), json!(out_m.effective_height * scale));
    }
    let report = json!({
        "scale_factor": scale,
        "translation": [tr[0], tr[1], tr[2]],
        "flipped_z": flip,
        "target_height": goal_h,
        "base_metrics": base_m.to_json(),
        "outfit_metrics": om_json,
    });
    (mat, report)
}

/// `outfit_to_base_matrix` under a kind-neutral name (the studio kernel names no asset kind).
pub use self::outfit_to_base_matrix as fit_to_base_matrix;

pub fn matrix_to_json(m: &[f64; 16]) -> Value {
    json!([
        [m[0], m[1], m[2], m[3]],
        [m[4], m[5], m[6], m[7]],
        [m[8], m[9], m[10], m[11]],
        [m[12], m[13], m[14], m[15]],
    ])
}

// --------------------------------------------------------------------------------------
// Props & vehicles: canonical alignment (yaw, long-axis leveling, weapon tip, dims_m)
// --------------------------------------------------------------------------------------

fn yaw_mat3(deg: f64) -> [[f64; 3]; 3] {
    let r = deg.to_radians();
    let mut c = r.cos();
    let mut s = r.sin();
    if c.abs() < 1e-12 { c = 0.0; }
    if s.abs() < 1e-12 { s = 0.0; }
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

fn mat3_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// 2D Andrew's monotone chain convex hull.
fn convex_hull_2d(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    p.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
    if p.len() < 3 {
        return p;
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| -> f64 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower = Vec::new();
    for &pt in &p {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], pt) <= 0.0 {
            lower.pop();
        }
        lower.push(pt);
    }
    let mut upper = Vec::new();
    for &pt in p.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], pt) <= 0.0 {
            upper.pop();
        }
        upper.push(pt);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Minimum-area bounding rectangle of 2D XZ points -> `(angle_rad, ext1, ext2)`.
fn min_area_rect(xz: &[[f64; 2]]) -> (f64, f64, f64) {
    if xz.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_z, mut max_z) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in xz {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_z = min_z.min(p[1]);
        max_z = max_z.max(p[1]);
    }
    let aabb_x = max_x - min_x;
    let aabb_z = max_z - min_z;
    let aabb_area = aabb_x * aabb_z;
    if xz.len() < 3 || aabb_area <= 1e-12 {
        return (0.0, aabb_x, aabb_z);
    }
    let hull = convex_hull_2d(xz);
    if hull.len() < 3 {
        return (0.0, aabb_x, aabb_z);
    }
    let half_pi = std::f64::consts::FRAC_PI_2;
    let mut best = (aabb_area, 0.0f64, aabb_x, aabb_z);
    for i in 0..hull.len() {
        let a_pt = hull[i];
        let b_pt = hull[(i + 1) % hull.len()];
        let ang = (b_pt[1] - a_pt[1]).atan2(b_pt[0] - a_pt[0]).rem_euclid(half_pi);
        let (s, c) = ang.sin_cos();
        let (mut p1_min, mut p1_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut p2_min, mut p2_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for h in &hull {
            let v1 = h[0] * c + h[1] * s;
            let v2 = -h[0] * s + h[1] * c;
            p1_min = p1_min.min(v1);
            p1_max = p1_max.max(v1);
            p2_min = p2_min.min(v2);
            p2_max = p2_max.max(v2);
        }
        let e1 = p1_max - p1_min;
        let e2 = p2_max - p2_min;
        if e1 * e2 < best.0 {
            best = (e1 * e2, ang, e1, e2);
        }
    }
    if aabb_area <= best.0 * 1.04 {
        (0.0, aabb_x, aabb_z)
    } else {
        (best.1, best.2, best.3)
    }
}

fn guess_prop_yaw(verts: &[[f64; 3]], long_axis: &str) -> (f64, Value) {
    let xz: Vec<[f64; 2]> = verts.iter().map(|v| [v[0], v[2]]).collect();
    let (ang, e1, e2) = min_area_rect(&xz);
    let d1 = [ang.cos(), ang.sin()];
    let d2 = [-ang.sin(), ang.cos()];
    let (long_d, short_d) = if e1 >= e2 { (d1, d2) } else { (d2, d1) };
    let long_e = e1.max(e2);
    let short_e = e1.min(e2).max(1e-9);
    let square = long_e / short_e < 1.08;
    let neg = |v: [f64; 2]| [-v[0], -v[1]];
    let (cands, pref_raw): (Vec<[f64; 2]>, [f64; 2]) = if long_axis == "z" {
        let c = if square {
            vec![d1, neg(d1), d2, neg(d2)]
        } else {
            vec![long_d, neg(long_d)]
        };
        (c, [1.0, 0.35])
    } else {
        let c = if square {
            vec![d1, neg(d1), d2, neg(d2)]
        } else {
            vec![short_d, neg(short_d)]
        };
        (c, [0.35, 1.0])
    };
    let pl = (pref_raw[0] * pref_raw[0] + pref_raw[1] * pref_raw[1]).sqrt();
    let pref = [pref_raw[0] / pl, pref_raw[1] / pl];
    let mut best_f = cands[0];
    let mut best_dot = f64::NEG_INFINITY;
    for v in cands {
        let d = v[0] * pref[0] + v[1] * pref[1];
        if d > best_dot {
            best_dot = d;
            best_f = v;
        }
    }
    let mut yaw = (-best_f[0].atan2(best_f[1])).to_degrees();
    yaw = (yaw + 180.0).rem_euclid(360.0) - 180.0;
    if yaw.abs() < 1e-6 {
        yaw = 0.0;
    }
    (
        yaw,
        json!({
            "rect_angle_deg": ang.to_degrees(),
            "aspect": long_e / short_e,
            "square_footprint": square,
        }),
    )
}

/// 3×3 symmetric Jacobi eigendecomposition returning eigenvalues & eigenvectors sorted descending.
fn sym_eigh_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let (mut p, mut q) = (0, 1);
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off { max_off = a[0][2].abs(); p = 0; q = 2; }
        if a[1][2].abs() > max_off { max_off = a[1][2].abs(); p = 1; q = 2; }
        if max_off < 1e-15 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    let mut order = [0, 1, 2];
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let vals = [a[order[0]][order[0]], a[order[1]][order[1]], a[order[2]][order[2]]];
    // Return rows as eigenvectors
    let mut axes = [[0.0f64; 3]; 3];
    for (row, &col) in order.iter().enumerate() {
        axes[row] = [v[0][col], v[1][col], v[2][col]];
    }
    (vals, axes)
}

/// Lay a tilted elongated item (weapon/vehicle) level along the ground plane (`_level_long_item`).
fn level_long_item(verts: &[[f64; 3]], min_elong: f64, min_tilt_deg: f64) -> ([[f64; 3]; 3], Option<Value>) {
    let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    if verts.len() < 8 {
        return (id, None);
    }
    let mut mean = [0.0f64; 3];
    for v in verts {
        mean[0] += v[0];
        mean[1] += v[1];
        mean[2] += v[2];
    }
    let inv_n = 1.0 / verts.len() as f64;
    mean[0] *= inv_n;
    mean[1] *= inv_n;
    mean[2] *= inv_n;
    let mut cov = [[0.0f64; 3]; 3];
    for v in verts {
        let d = [v[0] - mean[0], v[1] - mean[1], v[2] - mean[2]];
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += d[r] * d[c];
            }
        }
    }
    let (_, axes) = sym_eigh_3x3(cov);
    let mut ext = [0.0f64; 3];
    for k in 0..3 {
        let ax = axes[k];
        let (mut mn, mut mx) = (f64::INFINITY, f64::NEG_INFINITY);
        for v in verts {
            let p = (v[0] - mean[0]) * ax[0] + (v[1] - mean[1]) * ax[1] + (v[2] - mean[2]) * ax[2];
            mn = mn.min(p);
            mx = mx.max(p);
        }
        ext[k] = mx - mn;
    }
    if ext[1] <= 1e-9 || ext[0] / ext[1] < min_elong {
        return (id, None);
    }
    let sgn = if axes[0][1] >= 0.0 { 1.0 } else { -1.0 };
    let a = [axes[0][0] * sgn, axes[0][1] * sgn, axes[0][2] * sgn];
    let tilt = a[1].abs().clamp(0.0, 1.0).asin().to_degrees();
    if tilt < min_tilt_deg {
        return (id, None);
    }
    let mut h = [a[0], 0.0, a[2]];
    let mut hl = (h[0] * h[0] + h[2] * h[2]).sqrt();
    if hl < 1e-6 {
        h = [axes[1][0], 0.0, axes[1][2]];
        hl = (h[0] * h[0] + h[2] * h[2]).sqrt();
        if hl < 1e-6 {
            h = [1.0, 0.0, 0.0];
            hl = 1.0;
        }
    }
    h[0] /= hl;
    h[2] /= hl;
    let mut k = [
        a[1] * h[2] - a[2] * h[1],
        a[2] * h[0] - a[0] * h[2],
        a[0] * h[1] - a[1] * h[0],
    ];
    let s = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
    let cth = a[0] * h[0] + a[1] * h[1] + a[2] * h[2];
    if s < 1e-9 {
        return (id, None);
    }
    k[0] /= s;
    k[1] /= s;
    k[2] /= s;
    let km = [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]];
    let k2 = mat3_mul(&km, &km);
    let mut rm = id;
    for r in 0..3 {
        for c in 0..3 {
            rm[r][c] += s * km[r][c] + (1.0 - cth) * k2[r][c];
        }
    }
    let info = json!({
        "leveled_tilt_deg": (tilt * 100.0).round() / 100.0,
        "elongation": ((ext[0] / ext[1]) * 100.0).round() / 100.0,
    });
    (rm, Some(info))
}

/// Detect business end of a weapon lying along Z: `+1` (+Z), `-1` (-Z), or `0` (`_tip_end_sign`).
fn tip_end_sign(verts: &[[f64; 3]], nb: usize) -> (i32, Value) {
    if verts.len() < 30 {
        return (0, json!({}));
    }
    let (mut z0, mut z1) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in verts {
        z0 = z0.min(v[2]);
        z1 = z1.max(v[2]);
    }
    if z1 - z0 <= 1e-9 {
        return (0, json!({}));
    }
    let mut bins: Vec<Vec<[f64; 2]>> = vec![Vec::new(); nb];
    for v in verts {
        let b = (((v[2] - z0) / (z1 - z0) * nb as f64).floor() as isize).clamp(0, nb as isize - 1) as usize;
        bins[b].push([v[0], v[1]]);
    }
    let mut s = vec![f64::NAN; nb];
    let mut ok_vals = Vec::new();
    for i in 0..nb {
        if bins[i].len() >= 4 {
            let mut xs: Vec<f64> = bins[i].iter().map(|p| p[0]).collect();
            let mut ys: Vec<f64> = bins[i].iter().map(|p| p[1]).collect();
            let wx = (percentile_f64(&mut xs, 97.0) - percentile_f64(&mut xs, 3.0)).max(1e-9);
            let wy = (percentile_f64(&mut ys, 97.0) - percentile_f64(&mut ys, 3.0)).max(1e-9);
            s[i] = wx * wy;
            ok_vals.push(s[i]);
        }
    }
    if ok_vals.len() < nb / 2 {
        return (0, json!({}));
    }
    let med = percentile_f64(&mut ok_vals, 50.0);
    let mut i_max = 0usize;
    let mut v_max = f64::NEG_INFINITY;
    for (i, &val) in s.iter().enumerate() {
        if val.is_finite() && val > v_max {
            v_max = val;
            i_max = i;
        }
    }
    let t = (i_max as f64 + 0.5) / nb as f64;
    let bulge = v_max / med.max(1e-12);
    let mut info = json!({
        "tip_bulge": (bulge * 100.0).round() / 100.0,
        "tip_bulge_at": (t * 100.0).round() / 100.0,
    });
    if bulge >= 1.8 && ((0.1..0.42).contains(&t) || (0.58..0.9).contains(&t)) {
        info["tip_rule"] = json!("cross-guard");
        return (if t > 0.5 { -1 } else { 1 }, info);
    }
    if bulge >= 2.5 && (t <= 0.1 || t >= 0.9) {
        info["tip_rule"] = json!("head");
        return (if t > 0.5 { 1 } else { -1 }, info);
    }
    let k = ((0.12 * nb as f64).round() as usize).max(2).min(nb);
    let mean_fin = |sl: &[f64]| -> Option<f64> {
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for &x in sl {
            if x.is_finite() {
                sum += x;
                cnt += 1;
            }
        }
        if cnt > 0 { Some(sum / cnt as f64) } else { None }
    };
    if let (Some(a), Some(b)) = (mean_fin(&s[..k]), mean_fin(&s[nb - k..])) {
        if a.min(b) < 0.6 * a.max(b) {
            info["tip_rule"] = json!("thin end");
            return (if b < a { 1 } else { -1 }, info);
        }
    }
    (0, info)
}

/// Compute 4×4 row-major matrix and exact `align_metrics` JSON for a prop mesh
/// (`align3d.prop_canonical_matrix`).
pub fn prop_canonical_matrix(
    positions: &[[f32; 3]],
    size_dim: &str,
    size_m: Option<f32>,
    quarter_turns: i32,
    flip: bool,
    auto_forward: bool,
    long_axis: &str,
    tip_forward: bool,
) -> ([f64; 16], Value) {
    if positions.is_empty() {
        let id = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        return (id, json!({"prop": true, "scale_factor": 1.0, "translation": [0.0, 0.0, 0.0]}));
    }
    let raw_v: Vec<[f64; 3]> = positions
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect();
    let (l_mat, level_info) = if auto_forward && long_axis == "z" {
        level_long_item(&raw_v, 2.5, 8.0)
    } else {
        ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], None)
    };
    let leveled_v: Vec<[f64; 3]> = raw_v.iter().map(|&v| mat3_vec(&l_mat, v)).collect();
    let (mut auto_yaw, mut guess) = if auto_forward {
        guess_prop_yaw(&leveled_v, long_axis)
    } else {
        (0.0, json!({}))
    };
    if let Some(li) = level_info {
        if let (Some(gm), Some(lm)) = (guess.as_object_mut(), li.as_object()) {
            for (k, v) in lm {
                gm.insert(k.clone(), v.clone());
            }
        }
    }
    let is_sq = guess
        .get("square_footprint")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if auto_forward && tip_forward && long_axis == "z" && !is_sq {
        let ry = yaw_mat3(auto_yaw);
        let yv: Vec<[f64; 3]> = leveled_v.iter().map(|&v| mat3_vec(&ry, v)).collect();
        let (sgn, mut tip) = tip_end_sign(&yv, 24);
        tip["tip_flipped"] = json!(sgn < 0);
        if sgn < 0 {
            auto_yaw = (auto_yaw + 360.0).rem_euclid(360.0) - 180.0;
        }
        if let (Some(gm), Some(tm)) = (guess.as_object_mut(), tip.as_object()) {
            for (k, v) in tm {
                gm.insert(k.clone(), v.clone());
            }
        }
    }

    let yaw = auto_yaw + 90.0 * (quarter_turns as f64) + if flip { 180.0 } else { 0.0 };
    let ry = yaw_mat3(yaw);
    let r_full = mat3_mul(&ry, &l_mat);

    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &v in &leveled_v {
        let rv = mat3_vec(&ry, v);
        for a in 0..3 {
            lo[a] = lo[a].min(rv[a]);
            hi[a] = hi[a].max(rv[a]);
        }
    }
    let ext = [
        (hi[0] - lo[0]).max(1e-9),
        (hi[1] - lo[1]).max(1e-9),
        (hi[2] - lo[2]).max(1e-9),
    ];
    let dim = match size_dim {
        "length" | "width" | "height" => size_dim,
        _ => "height",
    };
    let cur = match dim {
        "width" => ext[0],
        "length" => ext[2],
        _ => ext[1],
    };
    let scale = match size_m {
        Some(sm) if sm > 0.0 && cur > 1e-9 => (sm as f64) / cur,
        _ => 1.0,
    };
    let centre = [(lo[0] + hi[0]) * 0.5, lo[1], (lo[2] + hi[2]) * 0.5];
    let tx = -scale * centre[0];
    let ty = -scale * centre[1];
    let tz = -scale * centre[2];
    let m = [
        scale * r_full[0][0], scale * r_full[0][1], scale * r_full[0][2], tx,
        scale * r_full[1][0], scale * r_full[1][1], scale * r_full[1][2], ty,
        scale * r_full[2][0], scale * r_full[2][1], scale * r_full[2][2], tz,
        0.0,                  0.0,                  0.0,                  1.0,
    ];
    let dims = json!({
        "width": ext[0] * scale,
        "height": ext[1] * scale,
        "length": ext[2] * scale,
    });
    let eff_size_m = match size_m {
        Some(sm) if sm > 0.0 => sm as f64,
        _ => dims[dim].as_f64().unwrap_or(1.0),
    };
    let mut metrics = json!({
        "prop": true,
        "matrix": matrix_to_json(&m),
        "auto_yaw_deg": auto_yaw,
        "yaw_deg": yaw,
        "quarter_turns": quarter_turns,
        "flip": flip,
        "long_axis": long_axis,
        "forward": "+Z",
        "size_dim": dim,
        "size_m": eff_size_m,
        "scale_factor": scale,
        "translation": [tx, ty, tz],
        "dims_m": dims,
        "aligned_min_y": 0.0,
        "aligned_max_y": ext[1] * scale,
    });
    if guess.as_object().map(|o| !o.is_empty()).unwrap_or(false) {
        metrics["forward_guess"] = guess;
    }
    (m, metrics)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prop_canonical_matrix_emits_dims_m() {
        let positions = vec![
            [-1.0, 0.5, -2.0],
            [1.0, 0.5, -2.0],
            [1.0, 2.5, -2.0],
            [-1.0, 2.5, -2.0],
            [-1.0, 0.5, 2.0],
            [1.0, 0.5, 2.0],
            [1.0, 2.5, 2.0],
            [-1.0, 2.5, 2.0],
        ];
        let (_m, metrics) = prop_canonical_matrix(&positions, "length", Some(4.0), 0, false, true, "z", false);
        assert_eq!(metrics["prop"], json!(true));
        let len = metrics["dims_m"]["length"].as_f64().unwrap();
        assert!((len - 4.0).abs() < 1e-4, "expected length ~4.0, got {}", len);
    }

    #[test]
    fn test_prop_canonical_matrix_long_axis_x_vs_z() {
        // Cart-like box: width 0.82 (X), height 0.60 (Y), length 1.20 (Z)
        let positions = vec![
            [-0.41, 0.0, -0.60],
            [0.41, 0.0, -0.60],
            [0.41, 0.60, -0.60],
            [-0.41, 0.60, -0.60],
            [-0.41, 0.0, 0.60],
            [0.41, 0.0, 0.60],
            [0.41, 0.60, 0.60],
            [-0.41, 0.60, 0.60],
        ];
        // "other" category (long_axis = "x"): longest extent along X (width), short side faces +Z
        let (_mx, mx_metrics) =
            prop_canonical_matrix(&positions, "height", Some(1.0), 0, false, true, "x", false);
        assert!((mx_metrics["auto_yaw_deg"].as_f64().unwrap() + 90.0).abs() < 1e-4);
        assert!((mx_metrics["dims_m"]["width"].as_f64().unwrap() - 2.0).abs() < 1e-4);
        assert!((mx_metrics["dims_m"]["length"].as_f64().unwrap() - (0.82 / 0.60)).abs() < 1e-3);

        // "vehicle" category (long_axis = "z"): longest extent along Z (length)
        let (_mz, mz_metrics) =
            prop_canonical_matrix(&positions, "height", Some(1.0), 0, false, true, "z", false);
        assert!(mz_metrics["auto_yaw_deg"].as_f64().unwrap().abs() < 1e-4);
        assert!((mz_metrics["dims_m"]["length"].as_f64().unwrap() - 2.0).abs() < 1e-4);
    }
}
