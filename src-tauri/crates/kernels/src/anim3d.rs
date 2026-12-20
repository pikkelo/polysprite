//! Procedural game animation library, `.bvh`/`.glb` humanoid retargeter,
//! compact NumPy `.npz` codec, and game-engine wiggle/cutout shader templates.
//!
//! All clips target Polysprite's canonical 22-bone Mixamo hierarchy where every
//! joint has identity bind-pose rotation `[0, 0, 0, 1]` in Y-up world space
//! (+Z forward, +X character left, -X character right).

use std::collections::{BTreeMap, HashMap};
use std::io::{Cursor, Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

pub const MIXAMO_22_BARE_NAMES: [&str; 22] = [
    "Hips",          // 0
    "Spine",         // 1
    "Spine1",        // 2
    "Spine2",        // 3
    "Neck",          // 4
    "Head",          // 5
    "LeftShoulder",  // 6
    "LeftArm",       // 7
    "LeftForeArm",   // 8
    "LeftHand",      // 9
    "RightShoulder", // 10
    "RightArm",      // 11
    "RightForeArm",  // 12
    "RightHand",     // 13
    "LeftUpLeg",     // 14
    "LeftLeg",       // 15
    "LeftFoot",      // 16
    "LeftToeBase",   // 17
    "RightUpLeg",    // 18
    "RightLeg",      // 19
    "RightFoot",     // 20
    "RightToeBase",  // 21
];

pub const MIXAMO_22_PARENTS: [i32; 22] = [
    -1,
    0, 1, 2, 3, 4,
    3, 6, 7, 8,
    3, 10, 11, 12,
    0, 14, 15, 16,
    0, 18, 19, 20,
];

pub const CLIP_LIBRARY_SPEC: &[(&str, &str, bool, f32)] = &[
    ("Idle_Breathe", "Idle", true, 2.4),
    ("Idle_Alert", "Ready", true, 1.8),
    ("Walk_Cycle", "Walk", true, 1.2),
    ("Run_Cycle", "Run", true, 0.76),
    ("Jump_Arc", "Jump", true, 1.2),
    ("Fall_Loop", "Fall", false, 1.0),
    ("Attack_Slash", "Attack", true, 1.0),
    ("Cast_Spell", "Cast", false, 1.6),
    ("Hurt_Flinch", "Hurt", false, 0.8),
    ("Sit_Pose", "Sit", false, 2.4),
    ("Wave_Hello", "Wave", true, 2.0),
];

pub fn default_selected_clips() -> Vec<String> {
    CLIP_LIBRARY_SPEC
        .iter()
        .filter(|&&(_, _, def, _)| def)
        .map(|&(id, _, _, _)| id.to_string())
        .collect()
}

#[derive(Clone, Debug)]
pub struct BuiltinClip {
    pub name: String,
    pub times: Vec<f32>,
    pub rotations: BTreeMap<usize, Vec<[f32; 4]>>,
    pub hips_translation: Vec<[f32; 3]>,
}

#[derive(Clone, Debug)]
pub struct AnimClip {
    pub id: String,
    pub name: String,
    pub duration: f32,
    pub frames: usize,
    pub times: Vec<f32>,
    pub rotations: BTreeMap<usize, Vec<[f32; 4]>>,
    pub hips_offset: Vec<[f32; 3]>,
}

// =========================================================================
// Quaternion Math ([x, y, z, w] matching glTF 2.0 & scipy)
// =========================================================================

pub fn quat_identity() -> [f64; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

pub fn quat_norm(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1e-12 {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

pub fn quat_axis_angle(axis: [f64; 3], angle_rad: f64) -> [f64; 4] {
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if norm < 1e-12 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let half = 0.5 * angle_rad;
    let s = half.sin() / norm;
    [axis[0] * s, axis[1] * s, axis[2] * s, half.cos()]
}

pub fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

pub fn quat_inv(q: [f64; 4]) -> [f64; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 > 1e-12 {
        [-q[0] / n2, -q[1] / n2, -q[2] / n2, q[3] / n2]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

pub fn quat_apply(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let qn = quat_norm(q);
    let [qx, qy, qz, qw] = qn;
    let tx = 2.0 * (qy * v[2] - qz * v[1]);
    let ty = 2.0 * (qz * v[0] - qx * v[2]);
    let tz = 2.0 * (qx * v[1] - qy * v[0]);
    [
        v[0] + qw * tx + (qy * tz - qz * ty),
        v[1] + qw * ty + (qz * tx - qx * tz),
        v[2] + qw * tz + (qx * ty - qy * tx),
    ]
}

pub fn quat_slerp(a: [f64; 4], b: [f64; 4], t: f64) -> [f64; 4] {
    let qa = quat_norm(a);
    let mut qb = quat_norm(b);
    let mut dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
    if dot < 0.0 {
        dot = -dot;
        qb = [-qb[0], -qb[1], -qb[2], -qb[3]];
    }
    if dot > 0.9995 {
        return quat_norm([
            qa[0] + t * (qb[0] - qa[0]),
            qa[1] + t * (qb[1] - qa[1]),
            qa[2] + t * (qb[2] - qa[2]),
            qa[3] + t * (qb[3] - qa[3]),
        ]);
    }
    let theta = dot.clamp(-1.0, 1.0).acos();
    let sin_t = theta.sin();
    let s0 = ((1.0 - t) * theta).sin() / sin_t;
    let s1 = (t * theta).sin() / sin_t;
    quat_norm([
        s0 * qa[0] + s1 * qb[0],
        s0 * qa[1] + s1 * qb[1],
        s0 * qa[2] + s1 * qb[2],
        s0 * qa[3] + s1 * qb[3],
    ])
}

/// Convert a 3x3 row-major orthonormal rotation matrix to unit quaternion `[x, y, z, w]`.
pub fn quat_from_rot_mat(m: [[f64; 3]; 3]) -> [f64; 4] {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
            0.25 * s,
        ]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        [
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[2][1] - m[1][2]) / s,
        ]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        [
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
            (m[0][2] - m[2][0]) / s,
        ]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        [
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
            (m[1][0] - m[0][1]) / s,
        ]
    };
    quat_norm(q)
}

fn rx(a: f64) -> [f64; 4] {
    quat_axis_angle([1.0, 0.0, 0.0], a)
}

fn ry(a: f64) -> [f64; 4] {
    quat_axis_angle([0.0, 1.0, 0.0], a)
}

fn rz(a: f64) -> [f64; 4] {
    quat_axis_angle([0.0, 0.0, 1.0], a)
}

fn qchain(quats: &[[f64; 4]]) -> [f64; 4] {
    let mut out = quat_identity();
    for &q in quats {
        out = quat_mul(out, q);
    }
    out
}

fn qf32(q: [f64; 4]) -> [f32; 4] {
    [q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32]
}

fn tile_q(q: [f64; 4], n: usize) -> Vec<[f32; 4]> {
    vec![qf32(q); n]
}

fn linspace(start: f64, end: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![start];
    }
    let denom = (n - 1) as f64;
    (0..n)
        .map(|i| start + (end - start) * (i as f64 / denom))
        .collect()
}

fn percentile_f64(vals: &mut [f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = (p.clamp(0.0, 100.0) / 100.0) * (vals.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    vals[lo] * (1.0 - frac) + vals[hi] * frac
}

fn v3_norm(a: [f32; 3], b: [f32; 3]) -> f64 {
    let dx = (a[0] - b[0]) as f64;
    let dy = (a[1] - b[1]) as f64;
    let dz = (a[2] - b[2]) as f64;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

// =========================================================================
// Clearance Metrics & All 11 Procedural Built-In Clips
// =========================================================================

struct ClearanceMetrics {
    bind_abduct_l: f64,
    bind_abduct_r: f64,
    clav_drop: f64,
    arm_drop_l: f64,
    arm_drop_r: f64,
    q_drop_l: [f64; 4],
    q_drop_r: [f64; 4],
    adduct_idle_l: f64,
    adduct_idle_r: f64,
    hips_comp_idle: f64,
    adduct_walk_l: f64,
    adduct_walk_r: f64,
    hips_comp_walk: f64,
    leg_len: f64,
}

fn clearance_metrics(
    joints: Option<&[[f32; 3]]>,
    verts: Option<&[[f32; 3]]>,
) -> ClearanceMetrics {
    let mut bind_abduct_l = 0.5 * std::f64::consts::PI;
    let mut bind_abduct_r = 0.5 * std::f64::consts::PI;
    let mut target_arm_hang = 0.22f64;
    let mut splay_l = 0.09f64;
    let mut splay_r = 0.09f64;
    let mut leg_len_l = 0.78f64;
    let mut leg_len_r = 0.78f64;

    if let Some(j) = joints {
        if j.len() >= 22 {
            let vl_x = (j[8][0] - j[7][0]) as f64;
            let vl_y = (j[8][1] - j[7][1]) as f64;
            let vr_x = (j[12][0] - j[11][0]) as f64;
            let vr_y = (j[12][1] - j[11][1]) as f64;
            bind_abduct_l = vl_x.max(0.05).atan2(-vl_y);
            bind_abduct_r = (-vr_x).max(0.05).atan2(-vr_y);

            let cx = j[0][0] as f64;
            let sh_arm_x = 0.5 * ((j[7][0] as f64 - cx).abs() + (j[11][0] as f64 - cx).abs());
            let l_arm_len = (0.5 * (v3_norm(j[9], j[7]) + v3_norm(j[13], j[11]))).max(0.25);

            if let Some(vs) = verts {
                if !vs.is_empty() {
                    let y_lo = j[14][1] as f64 - 0.10;
                    let y_hi = j[2][1] as f64;
                    let mut waist_dx: Vec<f64> = vs
                        .iter()
                        .filter_map(|p| {
                            let y = p[1] as f64;
                            let dx = (p[0] as f64 - cx).abs();
                            if y >= y_lo && y <= y_hi && dx < sh_arm_x + 0.04 {
                                Some(dx)
                            } else {
                                None
                            }
                        })
                        .collect();
                    let torso_half_w = if waist_dx.len() >= 8 {
                        percentile_f64(&mut waist_dx, 95.0)
                    } else {
                        0.17
                    };
                    let req_dx = ((torso_half_w + 0.045 + 0.035) - sh_arm_x).max(0.0);
                    let min_hang = (req_dx / l_arm_len).min(0.45).asin();
                    target_arm_hang = min_hang.max(0.20).clamp(0.19, 0.30);
                }
            }

            splay_l = ((j[16][0] - j[14][0]) as f64)
                .max(0.0)
                .atan2(((j[14][1] - j[16][1]) as f64).max(0.25));
            splay_r = ((j[18][0] - j[20][0]) as f64)
                .max(0.0)
                .atan2(((j[18][1] - j[20][1]) as f64).max(0.25));
            leg_len_l = v3_norm(j[14], j[16]);
            leg_len_r = v3_norm(j[18], j[20]);
        }
    }

    let clav_drop = 0.07f64;
    let arm_drop_l = (bind_abduct_l - target_arm_hang - clav_drop).clamp(0.45, 1.38);
    let arm_drop_r = (bind_abduct_r - target_arm_hang - clav_drop).clamp(0.45, 1.38);

    let adduct_idle_l = (splay_l - 0.085).clamp(0.0, 0.30);
    let adduct_idle_r = (splay_r - 0.085).clamp(0.0, 0.30);
    let hips_comp_idle = 0.5
        * (leg_len_l * ((splay_l - adduct_idle_l).max(0.0).cos() - splay_l.cos())
            + leg_len_r * ((splay_r - adduct_idle_r).max(0.0).cos() - splay_r.cos()));

    let adduct_walk_l = (splay_l - 0.045).clamp(0.0, 0.34);
    let adduct_walk_r = (splay_r - 0.045).clamp(0.0, 0.34);
    let hips_comp_walk = 0.5
        * (leg_len_l * ((splay_l - adduct_walk_l).max(0.0).cos() - splay_l.cos())
            + leg_len_r * ((splay_r - adduct_walk_r).max(0.0).cos() - splay_r.cos()));

    ClearanceMetrics {
        bind_abduct_l,
        bind_abduct_r,
        clav_drop,
        arm_drop_l,
        arm_drop_r,
        q_drop_l: rz(-arm_drop_l),
        q_drop_r: rz(arm_drop_r),
        adduct_idle_l,
        adduct_idle_r,
        hips_comp_idle,
        adduct_walk_l,
        adduct_walk_r,
        hips_comp_walk,
        leg_len: 0.5 * (leg_len_l + leg_len_r),
    }
}

fn eval_envelope(u: f64, knots: &[(f64, f64)]) -> f64 {
    if u <= knots[0].0 {
        return knots[0].1;
    }
    if u >= knots[knots.len() - 1].0 {
        return knots[knots.len() - 1].1;
    }
    for w in knots.windows(2) {
        let (t0, v0) = w[0];
        let (t1, v1) = w[1];
        if u >= t0 && u <= t1 {
            let span = (t1 - t0).max(1e-6);
            let s = (u - t0) / span;
            let smooth = 0.5 - 0.5 * (std::f64::consts::PI * s).cos();
            return v0 + (v1 - v0) * smooth;
        }
    }
    knots[knots.len() - 1].1
}

/// Build `(name, times, rotations_by_bone, hips_translation)` for any of the 11 canonical built-in clips.
pub fn build_builtin_clip(
    clip_id: &str,
    hips_local_pos: [f32; 3],
    joints: Option<&[[f32; 3]]>,
    verts: Option<&[[f32; 3]]>,
) -> Option<BuiltinClip> {
    let m = clearance_metrics(joints, verts);
    let clav = m.clav_drop;
    let arm_drop_l = m.arm_drop_l;
    let arm_drop_r = m.arm_drop_r;
    let q_drop_l = m.q_drop_l;
    let q_drop_r = m.q_drop_r;
    let (ad_il, ad_ir) = (m.adduct_idle_l, m.adduct_idle_r);
    let (ad_wl, ad_wr) = (m.adduct_walk_l, m.adduct_walk_r);
    let (hc_idle, hc_walk) = (m.hips_comp_idle, m.hips_comp_walk);
    let leg_len = m.leg_len;

    let q_idle_ul_l = quat_mul(rx(-0.02), rz(-ad_il));
    let q_idle_ul_r = quat_mul(rx(-0.02), rz(ad_ir));
    let q_idle_ft_l = quat_mul(rx(-0.02), rz(ad_il));
    let q_idle_ft_r = quat_mul(rx(-0.02), rz(-ad_ir));

    let two_pi = 2.0 * std::f64::consts::PI;

    match clip_id {
        "Idle_Breathe" => {
            let td = linspace(0.0, 2.4, 13);
            let ph: Vec<f64> = td.iter().map(|&x| two_pi * (x / 2.4)).collect();
            let n = td.len();
            let mut rot = BTreeMap::new();
            rot.insert(1, ph.iter().map(|&p| qf32(rx(0.025 * p.sin()))).collect());
            rot.insert(
                2,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rz(0.015 * p.sin()), rx(0.035 * p.sin()))))
                    .collect(),
            );
            rot.insert(3, ph.iter().map(|&p| qf32(rx(-0.025 * p.sin()))).collect());
            rot.insert(5, ph.iter().map(|&p| qf32(rx(-0.03 * p.sin()))).collect());
            rot.insert(6, tile_q(rz(-clav), n));
            rot.insert(
                7,
                ph.iter()
                    .map(|&p| qf32(rz(-arm_drop_l - 0.025 * p.sin())))
                    .collect(),
            );
            rot.insert(
                8,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rz(-0.08), ry(-0.24 - 0.03 * p.sin()))))
                    .collect(),
            );
            rot.insert(10, tile_q(rz(clav), n));
            rot.insert(
                11,
                ph.iter()
                    .map(|&p| qf32(rz(arm_drop_r + 0.025 * p.sin())))
                    .collect(),
            );
            rot.insert(
                12,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rz(0.08), ry(0.24 + 0.03 * p.sin()))))
                    .collect(),
            );
            rot.insert(14, tile_q(q_idle_ul_l, n));
            rot.insert(15, tile_q(rx(0.04), n));
            rot.insert(16, tile_q(q_idle_ft_l, n));
            rot.insert(18, tile_q(q_idle_ul_r, n));
            rot.insert(19, tile_q(rx(0.04), n));
            rot.insert(20, tile_q(q_idle_ft_r, n));

            let hips = ph
                .iter()
                .map(|&p| {
                    [
                        hips_local_pos[0] + (0.008 * p.sin()) as f32,
                        hips_local_pos[1] + (hc_idle + 0.007 * p.sin()) as f32,
                        hips_local_pos[2],
                    ]
                })
                .collect();
            Some(BuiltinClip {
                name: clip_id.to_string(),
                times: td.into_iter().map(|x| x as f32).collect(),
                rotations: rot,
                hips_translation: hips,
            })
        }

        "Idle_Alert" => {
            let td = linspace(0.0, 1.8, 15);
            let ph: Vec<f64> = td.iter().map(|&x| two_pi * (x / 1.8)).collect();
            let n = td.len();
            let mut rot = BTreeMap::new();
            rot.insert(0, ph.iter().map(|&p| qf32(ry(0.22 + 0.03 * p.sin()))).collect());
            rot.insert(
                1,
                ph.iter()
                    .map(|&p| qf32(rx(0.08 + 0.025 * (2.0 * p).sin())))
                    .collect(),
            );
            rot.insert(2, tile_q(qchain(&[ry(-0.08), rx(0.06)]), n));
            rot.insert(4, tile_q(ry(-0.12), n));
            rot.insert(
                5,
                ph.iter()
                    .map(|&p| qf32(qchain(&[ry(-0.06), rx(-0.06 + 0.02 * (2.0 * p).sin())])))
                    .collect(),
            );
            rot.insert(6, tile_q(rz(-clav * 0.5), n));
            rot.insert(
                7,
                ph.iter()
                    .map(|&p| qf32(qchain(&[rx(-0.28 + 0.05 * p.sin()), rz(-arm_drop_l * 0.82)])))
                    .collect(),
            );
            rot.insert(
                8,
                ph.iter()
                    .map(|&p| qf32(ry(-0.85 - 0.07 * (2.0 * p).sin())))
                    .collect(),
            );
            rot.insert(10, tile_q(rz(clav * 0.5), n));
            rot.insert(
                11,
                ph.iter()
                    .map(|&p| qf32(qchain(&[rx(-0.18 - 0.05 * p.sin()), rz(arm_drop_r * 0.82)])))
                    .collect(),
            );
            rot.insert(
                12,
                ph.iter()
                    .map(|&p| qf32(ry(0.95 + 0.07 * (2.0 * p).sin())))
                    .collect(),
            );
            rot.insert(
                14,
                ph.iter()
                    .map(|&p| {
                        qf32(qchain(&[
                            rx(-0.22 - 0.03 * (2.0 * p).sin()),
                            rz(-ad_il * 0.4),
                        ]))
                    })
                    .collect(),
            );
            rot.insert(
                15,
                ph.iter()
                    .map(|&p| qf32(rx(0.38 + 0.05 * (2.0 * p).sin())))
                    .collect(),
            );
            rot.insert(
                16,
                ph.iter()
                    .map(|&p| qf32(rx(-0.16 - 0.02 * (2.0 * p).sin())))
                    .collect(),
            );
            rot.insert(
                18,
                ph.iter()
                    .map(|&p| {
                        qf32(qchain(&[
                            rx(-0.14 - 0.03 * (2.0 * p).sin()),
                            rz(ad_ir * 0.4),
                        ]))
                    })
                    .collect(),
            );
            rot.insert(
                19,
                ph.iter()
                    .map(|&p| qf32(rx(0.32 + 0.05 * (2.0 * p).sin())))
                    .collect(),
            );
            rot.insert(
                20,
                ph.iter()
                    .map(|&p| qf32(rx(-0.16 - 0.02 * (2.0 * p).sin())))
                    .collect(),
            );

            let hips = ph
                .iter()
                .map(|&p| {
                    [
                        hips_local_pos[0] + (0.012 * p.sin()) as f32,
                        hips_local_pos[1]
                            + (hc_idle - 0.045 * leg_len - 0.014 * (2.0 * p).sin()) as f32,
                        hips_local_pos[2],
                    ]
                })
                .collect();
            Some(BuiltinClip {
                name: clip_id.to_string(),
                times: td.into_iter().map(|x| x as f32).collect(),
                rotations: rot,
                hips_translation: hips,
            })
        }

        "Walk_Cycle" => {
            let td = linspace(0.0, 1.2, 17);
            let ph: Vec<f64> = td.iter().map(|&x| two_pi * (x / 1.2)).collect();
            let n = td.len();
            let q_ad_l = rz(-ad_wl);
            let q_ad_r = rz(ad_wr);
            let q_fl_l = rz(ad_wl);
            let q_fl_r = rz(-ad_wr);

            let mut rot = BTreeMap::new();
            rot.insert(
                0,
                ph.iter()
                    .map(|&p| qf32(quat_mul(ry(-0.08 * p.sin()), rz(-0.05 * p.cos()))))
                    .collect(),
            );
            rot.insert(
                1,
                ph.iter()
                    .map(|&p| qf32(rx(0.025 + 0.02 * (2.0 * p).cos())))
                    .collect(),
            );
            rot.insert(
                2,
                ph.iter()
                    .map(|&p| qf32(quat_mul(ry(0.05 * p.sin()), rz(0.04 * p.cos()))))
                    .collect(),
            );
            rot.insert(3, ph.iter().map(|&p| qf32(ry(0.05 * p.sin()))).collect());
            rot.insert(
                5,
                ph.iter()
                    .map(|&p| qf32(qchain(&[rx(0.035 * (2.0 * p - 0.3).cos()), ry(-0.035 * p.sin())])))
                    .collect(),
            );
            rot.insert(
                14,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rx(-0.44 * p.sin()), q_ad_l)))
                    .collect(),
            );
            rot.insert(
                15,
                ph.iter()
                    .map(|&p| qf32(rx(0.60 * p.cos().max(0.0))))
                    .collect(),
            );
            rot.insert(
                16,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rx(0.16 * p.sin()), q_fl_l)))
                    .collect(),
            );
            rot.insert(
                18,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rx(0.44 * p.sin()), q_ad_r)))
                    .collect(),
            );
            rot.insert(
                19,
                ph.iter()
                    .map(|&p| qf32(rx(0.60 * (-p.cos()).max(0.0))))
                    .collect(),
            );
            rot.insert(
                20,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rx(-0.16 * p.sin()), q_fl_r)))
                    .collect(),
            );
            rot.insert(6, tile_q(rz(-clav), n));
            rot.insert(
                7,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rx(0.32 * p.sin()), q_drop_l)))
                    .collect(),
            );
            rot.insert(
                8,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rz(-0.08), ry(-(0.36 - 0.18 * p.sin())))))
                    .collect(),
            );
            rot.insert(10, tile_q(rz(clav), n));
            rot.insert(
                11,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rx(-0.32 * p.sin()), q_drop_r)))
                    .collect(),
            );
            rot.insert(
                12,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rz(0.08), ry(0.36 + 0.18 * p.sin()))))
                    .collect(),
            );

            let hips = ph
                .iter()
                .map(|&p| {
                    [
                        hips_local_pos[0] - (0.020 * p.cos()) as f32,
                        hips_local_pos[1]
                            + (hc_walk - 0.026 * (1.0 - (2.0 * p).cos())) as f32,
                        hips_local_pos[2],
                    ]
                })
                .collect();
            Some(BuiltinClip {
                name: clip_id.to_string(),
                times: td.into_iter().map(|x| x as f32).collect(),
                rotations: rot,
                hips_translation: hips,
            })
        }

        "Run_Cycle" => {
            let td = linspace(0.0, 0.76, 17);
            let ph: Vec<f64> = td.iter().map(|&x| two_pi * (x / 0.76)).collect();
            let n = td.len();
            let q_ad_l = rz(-ad_wl);
            let q_ad_r = rz(ad_wr);

            let mut rot = BTreeMap::new();
            rot.insert(
                0,
                ph.iter()
                    .map(|&p| qf32(qchain(&[rx(0.10), ry(-0.10 * p.sin()), rz(-0.05 * p.cos())])))
                    .collect(),
            );
            rot.insert(
                1,
                ph.iter()
                    .map(|&p| qf32(rx(0.08 + 0.03 * (2.0 * p).cos())))
                    .collect(),
            );
            rot.insert(
                2,
                ph.iter()
                    .map(|&p| qf32(qchain(&[rx(0.06), ry(0.08 * p.sin())])))
                    .collect(),
            );
            rot.insert(3, ph.iter().map(|&p| qf32(ry(0.07 * p.sin()))).collect());
            rot.insert(
                5,
                ph.iter()
                    .map(|&p| qf32(qchain(&[rx(-0.12), ry(-0.05 * p.sin())])))
                    .collect(),
            );
            rot.insert(
                14,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rx(-0.78 * p.sin() - 0.10), q_ad_l)))
                    .collect(),
            );
            rot.insert(
                15,
                ph.iter()
                    .map(|&p| qf32(rx(0.22 + 1.02 * (p - 0.25).cos().max(0.0))))
                    .collect(),
            );
            rot.insert(16, ph.iter().map(|&p| qf32(rx(0.24 * p.sin()))).collect());
            rot.insert(
                18,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rx(0.78 * p.sin() - 0.10), q_ad_r)))
                    .collect(),
            );
            rot.insert(
                19,
                ph.iter()
                    .map(|&p| qf32(rx(0.22 + 1.02 * (-(p - 0.25).cos()).max(0.0))))
                    .collect(),
            );
            rot.insert(20, ph.iter().map(|&p| qf32(rx(-0.24 * p.sin()))).collect());
            rot.insert(6, tile_q(rz(-clav * 0.7), n));
            rot.insert(
                7,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rx(0.68 * p.sin() + 0.06), rz(-arm_drop_l * 0.92))))
                    .collect(),
            );
            rot.insert(
                8,
                ph.iter()
                    .map(|&p| qf32(ry(-(1.18 - 0.22 * p.sin()))))
                    .collect(),
            );
            rot.insert(10, tile_q(rz(clav * 0.7), n));
            rot.insert(
                11,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rx(-0.68 * p.sin() + 0.06), rz(arm_drop_r * 0.92))))
                    .collect(),
            );
            rot.insert(
                12,
                ph.iter()
                    .map(|&p| qf32(ry(1.18 + 0.22 * p.sin())))
                    .collect(),
            );

            let hips = ph
                .iter()
                .map(|&p| {
                    [
                        hips_local_pos[0] - (0.020 * p.cos()) as f32,
                        hips_local_pos[1]
                            + (hc_walk - 0.03 * leg_len + 0.042 * (2.0 * p - 0.4).sin()) as f32,
                        hips_local_pos[2],
                    ]
                })
                .collect();
            Some(BuiltinClip {
                name: clip_id.to_string(),
                times: td.into_iter().map(|x| x as f32).collect(),
                rotations: rot,
                hips_translation: hips,
            })
        }

        "Jump_Arc" => {
            let td = linspace(0.0, 1.2, 21);
            let us: Vec<f64> = td.iter().map(|&x| x / 1.2).collect();
            let n = td.len();
            let hip_dy: Vec<f64> = us
                .iter()
                .map(|&u| {
                    eval_envelope(
                        u,
                        &[
                            (0.0, 0.0),
                            (0.18, -0.16),
                            (0.34, 0.06),
                            (0.56, 0.30),
                            (0.76, 0.08),
                            (0.88, -0.12),
                            (1.0, 0.0),
                        ],
                    ) * leg_len
                })
                .collect();
            let crouch: Vec<f64> = us
                .iter()
                .map(|&u| {
                    eval_envelope(
                        u,
                        &[
                            (0.0, 0.04),
                            (0.18, 0.65),
                            (0.34, -0.10),
                            (0.56, 0.75),
                            (0.76, 0.15),
                            (0.88, 0.52),
                            (1.0, 0.04),
                        ],
                    )
                })
                .collect();
            let knee: Vec<f64> = us
                .iter()
                .map(|&u| {
                    eval_envelope(
                        u,
                        &[
                            (0.0, 0.06),
                            (0.18, 1.15),
                            (0.34, 0.08),
                            (0.56, 1.28),
                            (0.76, 0.24),
                            (0.88, 0.95),
                            (1.0, 0.06),
                        ],
                    )
                })
                .collect();
            let arm_swing: Vec<f64> = us
                .iter()
                .map(|&u| {
                    eval_envelope(
                        u,
                        &[
                            (0.0, 0.0),
                            (0.18, 0.55),
                            (0.38, -0.95),
                            (0.58, -1.15),
                            (0.82, -0.30),
                            (0.90, 0.25),
                            (1.0, 0.0),
                        ],
                    )
                })
                .collect();
            let lean: Vec<f64> = us
                .iter()
                .map(|&u| {
                    eval_envelope(
                        u,
                        &[
                            (0.0, 0.0),
                            (0.18, 0.26),
                            (0.36, -0.10),
                            (0.56, 0.12),
                            (0.88, 0.22),
                            (1.0, 0.0),
                        ],
                    )
                })
                .collect();

            let mut rot = BTreeMap::new();
            rot.insert(1, lean.iter().map(|&l| qf32(rx(0.55 * l))).collect());
            rot.insert(2, lean.iter().map(|&l| qf32(rx(0.45 * l))).collect());
            rot.insert(5, lean.iter().map(|&l| qf32(rx(-0.50 * l))).collect());
            rot.insert(6, tile_q(rz(-clav * 0.6), n));
            rot.insert(
                7,
                arm_swing
                    .iter()
                    .map(|&a| qf32(qchain(&[rx(a), rz(-arm_drop_l * 0.85)])))
                    .collect(),
            );
            rot.insert(
                8,
                arm_swing
                    .iter()
                    .map(|&a| qf32(ry(-0.35 - 0.30 * (-a).max(0.0))))
                    .collect(),
            );
            rot.insert(10, tile_q(rz(clav * 0.6), n));
            rot.insert(
                11,
                arm_swing
                    .iter()
                    .map(|&a| qf32(qchain(&[rx(a), rz(arm_drop_r * 0.85)])))
                    .collect(),
            );
            rot.insert(
                12,
                arm_swing
                    .iter()
                    .map(|&a| qf32(ry(0.35 + 0.30 * (-a).max(0.0))))
                    .collect(),
            );
            rot.insert(
                14,
                crouch
                    .iter()
                    .map(|&c| qf32(qchain(&[rx(-0.85 * c), rz(-ad_il * 0.6)])))
                    .collect(),
            );
            rot.insert(15, knee.iter().map(|&k| qf32(rx(k))).collect());
            rot.insert(16, knee.iter().map(|&k| qf32(rx(-0.35 * k + 0.15))).collect());
            rot.insert(
                18,
                crouch
                    .iter()
                    .map(|&c| qf32(qchain(&[rx(-0.75 * c), rz(ad_ir * 0.6)])))
                    .collect(),
            );
            rot.insert(19, knee.iter().map(|&k| qf32(rx(0.92 * k))).collect());
            rot.insert(20, knee.iter().map(|&k| qf32(rx(-0.32 * k + 0.15))).collect());

            let hips = hip_dy
                .iter()
                .map(|&dy| {
                    [
                        hips_local_pos[0],
                        hips_local_pos[1] + (hc_idle + dy) as f32,
                        hips_local_pos[2],
                    ]
                })
                .collect();
            Some(BuiltinClip {
                name: clip_id.to_string(),
                times: td.into_iter().map(|x| x as f32).collect(),
                rotations: rot,
                hips_translation: hips,
            })
        }

        "Fall_Loop" => {
            let td = linspace(0.0, 1.0, 17);
            let ph: Vec<f64> = td.iter().map(|&x| two_pi * x).collect();
            let up_arm_l = (m.bind_abduct_l - 1.95).clamp(-0.75, 0.25);
            let up_arm_r = (1.95 - m.bind_abduct_r).clamp(-0.25, 0.75);

            let mut rot = BTreeMap::new();
            rot.insert(
                0,
                ph.iter()
                    .map(|&p| qf32(qchain(&[rx(-0.08), rz(0.04 * p.sin())])))
                    .collect(),
            );
            rot.insert(1, ph.iter().map(|&p| qf32(rx(-0.10 + 0.04 * p.sin()))).collect());
            rot.insert(2, ph.iter().map(|&p| qf32(rz(-0.04 * p.sin()))).collect());
            rot.insert(5, ph.iter().map(|&p| qf32(rx(0.18 + 0.04 * p.cos()))).collect());
            rot.insert(
                7,
                ph.iter()
                    .map(|&p| qf32(qchain(&[rz(up_arm_l + 0.10 * p.sin()), rx(-0.18 * p.cos())])))
                    .collect(),
            );
            rot.insert(8, ph.iter().map(|&p| qf32(ry(-0.45 - 0.14 * p.sin()))).collect());
            rot.insert(
                11,
                ph.iter()
                    .map(|&p| qf32(qchain(&[rz(up_arm_r + 0.10 * p.cos()), rx(0.18 * p.sin())])))
                    .collect(),
            );
            rot.insert(12, ph.iter().map(|&p| qf32(ry(0.45 + 0.14 * p.cos()))).collect());
            rot.insert(14, ph.iter().map(|&p| qf32(rx(-0.48 - 0.14 * p.sin()))).collect());
            rot.insert(15, ph.iter().map(|&p| qf32(rx(0.88 + 0.18 * p.sin()))).collect());
            rot.insert(16, tile_q(rx(0.28), td.len()));
            rot.insert(18, ph.iter().map(|&p| qf32(rx(-0.26 + 0.14 * p.sin()))).collect());
            rot.insert(19, ph.iter().map(|&p| qf32(rx(0.62 - 0.18 * p.sin()))).collect());
            rot.insert(20, tile_q(rx(0.28), td.len()));

            let hips = ph
                .iter()
                .map(|&p| {
                    [
                        hips_local_pos[0],
                        hips_local_pos[1] + (hc_idle + 0.14 * leg_len + 0.022 * p.sin()) as f32,
                        hips_local_pos[2],
                    ]
                })
                .collect();
            Some(BuiltinClip {
                name: clip_id.to_string(),
                times: td.into_iter().map(|x| x as f32).collect(),
                rotations: rot,
                hips_translation: hips,
            })
        }

        "Attack_Slash" => {
            let td = linspace(0.0, 1.0, 21);
            let us = td.clone();
            let n = td.len();
            let twist: Vec<f64> = us
                .iter()
                .map(|&u| {
                    eval_envelope(
                        u,
                        &[(0.0, 0.0), (0.28, -0.52), (0.46, 0.56), (0.64, 0.44), (1.0, 0.0)],
                    )
                })
                .collect();
            let lean: Vec<f64> = us
                .iter()
                .map(|&u| {
                    eval_envelope(
                        u,
                        &[(0.0, 0.0), (0.28, -0.10), (0.46, 0.24), (0.64, 0.18), (1.0, 0.0)],
                    )
                })
                .collect();
            let r_pitch: Vec<f64> = us
                .iter()
                .map(|&u| {
                    eval_envelope(
                        u,
                        &[(0.0, 0.0), (0.28, -1.55), (0.46, 0.38), (0.64, 0.28), (1.0, 0.0)],
                    )
                })
                .collect();
            let r_cross: Vec<f64> = us
                .iter()
                .map(|&u| {
                    eval_envelope(
                        u,
                        &[
                            (0.0, arm_drop_r),
                            (0.28, 0.15),
                            (0.46, arm_drop_r * 0.75),
                            (0.64, arm_drop_r * 0.85),
                            (1.0, arm_drop_r),
                        ],
                    )
                })
                .collect();
            let r_elbow: Vec<f64> = us
                .iter()
                .map(|&u| {
                    eval_envelope(
                        u,
                        &[(0.0, 0.26), (0.28, 1.18), (0.46, 0.22), (0.64, 0.32), (1.0, 0.26)],
                    )
                })
                .collect();
            let step_z: Vec<f64> = us
                .iter()
                .map(|&u| {
                    eval_envelope(
                        u,
                        &[(0.0, 0.0), (0.28, -0.04), (0.46, 0.10), (0.64, 0.08), (1.0, 0.0)],
                    ) * leg_len
                })
                .collect();

            let mut rot = BTreeMap::new();
            rot.insert(0, twist.iter().map(|&tw| qf32(ry(0.35 * tw))).collect());
            rot.insert(
                1,
                twist
                    .iter()
                    .zip(&lean)
                    .map(|(&tw, &ln)| qf32(qchain(&[ry(0.35 * tw), rx(0.5 * ln)])))
                    .collect(),
            );
            rot.insert(
                2,
                twist
                    .iter()
                    .zip(&lean)
                    .map(|(&tw, &ln)| qf32(qchain(&[ry(0.35 * tw), rx(0.5 * ln)])))
                    .collect(),
            );
            rot.insert(5, twist.iter().map(|&tw| qf32(ry(-0.65 * tw))).collect());
            rot.insert(6, tile_q(rz(-clav), n));
            rot.insert(
                7,
                twist
                    .iter()
                    .map(|&tw| qf32(qchain(&[rx(0.35 * tw), rz(-arm_drop_l * 0.88)])))
                    .collect(),
            );
            rot.insert(8, tile_q(ry(-0.65), n));
            rot.insert(10, twist.iter().map(|&tw| qf32(ry(0.22 * tw))).collect());
            rot.insert(
                11,
                (0..n)
                    .map(|i| {
                        qf32(qchain(&[
                            rx(r_pitch[i]),
                            ry(0.45 * twist[i].max(0.0)),
                            rz(r_cross[i]),
                        ]))
                    })
                    .collect(),
            );
            rot.insert(12, r_elbow.iter().map(|&a| qf32(ry(a))).collect());
            rot.insert(
                14,
                twist
                    .iter()
                    .map(|&tw| qf32(qchain(&[rx(-0.28 * tw.max(0.0) - 0.04), rz(-ad_il * 0.5)])))
                    .collect(),
            );
            rot.insert(
                15,
                twist
                    .iter()
                    .map(|&tw| qf32(rx(0.42 * tw.max(0.0) + 0.06)))
                    .collect(),
            );
            rot.insert(
                16,
                twist.iter().map(|&tw| qf32(rx(-0.14 * tw.max(0.0)))).collect(),
            );
            rot.insert(
                18,
                twist
                    .iter()
                    .map(|&tw| qf32(qchain(&[rx(0.22 * tw.max(0.0) - 0.04), rz(ad_ir * 0.5)])))
                    .collect(),
            );
            rot.insert(
                19,
                twist
                    .iter()
                    .map(|&tw| qf32(rx(0.25 * tw.abs() + 0.06)))
                    .collect(),
            );

            let hips = (0..n)
                .map(|i| {
                    [
                        hips_local_pos[0],
                        hips_local_pos[1]
                            + (hc_idle - 0.05 * leg_len * twist[i].abs()) as f32,
                        hips_local_pos[2] + step_z[i] as f32,
                    ]
                })
                .collect();
            Some(BuiltinClip {
                name: clip_id.to_string(),
                times: td.into_iter().map(|x| x as f32).collect(),
                rotations: rot,
                hips_translation: hips,
            })
        }

        "Cast_Spell" => {
            let td = linspace(0.0, 1.6, 21);
            let us: Vec<f64> = td.iter().map(|&x| x / 1.6).collect();
            let n = td.len();
            let lift: Vec<f64> = us
                .iter()
                .map(|&u| {
                    eval_envelope(
                        u,
                        &[(0.0, 0.0), (0.35, 0.45), (0.62, 1.0), (0.76, 1.18), (1.0, 0.0)],
                    )
                })
                .collect();
            let open_w: Vec<f64> = us
                .iter()
                .map(|&u| {
                    eval_envelope(
                        u,
                        &[(0.0, 0.0), (0.35, -0.35), (0.62, -0.15), (0.76, 0.55), (1.0, 0.0)],
                    )
                })
                .collect();
            let arch: Vec<f64> = us
                .iter()
                .map(|&u| {
                    eval_envelope(
                        u,
                        &[(0.0, 0.0), (0.35, 0.12), (0.62, -0.14), (0.76, -0.20), (1.0, 0.0)],
                    )
                })
                .collect();

            let mut rot = BTreeMap::new();
            rot.insert(1, arch.iter().map(|&a| qf32(rx(0.45 * a))).collect());
            rot.insert(2, arch.iter().map(|&a| qf32(rx(0.55 * a))).collect());
            rot.insert(5, arch.iter().map(|&a| qf32(rx(0.45 * a))).collect());
            rot.insert(
                7,
                (0..n)
                    .map(|i| {
                        let (lf, op) = (lift[i], open_w[i]);
                        qf32(qchain(&[
                            rx(-1.05 * lf),
                            ry(-0.35 * op),
                            rz(-arm_drop_l * (1.0 - 0.55 * lf)),
                        ]))
                    })
                    .collect(),
            );
            rot.insert(
                8,
                (0..n)
                    .map(|i| {
                        let (lf, op) = (lift[i], open_w[i]);
                        qf32(ry(-(0.28 + 0.72 * (1.0 - op.max(0.0)).max(0.0) * lf.min(1.0))))
                    })
                    .collect(),
            );
            rot.insert(
                11,
                (0..n)
                    .map(|i| {
                        let (lf, op) = (lift[i], open_w[i]);
                        qf32(qchain(&[
                            rx(-1.05 * lf),
                            ry(0.35 * op),
                            rz(arm_drop_r * (1.0 - 0.55 * lf)),
                        ]))
                    })
                    .collect(),
            );
            rot.insert(
                12,
                (0..n)
                    .map(|i| {
                        let (lf, op) = (lift[i], open_w[i]);
                        qf32(ry(0.28 + 0.72 * (1.0 - op.max(0.0)).max(0.0) * lf.min(1.0)))
                    })
                    .collect(),
            );
            rot.insert(14, tile_q(q_idle_ul_l, n));
            rot.insert(15, tile_q(rx(0.05), n));
            rot.insert(16, tile_q(q_idle_ft_l, n));
            rot.insert(18, tile_q(q_idle_ul_r, n));
            rot.insert(19, tile_q(rx(0.05), n));
            rot.insert(20, tile_q(q_idle_ft_r, n));

            let hips = lift
                .iter()
                .map(|&lf| {
                    [
                        hips_local_pos[0],
                        hips_local_pos[1]
                            + (hc_idle + 0.04 * leg_len * (lf - 0.4).max(0.0)) as f32,
                        hips_local_pos[2],
                    ]
                })
                .collect();
            Some(BuiltinClip {
                name: clip_id.to_string(),
                times: td.into_iter().map(|x| x as f32).collect(),
                rotations: rot,
                hips_translation: hips,
            })
        }

        "Hurt_Flinch" => {
            let td = linspace(0.0, 0.8, 17);
            let us: Vec<f64> = td.iter().map(|&x| x / 0.8).collect();
            let hit: Vec<f64> = us
                .iter()
                .map(|&u| eval_envelope(u, &[(0.0, 0.0), (0.18, 1.0), (0.42, 0.68), (1.0, 0.0)]))
                .collect();

            let mut rot = BTreeMap::new();
            rot.insert(
                0,
                hit.iter()
                    .map(|&h| qf32(qchain(&[rx(-0.12 * h), ry(-0.18 * h)])))
                    .collect(),
            );
            rot.insert(1, hit.iter().map(|&h| qf32(rx(-0.18 * h))).collect());
            rot.insert(
                2,
                hit.iter()
                    .map(|&h| qf32(qchain(&[rx(0.26 * h), rz(0.10 * h)])))
                    .collect(),
            );
            rot.insert(
                5,
                hit.iter()
                    .map(|&h| qf32(qchain(&[rx(-0.24 * h), ry(0.20 * h)])))
                    .collect(),
            );
            rot.insert(
                7,
                hit.iter()
                    .map(|&h| qf32(qchain(&[rx(-0.62 * h), rz(-arm_drop_l * (1.0 - 0.35 * h))])))
                    .collect(),
            );
            rot.insert(8, hit.iter().map(|&h| qf32(ry(-(0.28 + 1.05 * h)))).collect());
            rot.insert(
                11,
                hit.iter()
                    .map(|&h| qf32(qchain(&[rx(-0.52 * h), rz(arm_drop_r * (1.0 - 0.35 * h))])))
                    .collect(),
            );
            rot.insert(12, hit.iter().map(|&h| qf32(ry(0.28 + 0.95 * h))).collect());
            rot.insert(
                14,
                hit.iter()
                    .map(|&h| qf32(qchain(&[rx(-0.26 * h - 0.02), rz(-ad_il)])))
                    .collect(),
            );
            rot.insert(15, hit.iter().map(|&h| qf32(rx(0.48 * h + 0.04))).collect());
            rot.insert(
                16,
                hit.iter()
                    .map(|&h| qf32(qchain(&[rx(-0.20 * h), rz(ad_il)])))
                    .collect(),
            );
            rot.insert(
                18,
                hit.iter()
                    .map(|&h| qf32(qchain(&[rx(-0.18 * h - 0.02), rz(ad_ir)])))
                    .collect(),
            );
            rot.insert(19, hit.iter().map(|&h| qf32(rx(0.38 * h + 0.04))).collect());
            rot.insert(
                20,
                hit.iter()
                    .map(|&h| qf32(qchain(&[rx(-0.18 * h), rz(-ad_ir)])))
                    .collect(),
            );

            let hips = hit
                .iter()
                .map(|&h| {
                    [
                        hips_local_pos[0],
                        hips_local_pos[1] + (hc_idle - 0.055 * leg_len * h) as f32,
                        hips_local_pos[2] - (0.065 * leg_len * h) as f32,
                    ]
                })
                .collect();
            Some(BuiltinClip {
                name: clip_id.to_string(),
                times: td.into_iter().map(|x| x as f32).collect(),
                rotations: rot,
                hips_translation: hips,
            })
        }

        "Sit_Pose" => {
            let td = linspace(0.0, 2.4, 15);
            let ph: Vec<f64> = td.iter().map(|&x| two_pi * (x / 2.4)).collect();
            let n = td.len();

            let mut rot = BTreeMap::new();
            rot.insert(1, ph.iter().map(|&p| qf32(rx(0.06 + 0.025 * p.sin()))).collect());
            rot.insert(2, ph.iter().map(|&p| qf32(rx(-0.04 + 0.02 * p.sin()))).collect());
            rot.insert(
                5,
                ph.iter()
                    .map(|&p| qf32(qchain(&[rx(-0.04 * p.sin()), rz(0.03 * p.cos())])))
                    .collect(),
            );
            rot.insert(6, tile_q(rz(-clav), n));
            rot.insert(7, tile_q(qchain(&[rx(-0.24), rz(-arm_drop_l * 0.94)]), n));
            rot.insert(8, ph.iter().map(|&p| qf32(ry(-0.52 - 0.03 * p.sin()))).collect());
            rot.insert(10, tile_q(rz(clav), n));
            rot.insert(11, tile_q(qchain(&[rx(-0.24), rz(arm_drop_r * 0.94)]), n));
            rot.insert(12, ph.iter().map(|&p| qf32(ry(0.52 + 0.03 * p.sin()))).collect());
            rot.insert(14, tile_q(qchain(&[rx(-1.42), rz(-0.06)]), n));
            rot.insert(15, ph.iter().map(|&p| qf32(rx(1.48 + 0.09 * p.sin()))).collect());
            rot.insert(16, ph.iter().map(|&p| qf32(rx(0.14 + 0.05 * p.sin()))).collect());
            rot.insert(18, tile_q(qchain(&[rx(-1.42), rz(0.06)]), n));
            rot.insert(19, ph.iter().map(|&p| qf32(rx(1.48 - 0.09 * p.sin()))).collect());
            rot.insert(20, ph.iter().map(|&p| qf32(rx(0.14 - 0.05 * p.sin()))).collect());

            let hips = ph
                .iter()
                .map(|&p| {
                    [
                        hips_local_pos[0],
                        hips_local_pos[1] + (hc_idle - 0.44 * leg_len + 0.005 * p.sin()) as f32,
                        hips_local_pos[2],
                    ]
                })
                .collect();
            Some(BuiltinClip {
                name: clip_id.to_string(),
                times: td.into_iter().map(|x| x as f32).collect(),
                rotations: rot,
                hips_translation: hips,
            })
        }

        "Wave_Hello" => {
            let td = linspace(0.0, 2.0, 17);
            let ph: Vec<f64> = td.iter().map(|&x| two_pi * (x / 2.0)).collect();
            let n = td.len();
            let wave_arm_z = (m.bind_abduct_r - 1.25).clamp(-0.45, 0.50);
            let q_wave_arm = qchain(&[ry(0.28), rz(wave_arm_z), rx(-1.06)]);

            let mut rot = BTreeMap::new();
            rot.insert(2, ph.iter().map(|&p| qf32(rz(-0.04 * (2.0 * p).sin()))).collect());
            rot.insert(
                5,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rz(-0.04 - 0.03 * (2.0 * p).sin()), ry(-0.06))))
                    .collect(),
            );
            rot.insert(6, tile_q(rz(-clav), n));
            rot.insert(7, tile_q(q_drop_l, n));
            rot.insert(8, tile_q(quat_mul(rz(-0.08), ry(-0.24)), n));
            rot.insert(10, tile_q(quat_mul(rz(0.02), rx(-0.24)), n));
            rot.insert(
                11,
                ph.iter()
                    .map(|&p| qf32(quat_mul(rz(-0.04 * (2.0 * p).sin()), q_wave_arm)))
                    .collect(),
            );
            rot.insert(
                12,
                ph.iter()
                    .map(|&p| qf32(ry(1.46 + 0.16 * (2.0 * p).sin())))
                    .collect(),
            );
            rot.insert(
                13,
                ph.iter()
                    .map(|&p| qf32(ry(0.22 * (2.0 * p - 0.35).sin())))
                    .collect(),
            );
            rot.insert(14, tile_q(q_idle_ul_l, n));
            rot.insert(15, tile_q(rx(0.04), n));
            rot.insert(16, tile_q(q_idle_ft_l, n));
            rot.insert(18, tile_q(q_idle_ul_r, n));
            rot.insert(19, tile_q(rx(0.04), n));
            rot.insert(20, tile_q(q_idle_ft_r, n));

            let hips = vec![
                [
                    hips_local_pos[0],
                    hips_local_pos[1] + hc_idle as f32,
                    hips_local_pos[2],
                ];
                n
            ];
            Some(BuiltinClip {
                name: clip_id.to_string(),
                times: td.into_iter().map(|x| x as f32).collect(),
                rotations: rot,
                hips_translation: hips,
            })
        }

        _ => None,
    }
}

// =========================================================================
// Humanoid Bone Name Mapper & .BVH / .GLB Quaternion Retargeter
// =========================================================================

fn clean_bone_token(raw: &str) -> (String, Option<char>) {
    let mut s = raw.trim();
    if let Some((_, tail)) = s.rsplit_once(':') {
        s = tail;
    }
    if let Some((_, tail)) = s.rsplit_once('|') {
        s = tail;
    }
    let mut low = s.trim().to_ascii_lowercase();

    // VRM J_Bip_C_Hips / J_Bip_L_UpperArm
    if let Some(rest) = low.strip_prefix("j_bip_") {
        let mut chars = rest.chars();
        if let (Some(ch), Some('_')) = (chars.next(), chars.next()) {
            if matches!(ch, 'c' | 'l' | 'r') {
                let side = if ch == 'l' {
                    Some('l')
                } else if ch == 'r' {
                    Some('r')
                } else {
                    None
                };
                let core: String = chars.filter(|c| c.is_ascii_alphanumeric()).collect();
                return (core, side);
            }
        }
    }

    let mut side: Option<char> = None;
    if let Some(r) = low.strip_prefix("left") {
        side = Some('l');
        low = r.to_string();
    } else if let Some(r) = low.strip_prefix("l_") {
        side = Some('l');
        low = r.to_string();
    } else if let Some(r) = low.strip_prefix("right") {
        side = Some('r');
        low = r.to_string();
    } else if let Some(r) = low.strip_prefix("r_") {
        side = Some('r');
        low = r.to_string();
    }

    if low.ends_with(".l") || low.ends_with("_l") || low.ends_with("-l") {
        side = Some('l');
        low.truncate(low.len() - 2);
    } else if low.ends_with(".r") || low.ends_with("_r") || low.ends_with("-r") {
        side = Some('r');
        low.truncate(low.len() - 2);
    } else if low.ends_with("left") && low.len() > 4 {
        side = Some('l');
        low.truncate(low.len() - 4);
    } else if low.ends_with("right") && low.len() > 5 {
        side = Some('r');
        low.truncate(low.len() - 5);
    }

    let core: String = low.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    (core, side)
}

/// Map Mixamo, Quaternius, Godot, Rigify, Unreal & VRM bone names to Mixamo-22 index `0..21`.
pub fn map_humanoid_bone_index(raw_name: &str) -> Option<usize> {
    let (core, side) = clean_bone_token(raw_name);
    if core.is_empty() {
        return None;
    }
    let Some(s) = side else {
        return match core.as_str() {
            "hips" | "pelvis" | "hip" | "waist" | "cog" => Some(0),
            "spine" | "spine0" | "spine01" | "abdomen" | "lowerback" => Some(1),
            "spine1" | "spine001" | "spine02" | "chest" | "torso" => Some(2),
            "spine2" | "spine002" | "spine03" | "upperchest" | "thorax" => Some(3),
            "neck" | "neck1" | "neck01" => Some(4),
            "head" => Some(5),
            _ => None,
        };
    };
    let is_l = s == 'l';
    match core.as_str() {
        "shoulder" | "clavicle" | "collar" => Some(if is_l { 6 } else { 10 }),
        "arm" | "upperarm" | "uparm" | "bicep" => Some(if is_l { 7 } else { 11 }),
        "forearm" | "lowerarm" | "loarm" | "elbow" => Some(if is_l { 8 } else { 12 }),
        "hand" | "wrist" | "palm" => Some(if is_l { 9 } else { 13 }),
        "upleg" | "upperleg" | "thigh" | "hip" => Some(if is_l { 14 } else { 18 }),
        "leg" | "lowerleg" | "shin" | "calf" | "knee" => Some(if is_l { 15 } else { 19 }),
        "foot" | "ankle" => Some(if is_l { 16 } else { 20 }),
        "toebase" | "toe" | "toes" | "ball" => Some(if is_l { 17 } else { 21 }),
        _ => None,
    }
}

pub fn safe_clip_slug(name: &str, fallback: &str) -> String {
    let mut out = String::new();
    let mut last_us = true;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
            last_us = false;
        } else if !last_us {
            out.push('_');
            last_us = true;
        }
    }
    let trimmed = out.trim_matches('_');
    let capped = if trimmed.len() > 48 {
        trimmed[..48].trim_matches('_')
    } else {
        trimmed
    };
    if capped.is_empty() {
        fallback.to_string()
    } else {
        capped.to_string()
    }
}

struct BvhNode {
    name: String,
    parent: i32,
    offset: [f64; 3],
    channels: Vec<String>,
    is_end: bool,
}

fn parse_bvh_joint(
    tokens: &[&str],
    pos: &mut usize,
    nodes: &mut Vec<BvhNode>,
    parent: i32,
    is_end: bool,
) -> Result<(), String> {
    let expect = |tokens: &[&str], pos: &mut usize, word: &str| -> Result<(), String> {
        let got = tokens.get(*pos).copied().unwrap_or("EOF");
        if !got.eq_ignore_ascii_case(word) {
            return Err(format!("BVH syntax error: expected '{}', got '{}'", word, got));
        }
        *pos += 1;
        Ok(())
    };

    let jname = if is_end {
        expect(tokens, pos, "Site")?;
        format!("_EndSite_{}", nodes.len())
    } else {
        let n = tokens
            .get(*pos)
            .ok_or("BVH syntax error: unexpected EOF reading joint name")?;
        *pos += 1;
        (*n).to_string()
    };
    expect(tokens, pos, "{")?;
    let my_idx = nodes.len();
    nodes.push(BvhNode {
        name: jname,
        parent,
        offset: [0.0; 3],
        channels: Vec::new(),
        is_end,
    });

    while *pos < tokens.len() {
        let tok = tokens[*pos];
        if tok == "}" {
            *pos += 1;
            return Ok(());
        }
        if tok.eq_ignore_ascii_case("OFFSET") {
            *pos += 1;
            if *pos + 3 > tokens.len() {
                return Err("BVH syntax error: truncated OFFSET".into());
            }
            for k in 0..3 {
                nodes[my_idx].offset[k] = tokens[*pos + k]
                    .parse::<f64>()
                    .map_err(|_| "BVH invalid float in OFFSET")?;
            }
            *pos += 3;
        } else if tok.eq_ignore_ascii_case("CHANNELS") {
            *pos += 1;
            let n_ch: usize = tokens
                .get(*pos)
                .ok_or("BVH truncated CHANNELS")?
                .parse()
                .map_err(|_| "BVH invalid channel count")?;
            *pos += 1;
            if *pos + n_ch > tokens.len() {
                return Err("BVH truncated channel names".into());
            }
            for k in 0..n_ch {
                nodes[my_idx].channels.push(tokens[*pos + k].to_string());
            }
            *pos += n_ch;
        } else if tok.eq_ignore_ascii_case("JOINT") || tok.eq_ignore_ascii_case("ROOT") {
            *pos += 1;
            parse_bvh_joint(tokens, pos, nodes, my_idx as i32, false)?;
        } else if tok.eq_ignore_ascii_case("END") {
            *pos += 1;
            parse_bvh_joint(tokens, pos, nodes, my_idx as i32, true)?;
        } else {
            *pos += 1;
        }
    }
    Ok(())
}

/// Parse an ASCII `.bvh` file and retarget world-space bone deltas onto Mixamo-22.
pub fn retarget_bvh_bytes(
    raw_bytes: &[u8],
    clip_name: &str,
    target_hips_y: f32,
) -> Result<Vec<AnimClip>, String> {
    let text = String::from_utf8_lossy(raw_bytes);
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.is_empty() || !tokens[0].eq_ignore_ascii_case("HIERARCHY") {
        return Err("Invalid BVH file: missing HIERARCHY header.".into());
    }

    let mut nodes: Vec<BvhNode> = Vec::new();
    let mut pos = 1usize;
    if pos < tokens.len() && tokens[pos].eq_ignore_ascii_case("ROOT") {
        pos += 1;
        parse_bvh_joint(&tokens, &mut pos, &mut nodes, -1, false)?;
    }

    while pos < tokens.len() && !tokens[pos].eq_ignore_ascii_case("MOTION") {
        pos += 1;
    }
    if pos >= tokens.len() {
        return Err("Invalid BVH file: missing MOTION section.".into());
    }
    pos += 1;

    let expect = |tokens: &[&str], pos: &mut usize, word: &str| -> Result<(), String> {
        let got = tokens.get(*pos).copied().unwrap_or("EOF");
        if !got.eq_ignore_ascii_case(word) {
            return Err(format!("BVH syntax error: expected '{}', got '{}'", word, got));
        }
        *pos += 1;
        Ok(())
    };
    expect(&tokens, &mut pos, "Frames:")?;
    let n_frames_hdr: usize = tokens
        .get(pos)
        .ok_or("BVH missing frame count")?
        .parse()
        .map_err(|_| "BVH invalid frame count")?;
    pos += 1;
    expect(&tokens, &mut pos, "Frame")?;
    expect(&tokens, &mut pos, "Time:")?;
    let frame_dt = tokens
        .get(pos)
        .ok_or("BVH missing Frame Time")?
        .parse::<f64>()
        .map_err(|_| "BVH invalid Frame Time")?
        .max(1e-4);
    pos += 1;

    let total_channels: usize = nodes.iter().map(|n| n.channels.len()).sum();
    if n_frames_hdr == 0 || total_channels == 0 {
        return Err("BVH file contains zero frames or channels.".into());
    }

    let needed = n_frames_hdr * total_channels;
    let avail = tokens.len().saturating_sub(pos).min(needed);
    let mut vals = Vec::with_capacity(avail);
    for tok in &tokens[pos..pos + avail] {
        vals.push(tok.parse::<f64>().map_err(|_| "BVH invalid motion value")?);
    }
    if vals.len() < total_channels {
        return Err("BVH MOTION data is truncated.".into());
    }
    let n_frames_raw = vals.len() / total_channels;
    let stride = if frame_dt < 0.024 {
        ((1.0 / frame_dt) / 30.0).round().max(1.0) as usize
    } else {
        1
    };
    let frame_indices: Vec<usize> = (0..n_frames_raw).step_by(stride).collect();
    let n_f = frame_indices.len();
    let dt = frame_dt * stride as f64;
    let times: Vec<f32> = (0..n_f).map(|i| (i as f64 * dt) as f32).collect();

    // Rest world positions
    let mut rest_world = vec![[0.0f64; 3]; nodes.len()];
    for (idx, nd) in nodes.iter().enumerate() {
        let base = if nd.parent >= 0 {
            rest_world[nd.parent as usize]
        } else {
            [0.0; 3]
        };
        rest_world[idx] = [
            base[0] + nd.offset[0],
            base[1] + nd.offset[1],
            base[2] + nd.offset[2],
        ];
    }

    let mut mapped_src: HashMap<usize, usize> = HashMap::new();
    for (s_idx, nd) in nodes.iter().enumerate() {
        if nd.is_end {
            continue;
        }
        if let Some(m_idx) = map_humanoid_bone_index(&nd.name) {
            mapped_src.entry(m_idx).or_insert(s_idx);
        }
    }
    if mapped_src.len() < 4 {
        return Err(
            "Could not match humanoid bones in BVH hierarchy (expected Mixamo/humanoid joint names)."
                .into(),
        );
    }

    let hips_src_idx = *mapped_src.get(&0).unwrap_or(&0);
    let min_y = rest_world
        .iter()
        .map(|p| p[1])
        .fold(f64::INFINITY, f64::min);
    let src_hips_h = (rest_world[hips_src_idx][1] - min_y).max(1e-3);
    let pos_scale = target_hips_y as f64 / src_hips_h;

    let mut world_rots: Vec<Vec<[f64; 4]>> = vec![vec![quat_identity(); n_f]; nodes.len()];
    let mut root_positions: Vec<[f64; 3]> = vec![rest_world[hips_src_idx]; n_f];
    let mut ch_cursor = 0usize;

    for (s_idx, nd) in nodes.iter().enumerate() {
        let k_len = nd.channels.len();
        let mut rot_axes: Vec<(usize, char)> = Vec::new();
        let mut pos_axes: Vec<(usize, usize)> = Vec::new();
        for (ci, cname) in nd.channels.iter().enumerate() {
            if cname.eq_ignore_ascii_case("XROTATION") {
                rot_axes.push((ci, 'X'));
            } else if cname.eq_ignore_ascii_case("YROTATION") {
                rot_axes.push((ci, 'Y'));
            } else if cname.eq_ignore_ascii_case("ZROTATION") {
                rot_axes.push((ci, 'Z'));
            } else if cname.eq_ignore_ascii_case("XPOSITION") {
                pos_axes.push((ci, 0));
            } else if cname.eq_ignore_ascii_case("YPOSITION") {
                pos_axes.push((ci, 1));
            } else if cname.eq_ignore_ascii_case("ZPOSITION") {
                pos_axes.push((ci, 2));
            }
        }

        for (fi, &raw_f) in frame_indices.iter().enumerate() {
            let row_off = raw_f * total_channels + ch_cursor;
            if s_idx == hips_src_idx && !pos_axes.is_empty() {
                for &(ci, ax) in &pos_axes {
                    root_positions[fi][ax] = vals[row_off + ci];
                }
            }
            // Intrinsic Euler order in BVH: R = R_0 * R_1 * R_2
            let mut local_r = quat_identity();
            for &(ci, ax) in &rot_axes {
                let rad = vals[row_off + ci].to_radians();
                let qr = match ax {
                    'X' => rx(rad),
                    'Y' => ry(rad),
                    _ => rz(rad),
                };
                local_r = quat_mul(local_r, qr);
            }
            local_r = quat_norm(local_r);
            world_rots[s_idx][fi] = if nd.parent >= 0 {
                quat_norm(quat_mul(world_rots[nd.parent as usize][fi], local_r))
            } else {
                local_r
            };
        }
        ch_cursor += k_len;
    }

    let mut tgt_world: Vec<Vec<[f64; 4]>> = vec![vec![quat_identity(); n_f]; 22];
    for j in 0..22 {
        if let Some(&s_idx) = mapped_src.get(&j) {
            tgt_world[j] = world_rots[s_idx].clone();
        } else if MIXAMO_22_PARENTS[j] >= 0 {
            tgt_world[j] = tgt_world[MIXAMO_22_PARENTS[j] as usize].clone();
        }
    }

    let mut rot_out: BTreeMap<usize, Vec<[f32; 4]>> = BTreeMap::new();
    for j in 0..22 {
        if !mapped_src.contains_key(&j) {
            continue;
        }
        let p = MIXAMO_22_PARENTS[j];
        let mut qs = Vec::with_capacity(n_f);
        for fi in 0..n_f {
            let lr = if p >= 0 {
                quat_norm(quat_mul(quat_inv(tgt_world[p as usize][fi]), tgt_world[j][fi]))
            } else {
                tgt_world[j][fi]
            };
            qs.push(qf32(lr));
        }
        rot_out.insert(j, qs);
    }

    let r0 = root_positions[0];
    let hips_delta: Vec<[f32; 3]> = root_positions
        .iter()
        .map(|p| {
            [
                ((p[0] - r0[0]) * pos_scale) as f32,
                ((p[1] - r0[1]) * pos_scale) as f32,
                ((p[2] - r0[2]) * pos_scale) as f32,
            ]
        })
        .collect();

    let clean_name = safe_clip_slug(clip_name, "Imported_BVH");
    let dur = if times.len() > 1 {
        ((times[times.len() - 1] - times[0]) * 100.0).round() / 100.0
    } else {
        0.0
    };
    Ok(vec![AnimClip {
        id: clean_name.to_ascii_lowercase(),
        name: clean_name,
        duration: dur,
        frames: n_f,
        times,
        rotations: rot_out,
        hips_offset: hips_delta,
    }])
}

// --- GLB animation reader & retargeter ---

fn glb_read_accessor_f64(
    gltf: &Value,
    blob: &[u8],
    acc_idx: usize,
) -> Result<(Vec<f64>, usize, usize), String> {
    let layout = crate::glb_io::accessor_layout(gltf, blob.len(), acc_idx, None)?;
    let (count, comps, comp_size, comp) = (layout.count, layout.components, layout.component_size, layout.component_type);
    let normalized = layout.normalized;
    let mut out = Vec::new();
    out.try_reserve_exact(count * comps).map_err(|_| "accessor is too large")?;
    for i in 0..count {
        let row = layout.start + i * layout.stride;
        for c in 0..comps {
            let o = row + c * comp_size;
            let v = match comp {
                5126 => f32::from_le_bytes(blob[o..o + 4].try_into().unwrap()) as f64,
                5125 => u32::from_le_bytes(blob[o..o + 4].try_into().unwrap()) as f64,
                5123 => {
                    let raw = u16::from_le_bytes(blob[o..o + 2].try_into().unwrap()) as f64;
                    if normalized { raw / 65535.0 } else { raw }
                }
                5122 => {
                    let raw = i16::from_le_bytes(blob[o..o + 2].try_into().unwrap()) as f64;
                    if normalized { (raw / 32767.0).max(-1.0) } else { raw }
                }
                5121 => {
                    let raw = blob[o] as f64;
                    if normalized { raw / 255.0 } else { raw }
                }
                5120 => {
                    let raw = (blob[o] as i8) as f64;
                    if normalized { (raw / 127.0).max(-1.0) } else { raw }
                }
                _ => 0.0,
            };
            out.push(v);
        }
    }
    Ok((out, count, comps))
}

fn node_trs(nd: &Value) -> ([f64; 3], [f64; 4]) {
    if let Some(mat) = nd.get("matrix").and_then(|v| v.as_array()) {
        if mat.len() == 16 {
            // glTF column-major 4x4
            let a = |r: usize, c: usize| mat[c * 4 + r].as_f64().unwrap_or(0.0);
            let t = [a(0, 3), a(1, 3), a(2, 3)];
            let mut rmat = [[0.0f64; 3]; 3];
            for c in 0..3 {
                let col = [a(0, c), a(1, c), a(2, c)];
                let s = (col[0] * col[0] + col[1] * col[1] + col[2] * col[2]).sqrt();
                let inv = if s > 1e-8 { 1.0 / s } else { 1.0 };
                rmat[0][c] = col[0] * inv;
                rmat[1][c] = col[1] * inv;
                rmat[2][c] = col[2] * inv;
            }
            return (t, quat_from_rot_mat(rmat));
        }
    }
    let t = nd
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
            ]
        })
        .unwrap_or([0.0; 3]);
    let q = nd
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 4)
        .map(|a| {
            quat_norm([
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
                a[3].as_f64().unwrap_or(1.0),
            ])
        })
        .unwrap_or_else(quat_identity);
    (t, q)
}

fn interp_vec3(t_in: &[f64], v_raw: &[f64], t_out: &[f64], step: bool) -> Vec<[f64; 3]> {
    let n_in = t_in.len();
    let v_count = v_raw.len() / 3;
    let cubic = v_count == n_in * 3;
    let val_at = |i: usize| -> [f64; 3] {
        let idx = if cubic { (i * 3 + 1) * 3 } else { i * 3 };
        if idx + 2 < v_raw.len() {
            [v_raw[idx], v_raw[idx + 1], v_raw[idx + 2]]
        } else {
            [0.0; 3]
        }
    };
    if n_in <= 1 {
        return vec![val_at(0); t_out.len()];
    }
    let mut out = Vec::with_capacity(t_out.len());
    for &t in t_out {
        if t <= t_in[0] {
            out.push(val_at(0));
            continue;
        }
        if t >= t_in[n_in - 1] {
            out.push(val_at(n_in - 1));
            continue;
        }
        let mut hi = t_in.partition_point(|&x| x < t);
        if hi == 0 {
            hi = 1;
        }
        let lo = hi - 1;
        if step {
            out.push(val_at(lo));
        } else {
            let span = (t_in[hi] - t_in[lo]).max(1e-9);
            let u = ((t - t_in[lo]) / span).clamp(0.0, 1.0);
            let a = val_at(lo);
            let b = val_at(hi);
            out.push([
                a[0] + u * (b[0] - a[0]),
                a[1] + u * (b[1] - a[1]),
                a[2] + u * (b[2] - a[2]),
            ]);
        }
    }
    out
}

fn interp_quat(t_in: &[f64], q_raw: &[f64], t_out: &[f64], step: bool) -> Vec<[f64; 4]> {
    let n_in = t_in.len();
    let q_count = q_raw.len() / 4;
    let cubic = q_count == n_in * 3;
    let q_at = |i: usize| -> [f64; 4] {
        let idx = if cubic { (i * 3 + 1) * 4 } else { i * 4 };
        if idx + 3 < q_raw.len() {
            quat_norm([q_raw[idx], q_raw[idx + 1], q_raw[idx + 2], q_raw[idx + 3]])
        } else {
            quat_identity()
        }
    };
    if n_in <= 1 {
        return vec![q_at(0); t_out.len()];
    }
    // Deduplicate non-increasing timestamps
    let mut ut: Vec<f64> = Vec::with_capacity(n_in);
    let mut uq: Vec<[f64; 4]> = Vec::with_capacity(n_in);
    for i in 0..n_in {
        if ut.last().map(|&prev| t_in[i] > prev).unwrap_or(true) {
            ut.push(t_in[i]);
            uq.push(q_at(i));
        }
    }
    if ut.len() <= 1 {
        return vec![uq.first().copied().unwrap_or_else(quat_identity); t_out.len()];
    }
    let mut out = Vec::with_capacity(t_out.len());
    for &t in t_out {
        if t <= ut[0] {
            out.push(uq[0]);
            continue;
        }
        if t >= ut[ut.len() - 1] {
            out.push(uq[uq.len() - 1]);
            continue;
        }
        let mut hi = ut.partition_point(|&x| x < t);
        if hi == 0 {
            hi = 1;
        }
        let lo = hi - 1;
        if step {
            out.push(uq[lo]);
        } else {
            let span = (ut[hi] - ut[lo]).max(1e-9);
            let u = ((t - ut[lo]) / span).clamp(0.0, 1.0);
            out.push(quat_slerp(uq[lo], uq[hi], u));
        }
    }
    out
}

/// Extract and retarget humanoid animation clips from any `.glb` onto Mixamo-22.
pub fn retarget_glb_animation_bytes(
    raw_bytes: &[u8],
    fallback_name: &str,
    target_hips_y: f32,
) -> Result<Vec<AnimClip>, String> {
    if raw_bytes.len() < 20 || &raw_bytes[0..4] != b"glTF" {
        return Err("Invalid GLB file header.".into());
    }
    let j_len = u32::from_le_bytes(raw_bytes[12..16].try_into().unwrap()) as usize;
    if &raw_bytes[16..20] != b"JSON" || 20 + j_len > raw_bytes.len() {
        return Err("Corrupt GLB JSON chunk.".into());
    }
    let gltf: Value =
        serde_json::from_slice(&raw_bytes[20..20 + j_len]).map_err(|e| format!("GLB JSON: {}", e))?;
    let b_off = 20 + j_len;
    let blob: &[u8] =
        if b_off + 8 <= raw_bytes.len() && &raw_bytes[b_off + 4..b_off + 8] == b"BIN\0" {
            let b_len = u32::from_le_bytes(raw_bytes[b_off..b_off + 4].try_into().unwrap()) as usize;
            let end = (b_off + 8 + b_len).min(raw_bytes.len());
            &raw_bytes[b_off + 8..end]
        } else {
            &[]
        };

    let anims = gltf["animations"]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or("Uploaded GLB contains no animation clips.")?;
    let nodes = gltf["nodes"]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or("Uploaded GLB has no scene nodes.")?;

    let n_nodes = nodes.len();
    let mut parents = vec![-1i32; n_nodes];
    for (pi, nd) in nodes.iter().enumerate() {
        if let Some(chs) = nd["children"].as_array() {
            for ch in chs {
                if let Some(ci) = ch.as_u64().map(|v| v as usize) {
                    if ci < n_nodes {
                        parents[ci] = pi as i32;
                    }
                }
            }
        }
    }

    // Topological order (parent before child)
    let mut topo = Vec::with_capacity(n_nodes);
    let mut visited = vec![0u8; n_nodes]; // 0=unvisited, 1=visiting, 2=done
    fn dfs(u: usize, parents: &[i32], visited: &mut [u8], topo: &mut Vec<usize>) {
        if visited[u] != 0 {
            return;
        }
        visited[u] = 1;
        if parents[u] >= 0 {
            dfs(parents[u] as usize, parents, visited, topo);
        }
        visited[u] = 2;
        topo.push(u);
    }
    for i in 0..n_nodes {
        dfs(i, &parents, &mut visited, &mut topo);
    }

    let mut bind_local_t = vec![[0.0f64; 3]; n_nodes];
    let mut bind_local_r = vec![quat_identity(); n_nodes];
    let mut bind_world_r = vec![quat_identity(); n_nodes];
    let mut bind_world_p = vec![[0.0f64; 3]; n_nodes];

    for &u in &topo {
        let (lt, lr) = node_trs(&nodes[u]);
        bind_local_t[u] = lt;
        bind_local_r[u] = lr;
        let p = parents[u];
        if p >= 0 {
            let pu = p as usize;
            bind_world_r[u] = quat_norm(quat_mul(bind_world_r[pu], lr));
            let rot_lt = quat_apply(bind_world_r[pu], lt);
            bind_world_p[u] = [
                bind_world_p[pu][0] + rot_lt[0],
                bind_world_p[pu][1] + rot_lt[1],
                bind_world_p[pu][2] + rot_lt[2],
            ];
        } else {
            bind_world_r[u] = lr;
            bind_world_p[u] = lt;
        }
    }

    let mut mapped_src: HashMap<usize, usize> = HashMap::new();
    for (u, nd) in nodes.iter().enumerate() {
        let name = nd["name"].as_str().unwrap_or("");
        if let Some(m_idx) = map_humanoid_bone_index(name) {
            mapped_src.entry(m_idx).or_insert(u);
        }
    }
    if mapped_src.len() < 4 {
        return Err(
            "Could not match humanoid joint names in GLB (expected Mixamo/Quaternius/VRM bones)."
                .into(),
        );
    }

    let hips_u = *mapped_src.get(&0).unwrap_or(&topo[0]);
    let min_y = mapped_src
        .values()
        .map(|&u| bind_world_p[u][1])
        .fold(f64::INFINITY, f64::min);
    let src_hips_h = (bind_world_p[hips_u][1] - min_y).max(1e-3);
    let pos_scale = target_hips_y as f64 / src_hips_h;

    let mut clips_out = Vec::new();
    for (anim_i, anim) in anims.iter().enumerate() {
        let Some(channels) = anim["channels"].as_array() else {
            continue;
        };
        let Some(samplers) = anim["samplers"].as_array() else {
            continue;
        };

        let mut min_t = f64::INFINITY;
        let mut max_t = 0.0f64;
        let mut rot_tracks: HashMap<usize, (Vec<f64>, Vec<f64>, bool)> = HashMap::new();
        let mut trans_tracks: HashMap<usize, (Vec<f64>, Vec<f64>, bool)> = HashMap::new();

        for ch in channels {
            let Some(ni) = ch["target"]["node"].as_u64().map(|v| v as usize) else {
                continue;
            };
            let path_prop = ch["target"]["path"].as_str().unwrap_or("");
            if path_prop != "rotation" && path_prop != "translation" {
                continue;
            }
            let Some(s_idx) = ch["sampler"].as_u64().map(|v| v as usize) else {
                continue;
            };
            let Some(samp) = samplers.get(s_idx) else {
                continue;
            };
            let Some(in_acc) = samp["input"].as_u64().map(|v| v as usize) else {
                continue;
            };
            let Some(out_acc) = samp["output"].as_u64().map(|v| v as usize) else {
                continue;
            };
            let Ok((t_in, _, _)) = glb_read_accessor_f64(&gltf, blob, in_acc) else {
                continue;
            };
            let Ok((v_in, _, _)) = glb_read_accessor_f64(&gltf, blob, out_acc) else {
                continue;
            };
            if t_in.is_empty() {
                continue;
            }
            min_t = min_t.min(t_in[0]);
            max_t = max_t.max(t_in[t_in.len() - 1]);
            let is_step = samp["interpolation"].as_str() == Some("STEP");
            if path_prop == "rotation" {
                rot_tracks.insert(ni, (t_in, v_in, is_step));
            } else {
                trans_tracks.insert(ni, (t_in, v_in, is_step));
            }
        }

        if rot_tracks.is_empty() && trans_tracks.is_empty() {
            continue;
        }
        if !min_t.is_finite() {
            min_t = 0.0;
        }
        let dur = (max_t - min_t).max(0.0);
        let n_f = if dur > 1e-4 {
            ((dur * 30.0).round() as usize + 1).clamp(2, 600)
        } else {
            2
        };
        let t_eval = linspace(
            min_t,
            if dur > 1e-4 { max_t } else { min_t + 1.0 / 30.0 },
            n_f,
        );
        let times_out: Vec<f32> = t_eval.iter().map(|&t| (t - min_t) as f32).collect();

        let mut anim_world_r: Vec<Vec<[f64; 4]>> = vec![vec![quat_identity(); n_f]; n_nodes];
        let mut anim_world_p: HashMap<usize, Vec<[f64; 3]>> = HashMap::new();

        for &u in &topo {
            let lr = if let Some((ti, vi, step)) = rot_tracks.get(&u) {
                interp_quat(ti, vi, &t_eval, *step)
            } else {
                vec![bind_local_r[u]; n_f]
            };
            let lt = if let Some((ti, vi, step)) = trans_tracks.get(&u) {
                interp_vec3(ti, vi, &t_eval, *step)
            } else {
                vec![bind_local_t[u]; n_f]
            };
            let p = parents[u];
            if p >= 0 {
                let pu = p as usize;
                for fi in 0..n_f {
                    anim_world_r[u][fi] = quat_norm(quat_mul(anim_world_r[pu][fi], lr[fi]));
                }
                if u == hips_u || anim_world_p.contains_key(&pu) {
                    let parent_p = anim_world_p
                        .get(&pu)
                        .cloned()
                        .unwrap_or_else(|| vec![bind_world_p[pu]; n_f]);
                    let mut wp = Vec::with_capacity(n_f);
                    for fi in 0..n_f {
                        let rlt = quat_apply(anim_world_r[pu][fi], lt[fi]);
                        wp.push([
                            parent_p[fi][0] + rlt[0],
                            parent_p[fi][1] + rlt[1],
                            parent_p[fi][2] + rlt[2],
                        ]);
                    }
                    anim_world_p.insert(u, wp);
                }
            } else {
                anim_world_r[u] = lr;
                anim_world_p.insert(u, lt);
            }
        }

        // World-space rotation delta from source bind pose: dR_w = R_anim_w * R_bind_w^-1
        let mut tgt_world_r: Vec<Vec<[f64; 4]>> = vec![vec![quat_identity(); n_f]; 22];
        for j in 0..22 {
            if let Some(&u) = mapped_src.get(&j) {
                let inv_bind = quat_inv(bind_world_r[u]);
                tgt_world_r[j] = anim_world_r[u]
                    .iter()
                    .map(|&r| quat_norm(quat_mul(r, inv_bind)))
                    .collect();
            } else if MIXAMO_22_PARENTS[j] >= 0 {
                tgt_world_r[j] = tgt_world_r[MIXAMO_22_PARENTS[j] as usize].clone();
            }
        }

        let mut rot_out: BTreeMap<usize, Vec<[f32; 4]>> = BTreeMap::new();
        for j in 0..22 {
            if !mapped_src.contains_key(&j) {
                continue;
            }
            let p = MIXAMO_22_PARENTS[j];
            let mut qs = Vec::with_capacity(n_f);
            for fi in 0..n_f {
                let lr = if p >= 0 {
                    quat_norm(quat_mul(
                        quat_inv(tgt_world_r[p as usize][fi]),
                        tgt_world_r[j][fi],
                    ))
                } else {
                    tgt_world_r[j][fi]
                };
                qs.push(qf32(lr));
            }
            rot_out.insert(j, qs);
        }

        let hips_w = anim_world_p
            .get(&hips_u)
            .cloned()
            .unwrap_or_else(|| vec![bind_world_p[hips_u]; n_f]);
        let bp = bind_world_p[hips_u];
        let hips_delta: Vec<[f32; 3]> = hips_w
            .iter()
            .map(|p| {
                [
                    ((p[0] - bp[0]) * pos_scale) as f32,
                    ((p[1] - bp[1]) * pos_scale) as f32,
                    ((p[2] - bp[2]) * pos_scale) as f32,
                ]
            })
            .collect();

        let raw_title = anim["name"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| {
                if anims.len() == 1 {
                    fallback_name.to_string()
                } else {
                    format!("{}_{}", fallback_name, anim_i + 1)
                }
            });
        let clean_name = safe_clip_slug(&raw_title, &format!("Custom_Anim_{}", anim_i + 1));
        let clip_dur = (times_out.last().copied().unwrap_or(0.0) * 100.0).round() / 100.0;
        clips_out.push(AnimClip {
            id: clean_name.to_ascii_lowercase(),
            name: clean_name,
            duration: clip_dur,
            frames: n_f,
            times: times_out,
            rotations: rot_out,
            hips_offset: hips_delta,
        });
    }

    if clips_out.is_empty() {
        return Err("No valid rotation/translation tracks found in GLB animations.".into());
    }
    Ok(clips_out)
}

pub fn retarget_animation_file(
    raw_bytes: &[u8],
    filename: &str,
    target_hips_y: f32,
) -> Result<Vec<AnimClip>, String> {
    let p = Path::new(filename);
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let stem = p
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("custom_anim");
    if ext == "bvh" {
        return retarget_bvh_bytes(raw_bytes, stem, target_hips_y);
    }
    if ext == "glb" || ext == "gltf" || raw_bytes.starts_with(b"glTF") {
        return retarget_glb_animation_bytes(raw_bytes, stem, target_hips_y);
    }
    Err("Unsupported animation file format. Upload a .bvh or .glb file.".into())
}

// =========================================================================
// Compact NumPy .npy / .npz Codec
// =========================================================================

pub struct NpyArray {
    pub descr: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

pub fn encode_npy(descr: &str, shape: &[usize], payload: &[u8]) -> Vec<u8> {
    let shape_str = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => {
            let parts: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            format!("({})", parts.join(", "))
        }
    };
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
        descr, shape_str
    );
    // Pad so 10 + header_len is divisible by 64, ending in '\n'
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let hlen = header.len() as u16;
    let mut out = Vec::with_capacity(10 + header.len() + payload.len());
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&hlen.to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(payload);
    out
}

pub fn encode_npy_u32_str_array(items: &[String], max_chars: usize) -> Vec<u8> {
    let width = max_chars.max(1);
    let mut raw = vec![0u8; items.len() * width * 4];
    for (i, s) in items.iter().enumerate() {
        for (c_idx, ch) in s.chars().take(width).enumerate() {
            let off = (i * width + c_idx) * 4;
            raw[off..off + 4].copy_from_slice(&(ch as u32).to_le_bytes());
        }
    }
    encode_npy(&format!("<U{}", width), &[items.len()], &raw)
}

pub fn encode_npy_scalar_str(s: &str) -> Vec<u8> {
    let chars: Vec<u32> = s.chars().map(|c| c as u32).collect();
    let width = chars.len().max(1);
    let mut raw = vec![0u8; width * 4];
    for (i, ch) in chars.iter().enumerate() {
        raw[i * 4..i * 4 + 4].copy_from_slice(&ch.to_le_bytes());
    }
    encode_npy(&format!("<U{}", width), &[], &raw)
}

pub fn decode_npy(bytes: &[u8]) -> Result<NpyArray, String> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err("invalid .npy magic".into());
    }
    let major = bytes[6];
    let (hlen, body_off) = if major == 1 {
        let l = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (l, 10 + l)
    } else if major == 2 || major == 3 {
        if bytes.len() < 12 {
            return Err("truncated .npy v2 header".into());
        }
        let l = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (l, 12 + l)
    } else {
        return Err(format!("unsupported .npy version {}", major));
    };
    if body_off > bytes.len() {
        return Err("truncated .npy header".into());
    }
    let hstart = body_off - hlen;
    let hdr = std::str::from_utf8(&bytes[hstart..body_off]).map_err(|_| "non-utf8 .npy header")?;

    let extract_quoted = |key: &str| -> Option<String> {
        let idx = hdr.find(key)?;
        let rest = &hdr[idx + key.len()..];
        let colon = rest.find(':')?;
        let after = rest[colon + 1..].trim_start();
        let q = after.chars().next()?;
        if q != '\'' && q != '"' {
            return None;
        }
        let inner = &after[1..];
        let end = inner.find(q)?;
        Some(inner[..end].to_string())
    };
    let descr = extract_quoted("descr").ok_or("missing descr in .npy header")?;

    let shape_idx = hdr.find("shape").ok_or("missing shape in .npy header")?;
    let srest = &hdr[shape_idx..];
    let lp = srest.find('(').ok_or("bad shape in .npy header")?;
    let rp = srest[lp..].find(')').ok_or("bad shape in .npy header")? + lp;
    let mut shape = Vec::new();
    for part in srest[lp + 1..rp].split(',') {
        let t = part.trim();
        if !t.is_empty() {
            shape.push(t.parse::<usize>().map_err(|_| "invalid dim in .npy shape")?);
        }
    }

    Ok(NpyArray {
        descr,
        shape,
        data: bytes[body_off..].to_vec(),
    })
}

impl NpyArray {
    pub fn as_f32_vec(&self) -> Result<Vec<f32>, String> {
        let d = self.descr.trim_start_matches(['<', '|', '=']);
        match d {
            "f4" => Ok(self
                .data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()),
            "f8" => Ok(self
                .data
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
                .collect()),
            _ => Err(format!("expected float .npy, got {}", self.descr)),
        }
    }

    pub fn as_i64_vec(&self) -> Result<Vec<i64>, String> {
        let d = self.descr.trim_start_matches(['<', '|', '=']);
        match d {
            "i8" => Ok(self
                .data
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect()),
            "i4" => Ok(self
                .data
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64)
                .collect()),
            "i2" => Ok(self
                .data
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes(c.try_into().unwrap()) as i64)
                .collect()),
            "u2" => Ok(self
                .data
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()) as i64)
                .collect()),
            "u4" => Ok(self
                .data
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as i64)
                .collect()),
            _ => Err(format!("expected int .npy, got {}", self.descr)),
        }
    }

    pub fn as_strings(&self) -> Result<Vec<String>, String> {
        let d = self.descr.trim_start_matches(['<', '|', '=']);
        let count: usize = self.shape.iter().product::<usize>().max(if self.shape.is_empty() { 1 } else { 0 });
        if let Some(rest) = d.strip_prefix('U') {
            let width: usize = rest.parse().map_err(|_| "bad U width")?;
            let elem_bytes = width * 4;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let start = i * elem_bytes;
                if start + elem_bytes > self.data.len() {
                    break;
                }
                let mut s = String::new();
                for c in self.data[start..start + elem_bytes].chunks_exact(4) {
                    let cp = u32::from_le_bytes(c.try_into().unwrap());
                    if cp == 0 {
                        break;
                    }
                    if let Some(ch) = char::from_u32(cp) {
                        s.push(ch);
                    }
                }
                out.push(s);
            }
            Ok(out)
        } else if let Some(rest) = d.strip_prefix('S') {
            let width: usize = rest.parse().map_err(|_| "bad S width")?;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let start = i * width;
                if start + width > self.data.len() {
                    break;
                }
                let slice = &self.data[start..start + width];
                let end = slice.iter().position(|&b| b == 0).unwrap_or(width);
                out.push(String::from_utf8_lossy(&slice[..end]).into_owned());
            }
            Ok(out)
        } else {
            Err(format!("expected string .npy, got {}", self.descr))
        }
    }
}

pub fn write_npz_bytes(entries: &[(&str, Vec<u8>)]) -> Result<Vec<u8>, String> {
    let mut cur = Cursor::new(Vec::new());
    {
        let mut zw = ZipWriter::new(&mut cur);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for (name, bytes) in entries {
            zw.start_file(*name, opts)
                .map_err(|e| format!("npz start {}: {}", name, e))?;
            zw.write_all(bytes)
                .map_err(|e| format!("npz write {}: {}", name, e))?;
        }
        zw.finish().map_err(|e| format!("npz finish: {}", e))?;
    }
    Ok(cur.into_inner())
}

/// The arrays of an `.npz` held in memory, by name (without `.npy`).
pub fn read_npz_bytes(raw: &[u8]) -> Result<HashMap<String, NpyArray>, String> {
    let mut za = ZipArchive::new(Cursor::new(raw)).map_err(|e| format!("open npz: {}", e))?;
    let mut out = HashMap::new();
    let mut unpacked = 0u64;
    for i in 0..za.len() {
        let mut f = za.by_index(i).map_err(|e| format!("npz entry: {}", e))?;
        let key = f
            .name()
            .strip_suffix(".npy")
            .unwrap_or(f.name())
            .to_string();
        let buf = super::npz_io::read_npz_member(
            &mut f,
            &key,
            super::npz_io::MAX_NPZ_UNPACKED_BYTES,
            &mut unpacked,
        )?;
        out.insert(key, decode_npy(&buf)?);
    }
    Ok(out)
}

/// The `.npz` bytes `save_custom_clip_npz` writes for a clip (its id is the file name, not stored).
pub fn encode_custom_clip_npz(clip: &AnimClip) -> Result<Vec<u8>, String> {
    let mut t_raw = Vec::with_capacity(clip.times.len() * 4);
    for &t in &clip.times {
        t_raw.extend_from_slice(&t.to_le_bytes());
    }
    let indices: Vec<i32> = clip.rotations.keys().map(|&k| k as i32).collect();
    let mut idx_raw = Vec::with_capacity(indices.len() * 4);
    for &idx in &indices {
        idx_raw.extend_from_slice(&idx.to_le_bytes());
    }
    let n_f = clip.times.len();
    let mut q_raw = Vec::with_capacity(indices.len() * n_f * 16);
    for &k in clip.rotations.keys() {
        let qs = &clip.rotations[&k];
        for fi in 0..n_f {
            let q = qs.get(fi).copied().unwrap_or([0.0, 0.0, 0.0, 1.0]);
            for c in q {
                q_raw.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    let mut h_raw = Vec::with_capacity(clip.hips_offset.len() * 12);
    for h in &clip.hips_offset {
        for c in h {
            h_raw.extend_from_slice(&c.to_le_bytes());
        }
    }

    let entries = vec![
        ("name.npy", encode_npy_scalar_str(&clip.name)),
        ("times.npy", encode_npy("<f4", &[n_f], &t_raw)),
        ("rot_indices.npy", encode_npy("<i4", &[indices.len()], &idx_raw)),
        (
            "rot_quats.npy",
            encode_npy("<f4", &[indices.len(), n_f, 4], &q_raw),
        ),
        (
            "hips_offset.npy",
            encode_npy("<f4", &[clip.hips_offset.len(), 3], &h_raw),
        ),
    ];
    write_npz_bytes(&entries)
}

/// A clip from the bytes of its `.npz` (`id` is its file stem). None when it can't be read.
pub fn load_custom_clip_npz_bytes(raw: &[u8], id: &str) -> Option<AnimClip> {
    let map = read_npz_bytes(raw).ok()?;
    let name = map
        .get("name")?
        .as_strings()
        .ok()?
        .into_iter()
        .next()
        .unwrap_or_else(|| "Custom_Anim".to_string());
    let times = map.get("times")?.as_f32_vec().ok()?;
    let n_f = times.len();
    let indices = map.get("rot_indices")?.as_i64_vec().ok()?;
    let quats_flat = map.get("rot_quats")?.as_f32_vec().ok()?;
    let hips_flat = map.get("hips_offset")?.as_f32_vec().ok()?;

    let mut rotations = BTreeMap::new();
    for (k, &idx) in indices.iter().enumerate() {
        if idx < 0 {
            continue;
        }
        let mut track = Vec::with_capacity(n_f);
        let base = k * n_f * 4;
        for fi in 0..n_f {
            let o = base + fi * 4;
            if o + 3 < quats_flat.len() {
                track.push([
                    quats_flat[o],
                    quats_flat[o + 1],
                    quats_flat[o + 2],
                    quats_flat[o + 3],
                ]);
            }
        }
        if track.len() == n_f {
            rotations.insert(idx as usize, track);
        }
    }
    let mut hips_offset = Vec::with_capacity(n_f);
    for c in hips_flat.chunks_exact(3) {
        hips_offset.push([c[0], c[1], c[2]]);
    }
    let id = id.to_string();
    let duration = if n_f > 1 {
        ((times[n_f - 1] - times[0]) * 100.0).round() / 100.0
    } else {
        0.0
    };
    Some(AnimClip {
        id,
        name,
        duration,
        frames: n_f,
        times,
        rotations,
        hips_offset,
    })
}

// =========================================================================
// Unified Clip Format (Phase 2: joint-name-keyed tracks + meta + settings)
// =========================================================================

fn default_clip_fps() -> f32 {
    30.0
}

fn default_clip_play() -> String {
    "loop".to_string()
}

fn default_clip_source() -> String {
    "preset".to_string()
}

fn default_clip_space() -> String {
    "local_delta".to_string()
}

fn default_meta_obj() -> Value {
    json!({})
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnifiedJointTrack {
    #[serde(default)]
    pub r: Vec<[f32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t: Option<Vec<[f32; 3]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s: Option<Vec<[f32; 3]>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnifiedClip {
    #[serde(default)]
    pub id: String,
    pub name: String,
    #[serde(default = "default_clip_space")]
    pub space: String,
    #[serde(default = "default_clip_fps")]
    pub fps: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stepped_fps: Option<u32>,
    #[serde(default = "default_clip_play")]
    pub play: String,
    #[serde(rename = "loop", default)]
    pub loop_clip: bool,
    #[serde(default)]
    pub in_place: bool,
    #[serde(default = "default_clip_source")]
    pub source: String,
    #[serde(default)]
    pub duration: f32,
    #[serde(default)]
    pub joints: BTreeMap<String, UnifiedJointTrack>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<Vec<[f32; 3]>>,
    #[serde(default = "default_meta_obj")]
    pub meta: Value,
}

impl UnifiedClip {
    pub fn frame_count(&self) -> usize {
        if let Some(ref r) = self.root {
            if !r.is_empty() {
                return r.len();
            }
        }
        for tr in self.joints.values() {
            if !tr.r.is_empty() {
                return tr.r.len();
            }
            if let Some(ref t) = tr.t {
                if !t.is_empty() {
                    return t.len();
                }
            }
            if let Some(ref s) = tr.s {
                if !s.is_empty() {
                    return s.len();
                }
            }
        }
        0
    }

    pub fn computed_duration(&self) -> f32 {
        let n = self.frame_count();
        let fps = if self.fps.is_finite() && self.fps > 0.0 {
            self.fps
        } else {
            30.0
        };
        if n > 1 {
            (((n - 1) as f32 / fps) * 100.0).round() / 100.0
        } else {
            0.0
        }
    }
}

pub fn encode_unified_clip_npz(clip: &UnifiedClip) -> Result<Vec<u8>, String> {
    let n_f = clip.frame_count();
    if n_f < 2 {
        return Err("Clip must have at least 2 frames.".to_string());
    }
    let fps = if clip.fps.is_finite() && clip.fps > 0.0 {
        clip.fps
    } else {
        30.0
    };
    let joint_names: Vec<String> = clip.joints.keys().cloned().collect();
    let mut rot_names: Vec<String> = Vec::new();
    let mut trans_names: Vec<String> = Vec::new();
    let mut scale_names: Vec<String> = Vec::new();
    for name in &joint_names {
        let tr = &clip.joints[name];
        if !tr.r.is_empty() {
            rot_names.push(name.clone());
        }
        if tr.t.as_ref().map_or(false, |v| !v.is_empty()) {
            trans_names.push(name.clone());
        }
        if tr.s.as_ref().map_or(false, |v| !v.is_empty()) {
            scale_names.push(name.clone());
        }
    }

    let mut q_raw = Vec::with_capacity(rot_names.len() * n_f * 16);
    for name in &rot_names {
        let qs = &clip.joints[name].r;
        for fi in 0..n_f {
            let q = qs.get(fi).copied().unwrap_or([0.0, 0.0, 0.0, 1.0]);
            for c in q {
                q_raw.extend_from_slice(&c.to_le_bytes());
            }
        }
    }

    let mut tr_raw = Vec::with_capacity(trans_names.len() * n_f * 12);
    for name in &trans_names {
        let ts = clip.joints[name].t.as_ref().unwrap();
        for fi in 0..n_f {
            let v = ts.get(fi).copied().unwrap_or([0.0, 0.0, 0.0]);
            for c in v {
                tr_raw.extend_from_slice(&c.to_le_bytes());
            }
        }
    }

    let mut sc_raw = Vec::with_capacity(scale_names.len() * n_f * 12);
    for name in &scale_names {
        let ss = clip.joints[name].s.as_ref().unwrap();
        for fi in 0..n_f {
            let v = ss.get(fi).copied().unwrap_or([1.0, 1.0, 1.0]);
            for c in v {
                sc_raw.extend_from_slice(&c.to_le_bytes());
            }
        }
    }

    let has_root = clip.root.as_ref().map_or(false, |r| r.len() >= n_f);
    let mut root_raw = Vec::with_capacity(if has_root { n_f * 12 } else { 0 });
    if let Some(ref root) = clip.root {
        if root.len() >= n_f {
            for fi in 0..n_f {
                for c in root[fi] {
                    root_raw.extend_from_slice(&c.to_le_bytes());
                }
            }
        }
    }

    let space = if clip.space.is_empty() { "local_delta" } else { clip.space.as_str() };
    let header = json!({
        "format": 2,
        "space": space,
        "name": clip.name,
        "fps": fps,
        "stepped_fps": clip.stepped_fps,
        "play": clip.play,
        "in_place": clip.in_place,
        "source": clip.source,
        "frames": n_f,
        "rot_joints": rot_names,
        "trans_joints": trans_names,
        "scale_joints": scale_names,
        "has_root": has_root,
        "meta": if clip.meta.is_object() { clip.meta.clone() } else { json!({}) },
    });
    let header_bytes = serde_json::to_vec(&header).map_err(|e| format!("clip header json: {}", e))?;

    let mut entries: Vec<(&str, Vec<u8>)> = vec![("clip.json", header_bytes)];
    if !rot_names.is_empty() {
        entries.push((
            "rot_quats.npy",
            encode_npy("<f4", &[rot_names.len(), n_f, 4], &q_raw),
        ));
    }
    if !trans_names.is_empty() {
        entries.push((
            "trans_vecs.npy",
            encode_npy("<f4", &[trans_names.len(), n_f, 3], &tr_raw),
        ));
    }
    if !scale_names.is_empty() {
        entries.push((
            "scale_vecs.npy",
            encode_npy("<f4", &[scale_names.len(), n_f, 3], &sc_raw),
        ));
    }
    if has_root {
        entries.push(("root.npy", encode_npy("<f4", &[n_f, 3], &root_raw)));
    }
    write_npz_bytes(&entries)
}

pub fn load_unified_clip_npz_bytes(raw: &[u8], id: &str) -> Result<UnifiedClip, String> {
    let mut za = ZipArchive::new(Cursor::new(raw)).map_err(|e| format!("open npz: {}", e))?;
    let mut header_bytes: Option<Vec<u8>> = None;
    let mut npy_map: HashMap<String, NpyArray> = HashMap::new();
    for i in 0..za.len() {
        let mut f = za.by_index(i).map_err(|e| format!("npz entry: {}", e))?;
        let fname = f.name().to_string();
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("npz read {}: {}", fname, e))?;
        if fname == "clip.json" {
            header_bytes = Some(buf);
        } else if let Some(stem) = fname.strip_suffix(".npy") {
            npy_map.insert(stem.to_string(), decode_npy(&buf)?);
        }
    }

    if let Some(hbytes) = header_bytes {
        let h: Value =
            serde_json::from_slice(&hbytes).map_err(|e| format!("parse clip.json: {}", e))?;
        let space = h["space"].as_str().unwrap_or("local_delta").to_string();
        let name = h["name"].as_str().unwrap_or(id).to_string();
        let fps = h["fps"].as_f64().unwrap_or(30.0) as f32;
        let stepped_fps = h["stepped_fps"].as_u64().map(|v| v as u32);
        let play = h["play"].as_str().unwrap_or("loop").to_string();
        let loop_clip = play == "loop";
        let in_place = h["in_place"].as_bool().unwrap_or(false);
        let source = h["source"].as_str().unwrap_or("preset").to_string();
        let meta = if h["meta"].is_object() {
            h["meta"].clone()
        } else {
            json!({})
        };
        let n_f = h["frames"]
            .as_u64()
            .map(|v| v as usize)
            .or_else(|| npy_map.get("times").and_then(|a| a.as_f32_vec().ok()).map(|v| v.len()))
            .unwrap_or(0);

        let mut joints: BTreeMap<String, UnifiedJointTrack> = BTreeMap::new();
        if let (Some(rnames), Some(arr)) = (h["rot_joints"].as_array(), npy_map.get("rot_quats")) {
            let flat = arr.as_f32_vec()?;
            for (k, nv) in rnames.iter().enumerate() {
                let Some(jname) = nv.as_str() else { continue };
                let mut track = Vec::with_capacity(n_f);
                let base = k * n_f * 4;
                for fi in 0..n_f {
                    let o = base + fi * 4;
                    if o + 3 < flat.len() {
                        track.push([flat[o], flat[o + 1], flat[o + 2], flat[o + 3]]);
                    }
                }
                joints
                    .entry(jname.to_string())
                    .or_insert_with(|| UnifiedJointTrack { r: Vec::new(), t: None, s: None })
                    .r = track;
            }
        }
        if let (Some(tnames), Some(arr)) = (h["trans_joints"].as_array(), npy_map.get("trans_vecs")) {
            let flat = arr.as_f32_vec()?;
            for (k, nv) in tnames.iter().enumerate() {
                let Some(jname) = nv.as_str() else { continue };
                let mut track = Vec::with_capacity(n_f);
                let base = k * n_f * 3;
                for fi in 0..n_f {
                    let o = base + fi * 3;
                    if o + 2 < flat.len() {
                        track.push([flat[o], flat[o + 1], flat[o + 2]]);
                    }
                }
                joints
                    .entry(jname.to_string())
                    .or_insert_with(|| UnifiedJointTrack { r: Vec::new(), t: None, s: None })
                    .t = Some(track);
            }
        }
        if let (Some(snames), Some(arr)) = (h["scale_joints"].as_array(), npy_map.get("scale_vecs")) {
            let flat = arr.as_f32_vec()?;
            for (k, nv) in snames.iter().enumerate() {
                let Some(jname) = nv.as_str() else { continue };
                let mut track = Vec::with_capacity(n_f);
                let base = k * n_f * 3;
                for fi in 0..n_f {
                    let o = base + fi * 3;
                    if o + 2 < flat.len() {
                        track.push([flat[o], flat[o + 1], flat[o + 2]]);
                    }
                }
                joints
                    .entry(jname.to_string())
                    .or_insert_with(|| UnifiedJointTrack { r: Vec::new(), t: None, s: None })
                    .s = Some(track);
            }
        }
        let root = if let Some(arr) = npy_map.get("root") {
            let flat = arr.as_f32_vec()?;
            let mut rv = Vec::with_capacity(n_f);
            for c in flat.chunks_exact(3).take(n_f) {
                rv.push([c[0], c[1], c[2]]);
            }
            if rv.len() == n_f { Some(rv) } else { None }
        } else {
            None
        };

        let mut clip = UnifiedClip {
            id: id.to_string(),
            name,
            space,
            fps,
            stepped_fps,
            play,
            loop_clip,
            in_place,
            source,
            duration: 0.0,
            joints,
            root,
            meta,
        };
        clip.duration = clip.computed_duration();
        return Ok(clip);
    }

    // Mixamo-index `.npz` fallback
    let legacy = load_custom_clip_npz_bytes(raw, id)
        .ok_or_else(|| "Unreadable clip .npz archive.".to_string())?;
    let mut joints: BTreeMap<String, UnifiedJointTrack> = BTreeMap::new();
    for (bi, qs) in legacy.rotations {
        if let Some(&bname) = MIXAMO_22_BARE_NAMES.get(bi) {
            joints.insert(
                bname.to_string(),
                UnifiedJointTrack { r: qs, t: None, s: None },
            );
        }
    }
    let fps = if legacy.times.len() > 1 {
        let dt = (legacy.times[legacy.times.len() - 1] - legacy.times[0])
            / (legacy.times.len() - 1) as f32;
        if dt > 1e-4 { (1.0 / dt).round() } else { 30.0 }
    } else {
        30.0
    };
    let root = if legacy.hips_offset.len() == legacy.times.len() {
        Some(legacy.hips_offset)
    } else {
        None
    };
    let mut clip = UnifiedClip {
        id: legacy.id,
        name: legacy.name,
        space: "local_delta".to_string(),
        fps,
        stepped_fps: None,
        play: "loop".to_string(),
        loop_clip: true,
        in_place: false,
        source: "import".to_string(),
        duration: legacy.duration,
        joints,
        root,
        meta: json!({}),
    };
    clip.duration = clip.computed_duration();
    Ok(clip)
}

/// Apply clip playback modifiers (`in_place`, `play == "idle"` tail blend, and optional `stepped_fps`
/// resampling) and return `(times, joints, root, is_stepped)`.
pub fn sample_unified_clip(
    clip: &UnifiedClip,
) -> (
    Vec<f32>,
    BTreeMap<String, UnifiedJointTrack>,
    Option<Vec<[f32; 3]>>,
    bool,
) {
    let n_f = clip.frame_count();
    let fps = if clip.fps.is_finite() && clip.fps > 0.0 {
        clip.fps
    } else {
        30.0
    };
    if n_f < 2 {
        return (vec![0.0, 1.0 / fps], clip.joints.clone(), clip.root.clone(), false);
    }
    let duration = (n_f - 1) as f32 / fps;

    // 1. Copy tracks and apply `in_place` and `play == "idle"` tail blend.
    let mut joints = clip.joints.clone();
    let mut root = clip.root.clone();

    if clip.in_place {
        if let Some(ref mut r) = root {
            if let Some(&first) = r.first() {
                for p in r.iter_mut() {
                    p[0] = first[0];
                    p[2] = first[2];
                }
            }
        }
    }

    if clip.play == "idle" {
        let blend_frames = ((0.25 * fps).round() as usize).clamp(2, n_f / 2);
        let start = n_f.saturating_sub(blend_frames);
        for fi in start..n_f {
            let alpha = (fi - start) as f32 / (n_f - 1 - start).max(1) as f32;
            let smooth = alpha * alpha * (3.0 - 2.0 * alpha);
            for tr in joints.values_mut() {
                if let Some(q) = tr.r.get_mut(fi) {
                    let s = quat_slerp(
                        [q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64],
                        [0.0, 0.0, 0.0, 1.0],
                        smooth as f64,
                    );
                    *q = [s[0] as f32, s[1] as f32, s[2] as f32, s[3] as f32];
                }
                if let Some(ref mut ts) = tr.t {
                    if let Some(v) = ts.get_mut(fi) {
                        v[0] *= 1.0 - smooth;
                        v[1] *= 1.0 - smooth;
                        v[2] *= 1.0 - smooth;
                    }
                }
                if let Some(ref mut ss) = tr.s {
                    if let Some(v) = ss.get_mut(fi) {
                        v[0] = v[0] * (1.0 - smooth) + smooth;
                        v[1] = v[1] * (1.0 - smooth) + smooth;
                        v[2] = v[2] * (1.0 - smooth) + smooth;
                    }
                }
            }
            if let Some(ref mut r) = root {
                if let Some(v) = r.get_mut(fi) {
                    v[0] *= 1.0 - smooth;
                    v[1] *= 1.0 - smooth;
                    v[2] *= 1.0 - smooth;
                }
            }
        }
    }

    // 2. Stepped FPS resampling when stepped_fps is set (e.g. 8, 10, 12).
    if let Some(sfps) = clip.stepped_fps.filter(|&s| s >= 2 && (s as f32) < fps) {
        let out_n = ((duration * sfps as f32).round() as usize + 1).max(2);
        let mut out_times = Vec::with_capacity(out_n);
        let mut sample_idx = Vec::with_capacity(out_n);
        for i in 0..out_n {
            let t = if i + 1 == out_n {
                duration
            } else {
                (i as f32 / sfps as f32).min(duration)
            };
            out_times.push(t);
            let fi = if i + 1 == out_n {
                n_f - 1
            } else {
                ((t * fps).floor() as usize).min(n_f - 1)
            };
            sample_idx.push(fi);
        }
        let mut out_joints = BTreeMap::new();
        for (jname, tr) in joints {
            let r = if tr.r.is_empty() {
                Vec::new()
            } else {
                sample_idx
                    .iter()
                    .map(|&fi| tr.r[fi.min(tr.r.len() - 1)])
                    .collect()
            };
            let t = tr.t.map(|ts| {
                sample_idx
                    .iter()
                    .map(|&fi| ts[fi.min(ts.len() - 1)])
                    .collect()
            });
            let s = tr.s.map(|ss| {
                sample_idx
                    .iter()
                    .map(|&fi| ss[fi.min(ss.len() - 1)])
                    .collect()
            });
            out_joints.insert(jname, UnifiedJointTrack { r, t, s });
        }
        let out_root = root.map(|r| {
            sample_idx
                .iter()
                .map(|&fi| r[fi.min(r.len() - 1)])
                .collect()
        });
        return (out_times, out_joints, out_root, true);
    }

    let times: Vec<f32> = (0..n_f).map(|i| i as f32 / fps).collect();
    (times, joints, root, false)
}

/// Convert a built-in Mixamo-22 procedural clip into a `UnifiedClip`.
pub fn builtin_mixamo_unified_clip(
    clip_id: &str,
    hips_bind: [f32; 3],
    joint_positions: Option<&[[f32; 3]]>,
    verts: Option<&[[f32; 3]]>,
) -> Option<UnifiedClip> {
    let built = build_builtin_clip(clip_id, hips_bind, joint_positions, verts)?;
    let mut joints = BTreeMap::new();
    for (bi, qs) in built.rotations {
        if let Some(&bname) = MIXAMO_22_BARE_NAMES.get(bi) {
            joints.insert(bname.to_string(), UnifiedJointTrack { r: qs, t: None, s: None });
        }
    }
    let root: Vec<[f32; 3]> = built
        .hips_translation
        .iter()
        .map(|h| [h[0] - hips_bind[0], h[1] - hips_bind[1], h[2] - hips_bind[2]])
        .collect();
    let fps = if built.times.len() > 1 {
        let dt = (built.times[built.times.len() - 1] - built.times[0])
            / (built.times.len() - 1) as f32;
        if dt > 1e-4 { (1.0 / dt).round() } else { 30.0 }
    } else {
        30.0
    };
    let mut clip = UnifiedClip {
        id: clip_id.to_string(),
        name: built.name,
        space: "local_delta".to_string(),
        fps,
        stepped_fps: None,
        play: "loop".to_string(),
        loop_clip: true,
        in_place: false,
        source: "preset".to_string(),
        duration: 0.0,
        joints,
        root: Some(root),
        meta: json!({"core": {"preset": clip_id}}),
    };
    clip.duration = clip.computed_duration();
    Some(clip)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_11_builtin_clips_build() {
        for &(cid, _, _, dur) in CLIP_LIBRARY_SPEC {
            let clip = build_builtin_clip(cid, [0.0, 0.92, 0.0], None, None)
                .unwrap_or_else(|| panic!("missing builtin clip {}", cid));
            assert_eq!(clip.name, cid);
            assert!(clip.times.len() >= 13);
            assert!((clip.times.last().copied().unwrap() - dur).abs() < 1e-3);
            assert_eq!(clip.hips_translation.len(), clip.times.len());
            assert!(!clip.rotations.is_empty());
        }
        assert!(build_builtin_clip("unknown_clip", [0.0; 3], None, None).is_none());
    }

    #[test]
    fn test_arm_swing_quaternion_order() {
        // Applying q_drop_l = rz(-pi/2) first drops +X arm to -Y;
        // then rx(+0.5) swings the lowered -Y arm forward/back in Z (non-zero Z!).
        let q = quat_mul(rx(0.5), rz(-std::f64::consts::FRAC_PI_2));
        let tip = quat_apply(q, [1.0, 0.0, 0.0]);
        assert!(tip[2].abs() > 0.4, "lowered arm should swing in Z, got {:?}", tip);
        assert!(tip[1] < -0.7, "arm should stay lowered, got {:?}", tip);
    }

    #[test]
    fn test_bone_mapping_and_bvh_retarget() {
        assert_eq!(map_humanoid_bone_index("mixamorig:LeftArm"), Some(7));
        assert_eq!(map_humanoid_bone_index("J_Bip_R_LowerLeg"), Some(19));
        assert_eq!(map_humanoid_bone_index("Foot.L"), Some(16));
        assert_eq!(map_humanoid_bone_index("Armature|Pelvis"), Some(0));

        let bvh = b"HIERARCHY
ROOT Hips
{
  OFFSET 0.0 90.0 0.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0.0 15.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Head
    {
      OFFSET 0.0 30.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site { OFFSET 0.0 10.0 0.0 }
    }
  }
  JOINT LeftUpLeg
  {
    OFFSET 10.0 -5.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftFoot
    {
      OFFSET 0.0 -85.0 0.0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site { OFFSET 0.0 0.0 10.0 }
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.033333
0 90 0 0 0 0 0 10 0 0 0 0 0 -15 0 0 0 0
0 95 0 0 0 0 0 20 0 0 5 0 0 -30 0 0 0 0
";
        let clips = retarget_bvh_bytes(bvh, "WalkTest", 0.92).expect("retarget bvh");
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].frames, 2);
        assert!(clips[0].rotations.contains_key(&0));
        assert!(clips[0].rotations.contains_key(&1));
        assert!(clips[0].rotations.contains_key(&5));
        assert!(clips[0].hips_offset[1][1] > 0.01);
    }

    #[test]
    fn test_unified_clip_npz_roundtrip_and_sampling() {
        let mut joints = BTreeMap::new();
        joints.insert(
            "Turret".to_string(),
            UnifiedJointTrack {
                r: (0..31)
                    .map(|i| {
                        let a = (i as f32 / 30.0) * 0.5;
                        [0.0, a.sin(), 0.0, a.cos()]
                    })
                    .collect(),
                t: Some((0..31).map(|i| [0.0, i as f32 * 0.01, 0.0]).collect()),
                s: Some((0..31).map(|i| [1.0 + i as f32 * 0.01, 1.0, 1.0]).collect()),
            },
        );
        let root: Vec<[f32; 3]> = (0..31).map(|i| [i as f32 * 0.05, 0.1, i as f32 * 0.1]).collect();
        let clip = UnifiedClip {
            id: "drive_fire".to_string(),
            name: "Drive & fire".to_string(),
            space: "local_delta".to_string(),
            fps: 30.0,
            stepped_fps: Some(10),
            play: "idle".to_string(),
            loop_clip: false,
            in_place: true,
            source: "plugin".to_string(),
            duration: 1.0,
            joints,
            root: Some(root),
            meta: json!({"motion_blocks": {"steps": [[{"do": "move"}]]}}),
        };
        let bytes = encode_unified_clip_npz(&clip).expect("encode unified npz");
        let loaded = load_unified_clip_npz_bytes(&bytes, "drive_fire").expect("decode unified npz");
        assert_eq!(loaded.name, "Drive & fire");
        assert_eq!(loaded.space, "local_delta");
        assert_eq!(loaded.stepped_fps, Some(10));
        assert_eq!(loaded.play, "idle");
        assert!(loaded.in_place);
        assert_eq!(loaded.meta["motion_blocks"]["steps"][0][0]["do"], "move");
        assert_eq!(loaded.joints["Turret"].r.len(), 31);
        assert!(loaded.joints["Turret"].t.is_some());
        assert!(loaded.joints["Turret"].s.is_some());

        let (times, sj, sroot, is_stepped) = sample_unified_clip(&loaded);
        assert!(is_stepped);
        assert_eq!(times.len(), 11);
        // in_place zeroes XZ delta relative to frame 0, idle blends tail back to rest
        let sr = sroot.expect("root");
        assert!(sr[sr.len() - 1][0].abs() < 1e-4);
        assert!(sj["Turret"].r.last().unwrap()[3] > 0.99);
        assert!((sj["Turret"].s.as_ref().unwrap().last().unwrap()[0] - 1.0).abs() < 1e-4);
    }
}
