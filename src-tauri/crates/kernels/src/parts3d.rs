//! Parts, pivots & motion for props and vehicles (Props mode P2 + P3).
//!
//! Pure-Rust and procedural:
//! 1. UV-seam vertex welding & connected-component segmentation (`MeshContext`)
//! 2. Surface sampling, spatial-hash contact areas & Prim's MST parent tree
//! 3. PCA OBB shape analysis (`PartGeo`), role/pivot/axis/name heuristics
//! 4. Interactive edits (`apply_updates`, `set_root`, `merge_parts`, `split_part`,
//!    `transform_doc`, `follow_mesh_edit`)
//! 5. Skinned / node-hierarchy / static GLB baking (`bake_prop_glb`) with all 7 procedural
//!    motion clips (`Idle`, `Drive`, `Turret_Sweep`, `Fire`, `Open`/`Close`, `Spin`, `Wave`)
//!    and `PARTS.txt` generation (Godot 4 & Unity C# snippets).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::glb_io::{read_glb_with_wiggle, write_glb_bytes, MeshData};
use super::glb_patch::GlbDoc;
use super::fsio::atomic_write_json;

pub const PARTS_FILE: &str = "parts.json";
pub const PARTS_VERSION: u32 = 1;
pub const RIG_PRESET: &str = "prop_parts";
pub const FPS: f64 = 30.0;

pub const ROLES: &[&str] = &[
    "root", "none", "wheel", "track", "turret", "barrel", "lid", "door", "rotor", "antenna",
    "generic",
];

pub fn role_label(role: &str) -> &'static str {
    match role {
        "root" => "Root (body)",
        "none" => "None (still)",
        "wheel" => "Wheel",
        "track" => "Track",
        "turret" => "Turret",
        "barrel" => "Barrel",
        "lid" => "Lid / Hatch",
        "door" => "Door",
        "rotor" => "Rotor / Fan",
        "antenna" => "Antenna / Flag",
        "generic" => "Generic",
        _ => "Generic",
    }
}

pub const AXIS_PRESETS: &[&str] = &[
    "yaw",
    "pitch",
    "roll",
    "spin_auto",
    "hinge_auto",
    "fixed",
    "custom",
];
pub const EXPORT_MODES: &[&str] = &["skinned", "nodes", "static"];

pub struct ClipMeta {
    pub id: &'static str,
    pub label: &'static str,
    pub names: &'static [&'static str],
    pub hint: &'static str,
}

pub const CLIPS: &[ClipMeta] = &[
    ClipMeta { id: "idle", label: "Idle", names: &["Idle"], hint: "Gentle bob on the root (+ toon squash), rotors turn" },
    ClipMeta { id: "drive", label: "Drive", names: &["Drive"], hint: "Wheels spin at their rpm, rotors turn, the body rocks" },
    ClipMeta { id: "turret_sweep", label: "Turret Sweep", names: &["Turret_Sweep"], hint: "Turrets yaw through their limits, barrels pitch" },
    ClipMeta { id: "fire", label: "Fire", names: &["Fire"], hint: "Barrel recoil, body kick (+ toon squash)" },
    ClipMeta { id: "open_close", label: "Open / Close", names: &["Open", "Close"], hint: "Lids and doors swing to their limit and back (two clips)" },
    ClipMeta { id: "spin", label: "Spin", names: &["Spin"], hint: "Pickup turntable: the whole prop spins and bobs" },
    ClipMeta { id: "wave", label: "Wave", names: &["Wave"], hint: "Antennas / flags sway (bend along their chain bones)" },
];

pub const CLIP_IDS: &[&str] = &[
    "idle",
    "drive",
    "turret_sweep",
    "fire",
    "open_close",
    "spin",
    "wave",
];

const UP: [f64; 3] = [0.0, 1.0, 0.0];
const FRONT: [f64; 3] = [0.0, 0.0, 1.0];

#[derive(Clone, Copy)]
pub struct RoleDefault {
    pub axis_preset: &'static str,
    pub min: f64,
    pub max: f64,
    pub rpm: f64,
    pub chain: u32,
}

pub fn role_default(role: &str) -> RoleDefault {
    match role {
        "root" => RoleDefault { axis_preset: "yaw", min: 0.0, max: 0.0, rpm: 30.0, chain: 1 },
        "wheel" => RoleDefault { axis_preset: "spin_auto", min: 0.0, max: 0.0, rpm: 90.0, chain: 1 },
        "track" => RoleDefault { axis_preset: "fixed", min: 0.0, max: 0.0, rpm: 0.0, chain: 1 },
        "turret" => RoleDefault { axis_preset: "yaw", min: -45.0, max: 45.0, rpm: 0.0, chain: 1 },
        "barrel" => RoleDefault { axis_preset: "pitch", min: -5.0, max: 15.0, rpm: 0.0, chain: 1 },
        "lid" => RoleDefault { axis_preset: "hinge_auto", min: 0.0, max: 105.0, rpm: 0.0, chain: 1 },
        "door" => RoleDefault { axis_preset: "hinge_auto", min: 0.0, max: 70.0, rpm: 0.0, chain: 1 },
        "rotor" => RoleDefault { axis_preset: "spin_auto", min: 0.0, max: 0.0, rpm: 240.0, chain: 1 },
        "antenna" => RoleDefault { axis_preset: "roll", min: -12.0, max: 12.0, rpm: 0.0, chain: 3 },
        "none" => RoleDefault { axis_preset: "fixed", min: 0.0, max: 0.0, rpm: 0.0, chain: 1 },
        _ => RoleDefault { axis_preset: "hinge_auto", min: -30.0, max: 30.0, rpm: 0.0, chain: 1 },
    }
}

// ======================================================================================
// Typed JSON document structs (1:1 schema with `parts.json`)
// ======================================================================================

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshSig {
    pub verts: usize,
    pub faces: usize,
    pub components: usize,
    pub bbox: [[f64; 3]; 2],
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PartLimits {
    #[serde(default)]
    pub min: f64,
    #[serde(default)]
    pub max: f64,
    #[serde(default)]
    pub rpm: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PartStats {
    #[serde(default)]
    pub faces: usize,
    #[serde(default)]
    pub verts: usize,
    #[serde(default)]
    pub components: usize,
    #[serde(default)]
    pub bbox: [[f64; 3]; 2],
    #[serde(default)]
    pub size: [f64; 3],
    #[serde(default)]
    pub extents: [f64; 3],
    #[serde(default)]
    pub long_axis: [f64; 3],
    #[serde(default)]
    pub thin_axis: [f64; 3],
    #[serde(default)]
    pub center: [f64; 3],
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PartAuto {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub pivot: [f64; 3],
    #[serde(default)]
    pub axis: [f64; 3],
    #[serde(default)]
    pub parent: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PartEntry {
    pub id: String,
    pub name: String,
    pub role: String,
    pub parent: Option<String>,
    pub pivot: [f64; 3],
    pub axis: [f64; 3],
    #[serde(default = "default_custom_str")]
    pub axis_preset: String,
    #[serde(default)]
    pub limits: PartLimits,
    #[serde(default = "default_chain")]
    pub chain: u32,
    #[serde(default)]
    pub anchors: Vec<[f64; 3]>,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub custom: BTreeMap<String, bool>,
    #[serde(default)]
    pub stats: PartStats,
    #[serde(default)]
    pub auto: PartAuto,
}

fn default_custom_str() -> String {
    "custom".to_string()
}
fn default_chain() -> u32 {
    1
}
fn default_true() -> bool {
    true
}
fn default_skinned() -> String {
    "skinned".to_string()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PartsDoc {
    #[serde(default = "default_version")]
    pub version: u32,
    pub mesh_sig: MeshSig,
    #[serde(default)]
    pub parts: Vec<PartEntry>,
    #[serde(default)]
    pub root: String,
    #[serde(default)]
    pub clips: Vec<String>,
    #[serde(default = "default_true")]
    pub toon: bool,
    #[serde(default = "default_skinned")]
    pub export_mode: String,
    #[serde(default)]
    pub band: f64,
    #[serde(default = "default_true")]
    pub guess_roles: bool,
}

fn default_version() -> u32 {
    PARTS_VERSION
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct PartLimitsPatch {
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub rpm: Option<f64>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct PartUpdate {
    pub id: String,
    pub name: Option<String>,
    pub role: Option<String>,
    /// Distinguishes omitted `parent` (`None`) vs explicit `"parent": null` (`Some(None)`) vs `"parent": "p0"` (`Some(Some("p0"))`).
    #[serde(default, deserialize_with = "deserialize_opt_opt")]
    pub parent: Option<Option<String>>,
    pub pivot: Option<[f64; 3]>,
    #[serde(default)]
    pub pivot_auto: bool,
    pub axis: Option<[f64; 3]>,
    pub axis_preset: Option<String>,
    pub limits: Option<PartLimitsPatch>,
    pub chain: Option<i32>,
    #[serde(default)]
    pub reset: bool,
}

fn deserialize_opt_opt<'de, D>(de: D) -> Result<Option<Option<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Some(Option::<String>::deserialize(de)?))
}

// ======================================================================================
// Small 3D math helpers (f64)
// ======================================================================================

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}
fn unit(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let n = norm3(v);
    if !n.is_finite() || n < 1e-12 {
        fallback
    } else {
        [v[0] / n, v[1] / n, v[2] / n]
    }
}

fn mat3_id() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}
fn mat3_t(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}
fn mat3_mul_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot3(m[0], v), dot3(m[1], v), dot3(m[2], v)]
}
fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let bt = mat3_t(b);
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = dot3(a[r], bt[c]);
        }
    }
    out
}
fn mat3_det(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}
pub fn mat3_close_id(m: [[f64; 3]; 3], tol: f64) -> bool {
    let id = mat3_id();
    for r in 0..3 {
        for c in 0..3 {
            if (m[r][c] - id[r][c]).abs() > tol {
                return false;
            }
        }
    }
    true
}

pub fn round_n(v: f64, nd: i32) -> f64 {
    let f = 10.0f64.powi(nd);
    (v * f).round() / f
}
pub fn round3(v: [f64; 3], nd: i32) -> [f64; 3] {
    [round_n(v[0], nd), round_n(v[1], nd), round_n(v[2], nd)]
}

fn snap_axis(v: [f64; 3], tol_deg: f64) -> ([f64; 3], bool) {
    let u = unit(v, UP);
    let mut k = 0usize;
    if u[1].abs() > u[k].abs() {
        k = 1;
    }
    if u[2].abs() > u[k].abs() {
        k = 2;
    }
    if u[k].abs() >= tol_deg.to_radians().cos() {
        let mut out = [0.0; 3];
        out[k] = if u[k] > 0.0 { 1.0 } else { -1.0 };
        (out, true)
    } else {
        (u, false)
    }
}

fn nearest_world_axis(v: [f64; 3]) -> [f64; 3] {
    let u = unit(v, UP);
    let mut k = 0usize;
    if u[1].abs() > u[k].abs() {
        k = 1;
    }
    if u[2].abs() > u[k].abs() {
        k = 2;
    }
    let mut out = [0.0; 3];
    out[k] = if u[k] >= 0.0 { 1.0 } else { -1.0 };
    out
}

fn rot_axis_angle(axis: [f64; 3], ang: f64) -> [[f64; 3]; 3] {
    let [x, y, z] = unit(axis, UP);
    let (c, s) = (ang.cos(), ang.sin());
    let cc = 1.0 - c;
    [
        [c + x * x * cc, x * y * cc - z * s, x * z * cc + y * s],
        [y * x * cc + z * s, c + y * y * cc, y * z * cc - x * s],
        [z * x * cc - y * s, z * y * cc + x * s, c + z * z * cc],
    ]
}

fn rot_between(u: [f64; 3], v: [f64; 3]) -> [[f64; 3]; 3] {
    let u = unit(u, UP);
    let v = unit(v, UP);
    let c = dot3(u, v).clamp(-1.0, 1.0);
    if c > 1.0 - 1e-12 {
        return mat3_id();
    }
    if c < -1.0 + 1e-12 {
        let mut perp = cross3(u, [1.0, 0.0, 0.0]);
        if norm3(perp) < 1e-6 {
            perp = cross3(u, [0.0, 1.0, 0.0]);
        }
        return rot_axis_angle(perp, PI);
    }
    rot_axis_angle(cross3(u, v), c.acos())
}

fn quat_from_matrix(m: [[f64; 3]; 3]) -> [f64; 4] {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let (x, y, z, w) = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        (
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
            0.25 * s,
        )
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        (
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[2][1] - m[1][2]) / s,
        )
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        (
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
            (m[0][2] - m[2][0]) / s,
        )
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        (
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
            (m[1][0] - m[0][1]) / s,
        )
    };
    let len = (x * x + y * y + z * z + w * w).sqrt().max(1e-12);
    let mut q = [x / len, y / len, z / len, w / len];
    if q[3] < 0.0 {
        q = [-q[0], -q[1], -q[2], -q[3]];
    }
    q
}

fn quat_axis_angle(axis: [f64; 3], ang: f64) -> [f64; 4] {
    let a = unit(axis, UP);
    let s = (0.5 * ang).sin();
    [a[0] * s, a[1] * s, a[2] * s, (0.5 * ang).cos()]
}

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

fn quat_continuous(qs: &mut [[f64; 4]]) {
    for i in 1..qs.len() {
        let d = qs[i - 1][0] * qs[i][0]
            + qs[i - 1][1] * qs[i][1]
            + qs[i - 1][2] * qs[i][2]
            + qs[i - 1][3] * qs[i][3];
        if d < 0.0 {
            qs[i] = [-qs[i][0], -qs[i][1], -qs[i][2], -qs[i][3]];
        }
    }
}

fn smoothstep(x: f64) -> f64 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 3x3 symmetric Jacobi eigensolver -> `(eigenvalues_desc, eigenvectors_as_rows)`.
pub fn jacobi_eigen_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = mat3_id();
    for _ in 0..32 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            p = 0;
            q = 2;
            max_off = a[0][2].abs();
        }
        if a[1][2].abs() > max_off {
            p = 1;
            q = 2;
            max_off = a[1][2].abs();
        }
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
        let r = 3 - p - q;
        let arp = a[r][p];
        let arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];

        for i in 0..3 {
            let vip = v[i][p];
            let viq = v[i][q];
            v[i][p] = c * vip - s * viq;
            v[i][q] = s * vip + c * viq;
        }
    }
    let vals = [a[0][0], a[1][1], a[2][2]];
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| vals[j].total_cmp(&vals[i]));
    let sorted_vals = [vals[order[0]], vals[order[1]], vals[order[2]]];
    let mut rows = [[0.0; 3]; 3];
    for r in 0..3 {
        let col = order[r];
        rows[r] = unit([v[0][col], v[1][col], v[2][col]], [0.0, 1.0, 0.0]);
    }
    rows[2] = unit(cross3(rows[0], rows[1]), rows[2]);
    (sorted_vals, rows)
}

/// Kabsch 4x4 rigid rotation+translation mapping points `a` onto `b`.
pub fn kabsch_rigid_fit(a: &[[f64; 3]], b: &[[f64; 3]]) -> [[f64; 4]; 4] {
    let n = a.len().min(b.len());
    if n == 0 {
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
    }
    let mut ca = [0.0; 3];
    let mut cb = [0.0; 3];
    for i in 0..n {
        for k in 0..3 {
            ca[k] += a[i][k];
            cb[k] += b[i][k];
        }
    }
    let inv_n = 1.0 / n as f64;
    for k in 0..3 {
        ca[k] *= inv_n;
        cb[k] *= inv_n;
    }
    // H = sum (a_i - ca) (b_i - cb)^T  (3x3); we want R minimizing ||R (a_i - ca) - (b_i - cb)||
    // Optimal R = V U^T where H = U S V^T, i.e. polar factor of H^T.
    let mut h = [[0.0f64; 3]; 3];
    for i in 0..n {
        let pa = sub3(a[i], ca);
        let pb = sub3(b[i], cb);
        for r in 0..3 {
            for c in 0..3 {
                h[r][c] += pa[r] * pb[c];
            }
        }
    }
    // Compute V from H^T H = V S^2 V^T, and U = H V S^-1
    let ht = mat3_t(h);
    let hth = mat3_mul(ht, h);
    let (evals, v_rows) = jacobi_eigen_3x3(hth);
    // Columns of V are v_rows[0..3]
    let mut u_cols = [[0.0f64; 3]; 3];
    for k in 0..3 {
        let s = evals[k].max(0.0).sqrt();
        if s > 1e-10 {
            let hv = mat3_mul_vec(h, v_rows[k]);
            u_cols[k] = [hv[0] / s, hv[1] / s, hv[2] / s];
        } else if k == 2 {
            u_cols[2] = unit(cross3(u_cols[0], u_cols[1]), [0.0, 0.0, 1.0]);
        } else {
            u_cols[k] = v_rows[k];
        }
    }
    // Build V (columns = v_rows[k]) and U (columns = u_cols[k])
    let mut v_mat = [[0.0; 3]; 3];
    let mut u_mat = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            v_mat[r][c] = v_rows[c][r];
            u_mat[r][c] = u_cols[c][r];
        }
    }
    let mut r_mat = mat3_mul(v_mat, mat3_t(u_mat));
    if mat3_det(r_mat) < 0.0 {
        for r in 0..3 {
            v_mat[r][2] = -v_mat[r][2];
        }
        r_mat = mat3_mul(v_mat, mat3_t(u_mat));
    }
    let rca = mat3_mul_vec(r_mat, ca);
    let t = sub3(cb, rca);
    [
        [r_mat[0][0], r_mat[0][1], r_mat[0][2], t[0]],
        [r_mat[1][0], r_mat[1][1], r_mat[1][2], t[1]],
        [r_mat[2][0], r_mat[2][1], r_mat[2][2], t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

pub fn sanitize_name(name: &str, fallback: &str) -> String {
    let mut out = String::new();
    let mut last_us = true;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
            last_us = false;
        } else if !last_us {
            out.push('_');
            last_us = true;
        }
    }
    let mut s = out.trim_matches('_').to_string();
    if s.is_empty() {
        s = fallback.to_string();
    }
    if s.as_bytes().first().map(|b| b.is_ascii_digit()).unwrap_or(false) {
        s = format!("{}_{}", fallback, s);
    }
    s.chars().take(48).collect()
}

fn camel(name: &str) -> String {
    let mut out = String::new();
    let mut cap = true;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            if cap {
                out.push(ch.to_ascii_uppercase());
                cap = false;
            } else {
                out.push(ch);
            }
        } else {
            cap = true;
        }
    }
    out.chars().take(32).collect()
}

fn unique_names(names: &[String]) -> Vec<String> {
    let mut used: HashSet<String> = HashSet::new();
    used.insert("root".to_string());
    let mut out = Vec::with_capacity(names.len());
    for n in names {
        let base = sanitize_name(n, "Part");
        let mut cand = base.clone();
        let mut k = 2usize;
        while used.contains(&cand.to_ascii_lowercase()) {
            cand = format!("{}_{}", base, k);
            k += 1;
        }
        used.insert(cand.to_ascii_lowercase());
        out.push(cand);
    }
    out
}

// ======================================================================================
// MeshContext: weld, components, deterministic surface sampling, spatial-hash contacts
// ======================================================================================

struct Rng64(u64);
impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

pub struct MeshContext {
    pub mesh: MeshData,
    wiggle: Vec<[f32; 3]>,
    pub verts: Vec<[f64; 3]>,
    pub faces: Vec<[usize; 3]>,
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    pub size: [f64; 3],
    pub diag: f64,
    pub height: f64,
    pub ground_y: f64,
    pub band: f64,
    pub tiny_frac: f64,
    pub vmap: Vec<usize>,
    pub wverts: Vec<[f64; 3]>,
    pub wfaces: Vec<[usize; 3]>,
    pub wvcomp: Vec<i32>,
    pub fcomp: Vec<usize>,
    pub ncomp: usize,
    pub farea: Vec<f64>,
    pub fcent: Vec<[f64; 3]>,
    pub total_area: f64,
    pub comp_faces: Vec<Vec<usize>>,
    pub comp_verts: Vec<Vec<usize>>,
    pub comp_area: Vec<f64>,
    pub comp_lo: Vec<[f64; 3]>,
    pub comp_hi: Vec<[f64; 3]>,
    pub comp_diag: Vec<f64>,
    pub comp_cent: Vec<[f64; 3]>,
    pub x_pts: Vec<[f64; 3]>,
    pub x_comp: Vec<usize>,
    pub x_is_area: Vec<bool>,
    pub comp_sample_area: Vec<f64>,
    pub comp_x_idx: Vec<Vec<usize>>,
    /// Ordered by component pair, so everything summed or collected over it comes out the same
    /// on every run.
    pub contact: BTreeMap<(usize, usize), Vec<usize>>,
}

impl MeshContext {
    pub fn from_glb_bytes(glb_bytes: &[u8], band_frac: f64, tiny_frac: f64) -> Result<Self, String> {
        let mut wiggle = Vec::new();
        let mesh = read_glb_with_wiggle(glb_bytes, Some(&mut wiggle))?;
        let mut ctx = Self::from_mesh(mesh, band_frac, tiny_frac)?;
        ctx.wiggle = wiggle;
        Ok(ctx)
    }

    pub fn from_mesh(mesh: MeshData, band_frac: f64, tiny_frac: f64) -> Result<Self, String> {
        let verts: Vec<[f64; 3]> = mesh
            .positions
            .iter()
            .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
            .collect();
        let faces: Vec<[usize; 3]> = mesh
            .indices
            .chunks_exact(3)
            .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
            .filter(|f| f[0] < verts.len() && f[1] < verts.len() && f[2] < verts.len())
            .collect();
        if faces.is_empty() {
            return Err("The mesh has no triangles.".into());
        }

        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for f in &faces {
            for &vi in f {
                for k in 0..3 {
                    lo[k] = lo[k].min(verts[vi][k]);
                    hi[k] = hi[k].max(verts[vi][k]);
                }
            }
        }
        let size = sub3(hi, lo);
        let diag = {
            let d = norm3(size);
            if d > 1e-12 { d } else { 1.0 }
        };
        let height = if size[1] > 1e-12 { size[1] } else { diag };
        let ground_y = lo[1];
        let band = (band_frac * diag).max(1e-6);

        // Weld UV/normal seam duplicates
        let tol = (diag * 1e-5).max(1e-9);
        let mut qmap: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(verts.len());
        let mut wverts: Vec<[f64; 3]> = Vec::new();
        let mut vmap = vec![0usize; verts.len()];
        for (i, &p) in verts.iter().enumerate() {
            let key = (
                (p[0] / tol).round() as i64,
                (p[1] / tol).round() as i64,
                (p[2] / tol).round() as i64,
            );
            let wi = *qmap.entry(key).or_insert_with(|| {
                let idx = wverts.len();
                wverts.push(p);
                idx
            });
            vmap[i] = wi;
        }
        let wfaces: Vec<[usize; 3]> = faces
            .iter()
            .map(|f| [vmap[f[0]], vmap[f[1]], vmap[f[2]]])
            .collect();

        // Union-Find connected components on welded verts
        let nw = wverts.len();
        let mut uf: Vec<usize> = (0..nw).collect();
        fn uf_find(uf: &mut [usize], mut x: usize) -> usize {
            while uf[x] != x {
                uf[x] = uf[uf[x]];
                x = uf[x];
            }
            x
        }
        let mut used_w = vec![false; nw];
        for f in &wfaces {
            used_w[f[0]] = true;
            used_w[f[1]] = true;
            used_w[f[2]] = true;
            let r0 = uf_find(&mut uf, f[0]);
            let r1 = uf_find(&mut uf, f[1]);
            let r2 = uf_find(&mut uf, f[2]);
            uf[r1] = r0;
            uf[r2] = r0;
        }
        let mut root_to_comp: HashMap<usize, usize> = HashMap::new();
        let mut wvcomp = vec![-1i32; nw];
        for i in 0..nw {
            if !used_w[i] {
                continue;
            }
            let r = uf_find(&mut uf, i);
            let next_id = root_to_comp.len();
            let c = *root_to_comp.entry(r).or_insert(next_id);
            wvcomp[i] = c as i32;
        }
        let ncomp = root_to_comp.len();
        let fcomp: Vec<usize> = wfaces.iter().map(|f| wvcomp[f[0]].max(0) as usize).collect();

        let mut farea = Vec::with_capacity(wfaces.len());
        let mut fcent = Vec::with_capacity(wfaces.len());
        let mut total_area = 0.0f64;
        for f in &wfaces {
            let a = wverts[f[0]];
            let b = wverts[f[1]];
            let c = wverts[f[2]];
            let ar = 0.5 * norm3(cross3(sub3(b, a), sub3(c, a)));
            farea.push(ar);
            fcent.push([
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ]);
            total_area += ar;
        }
        if total_area <= 1e-18 {
            total_area = 1.0;
        }

        let mut comp_faces = vec![Vec::new(); ncomp];
        for (fi, &c) in fcomp.iter().enumerate() {
            comp_faces[c].push(fi);
        }
        let mut comp_verts = vec![Vec::new(); ncomp];
        for (vi, &c) in wvcomp.iter().enumerate() {
            if c >= 0 {
                comp_verts[c as usize].push(vi);
            }
        }
        let mut comp_area = vec![0.0; ncomp];
        let mut comp_lo = vec![[f64::INFINITY; 3]; ncomp];
        let mut comp_hi = vec![[f64::NEG_INFINITY; 3]; ncomp];
        let mut comp_diag = vec![0.0; ncomp];
        let mut comp_cent = vec![[0.0; 3]; ncomp];
        for c in 0..ncomp {
            for &vi in &comp_verts[c] {
                for k in 0..3 {
                    comp_lo[c][k] = comp_lo[c][k].min(wverts[vi][k]);
                    comp_hi[c][k] = comp_hi[c][k].max(wverts[vi][k]);
                }
            }
            comp_diag[c] = norm3(sub3(comp_hi[c], comp_lo[c]));
            let mut sum_a = 0.0;
            let mut sum_c = [0.0; 3];
            for &fi in &comp_faces[c] {
                let a = farea[fi];
                sum_a += a;
                for k in 0..3 {
                    sum_c[k] += fcent[fi][k] * a;
                }
            }
            comp_area[c] = sum_a;
            if sum_a > 1e-18 {
                comp_cent[c] = mul3(sum_c, 1.0 / sum_a);
            } else if !comp_verts[c].is_empty() {
                let mut m = [0.0; 3];
                for &vi in &comp_verts[c] {
                    m = add3(m, wverts[vi]);
                }
                comp_cent[c] = mul3(m, 1.0 / comp_verts[c].len() as f64);
            }
        }

        // Deterministic area-weighted surface sampling
        let spacing = 0.5 * band;
        let n_target = ((total_area / (spacing * spacing)) as usize).clamp(4000, 30000);
        let mut rng = Rng64(123456789);
        let mut cdf = Vec::with_capacity(wfaces.len());
        let mut acc = 0.0;
        for &a in &farea {
            acc += a / total_area;
            cdf.push(acc);
        }
        let mut x_pts = Vec::with_capacity(n_target + nw + wfaces.len());
        let mut x_comp = Vec::with_capacity(n_target + nw + wfaces.len());
        let mut x_is_area = Vec::with_capacity(n_target + nw + wfaces.len());
        let mut n_per = vec![0usize; ncomp];
        for _ in 0..n_target {
            let u = rng.next_f64();
            let fi = cdf
                .partition_point(|&c| c < u)
                .min(wfaces.len() - 1);
            let r1 = rng.next_f64().sqrt();
            let r2 = rng.next_f64();
            let f = wfaces[fi];
            let (p0, p1, p2) = (wverts[f[0]], wverts[f[1]], wverts[f[2]]);
            let w0 = 1.0 - r1;
            let w1 = r1 * (1.0 - r2);
            let w2 = r1 * r2;
            let pt = [
                w0 * p0[0] + w1 * p1[0] + w2 * p2[0],
                w0 * p0[1] + w1 * p1[1] + w2 * p2[1],
                w0 * p0[2] + w1 * p1[2] + w2 * p2[2],
            ];
            let c = fcomp[fi];
            x_pts.push(pt);
            x_comp.push(c);
            x_is_area.push(true);
            n_per[c] += 1;
        }
        for (vi, &c) in wvcomp.iter().enumerate() {
            if c >= 0 {
                x_pts.push(wverts[vi]);
                x_comp.push(c as usize);
                x_is_area.push(false);
            }
        }
        for (fi, &fc) in fcent.iter().enumerate() {
            x_pts.push(fc);
            x_comp.push(fcomp[fi]);
            x_is_area.push(false);
        }
        let comp_sample_area: Vec<f64> = (0..ncomp)
            .map(|c| {
                if n_per[c] > 0 {
                    comp_area[c] / n_per[c] as f64
                } else {
                    0.0
                }
            })
            .collect();
        let mut comp_x_idx = vec![Vec::new(); ncomp];
        for (xi, &c) in x_comp.iter().enumerate() {
            comp_x_idx[c].push(xi);
        }

        // Spatial hash grid for component contacts within `band`
        let mut contact: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        if ncomp > 1 {
            let inv_b = 1.0 / band;
            let mut grid: HashMap<(i32, i32, i32), Vec<(usize, usize)>> = HashMap::new();
            for (xi, &pt) in x_pts.iter().enumerate() {
                let cell = (
                    (pt[0] * inv_b).floor() as i32,
                    (pt[1] * inv_b).floor() as i32,
                    (pt[2] * inv_b).floor() as i32,
                );
                grid.entry(cell).or_default().push((x_comp[xi], xi));
            }
            let b2 = band * band;
            for a in 0..ncomp {
                for b in (a + 1)..ncomp {
                    if comp_lo[a][0] - band > comp_hi[b][0]
                        || comp_lo[b][0] - band > comp_hi[a][0]
                        || comp_lo[a][1] - band > comp_hi[b][1]
                        || comp_lo[b][1] - band > comp_hi[a][1]
                        || comp_lo[a][2] - band > comp_hi[b][2]
                        || comp_lo[b][2] - band > comp_hi[a][2]
                    {
                        continue;
                    }
                    let mut na = Vec::new();
                    for &xi in &comp_x_idx[a] {
                        let p = x_pts[xi];
                        let cx = (p[0] * inv_b).floor() as i32;
                        let cy = (p[1] * inv_b).floor() as i32;
                        let cz = (p[2] * inv_b).floor() as i32;
                        let mut hit = false;
                        'search_a: for dx in -1..=1 {
                            for dy in -1..=1 {
                                for dz in -1..=1 {
                                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                                        for &(bc, bi) in bucket {
                                            if bc == b {
                                                let d = sub3(p, x_pts[bi]);
                                                if dot3(d, d) <= b2 {
                                                    hit = true;
                                                    break 'search_a;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if hit {
                            na.push(xi);
                        }
                    }
                    let mut nb = Vec::new();
                    for &xi in &comp_x_idx[b] {
                        let p = x_pts[xi];
                        let cx = (p[0] * inv_b).floor() as i32;
                        let cy = (p[1] * inv_b).floor() as i32;
                        let cz = (p[2] * inv_b).floor() as i32;
                        let mut hit = false;
                        'search_b: for dx in -1..=1 {
                            for dy in -1..=1 {
                                for dz in -1..=1 {
                                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                                        for &(ac, ai) in bucket {
                                            if ac == a {
                                                let d = sub3(p, x_pts[ai]);
                                                if dot3(d, d) <= b2 {
                                                    hit = true;
                                                    break 'search_b;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if hit {
                            nb.push(xi);
                        }
                    }
                    if !na.is_empty() || !nb.is_empty() {
                        contact.insert((a, b), na);
                        contact.insert((b, a), nb);
                    }
                }
            }
        }

        Ok(Self {
            mesh,
            wiggle: Vec::new(),
            verts,
            faces,
            lo,
            hi,
            size,
            diag,
            height,
            ground_y,
            band,
            tiny_frac,
            vmap,
            wverts,
            wfaces,
            wvcomp,
            fcomp,
            ncomp,
            farea,
            fcent,
            total_area,
            comp_faces,
            comp_verts,
            comp_area,
            comp_lo,
            comp_hi,
            comp_diag,
            comp_cent,
            x_pts,
            x_comp,
            x_is_area,
            comp_sample_area,
            comp_x_idx,
            contact,
        })
    }

    pub fn contact_area(&self, a: usize, b: usize) -> f64 {
        let Some(idx) = self.contact.get(&(a, b)) else {
            return 0.0;
        };
        let cnt = idx.iter().filter(|&&i| self.x_is_area[i]).count();
        cnt as f64 * self.comp_sample_area[a]
    }

    pub fn comp_gap(&self, a: usize, b: usize) -> f64 {
        if self
            .contact
            .get(&(a, b))
            .map(|v| !v.is_empty())
            .unwrap_or(false)
        {
            return 0.0;
        }
        // Sampled min distance over component vertices (fast & accurate)
        let va = &self.comp_verts[a];
        let vb = &self.comp_verts[b];
        let step_a = (va.len() / 256).max(1);
        let step_b = (vb.len() / 256).max(1);
        let mut best2 = f64::INFINITY;
        for &ia in va.iter().step_by(step_a) {
            let pa = self.wverts[ia];
            for &ib in vb.iter().step_by(step_b) {
                let d = sub3(pa, self.wverts[ib]);
                let d2 = dot3(d, d);
                if d2 < best2 {
                    best2 = d2;
                }
            }
        }
        best2.sqrt()
    }

    fn nearest_comp(&self, c: usize, candidates: &[usize]) -> usize {
        let box_gap = |b: usize| -> f64 {
            let mut g = [0.0; 3];
            for k in 0..3 {
                g[k] = (self.comp_lo[b][k] - self.comp_hi[c][k])
                    .max(self.comp_lo[c][k] - self.comp_hi[b][k])
                    .max(0.0);
            }
            norm3(g)
        };
        let mut order = candidates.to_vec();
        order.sort_by(|&a, &b| box_gap(a).total_cmp(&box_gap(b)));
        let mut best = order[0];
        let mut best_d = f64::INFINITY;
        for b in order {
            if box_gap(b) > best_d {
                break;
            }
            let d = self.comp_gap(c, b);
            if d < best_d {
                best_d = d;
                best = b;
            }
        }
        best
    }

    pub fn auto_groups(&self) -> Vec<Vec<usize>> {
        if self.ncomp == 0 {
            return Vec::new();
        }
        let mut tiny: Vec<bool> = (0..self.ncomp)
            .map(|c| self.comp_diag[c] < self.tiny_frac * self.diag)
            .collect();
        if tiny.iter().all(|&t| t) {
            let biggest = (0..self.ncomp)
                .max_by(|&a, &b| self.comp_area[a].total_cmp(&self.comp_area[b]))
                .unwrap_or(0);
            tiny[biggest] = false;
        }
        let big: Vec<usize> = (0..self.ncomp).filter(|&c| !tiny[c]).collect();
        let mut host: Vec<usize> = (0..self.ncomp).collect();
        let mut smalls: Vec<usize> = (0..self.ncomp).filter(|&c| tiny[c]).collect();
        smalls.sort_by(|&a, &b| self.comp_diag[b].total_cmp(&self.comp_diag[a]));
        for c in smalls {
            let mut best = None;
            let mut best_area = 0.0;
            for &b in &big {
                let ar = self.contact_area(c, b) + self.contact_area(b, c);
                if ar > best_area {
                    best_area = ar;
                    best = Some(b);
                }
            }
            host[c] = best.unwrap_or_else(|| self.nearest_comp(c, &big));
        }
        // keyed by host component, so groups of equal area keep detection order
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for c in 0..self.ncomp {
            groups.entry(host[c]).or_default().push(c);
        }
        let mut out: Vec<Vec<usize>> = groups.into_values().collect();
        for g in &mut out {
            g.sort_unstable();
        }
        out.sort_by(|a, b| {
            let aa: f64 = a.iter().map(|&c| self.comp_area[c]).sum();
            let ab: f64 = b.iter().map(|&c| self.comp_area[c]).sum();
            ab.total_cmp(&aa)
        });
        out
    }

    pub fn groups_from_anchors(&self, parts: &[PartEntry]) -> Option<Vec<Vec<usize>>> {
        let mut anchors: Vec<([f64; 3], usize)> = Vec::new();
        for (i, p) in parts.iter().enumerate() {
            for &a in &p.anchors {
                anchors.push((a, i));
            }
        }
        if anchors.is_empty() {
            return None;
        }
        let mut groups = vec![Vec::new(); parts.len()];
        for c in 0..self.ncomp {
            let cent = self.comp_cent[c];
            let mut best_owner = 0usize;
            let mut best_d2 = f64::INFINITY;
            for &(anc, owner) in &anchors {
                let d = sub3(cent, anc);
                let d2 = dot3(d, d);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_owner = owner;
                }
            }
            groups[best_owner].push(c);
        }
        Some(groups)
    }

    pub fn signature(&self) -> MeshSig {
        MeshSig {
            verts: self.wverts.len(),
            faces: self.wfaces.len(),
            components: self.ncomp,
            bbox: [round3(self.lo, 4), round3(self.hi, 4)],
        }
    }
}

// ======================================================================================
// PartGeo: PCA OBB & roundness
// ======================================================================================

struct PartGeo {
    comps: Vec<usize>,
    faces: Vec<usize>,
    wverts: Vec<usize>,
    lo: [f64; 3],
    hi: [f64; 3],
    size: [f64; 3],
    center: [f64; 3],
    samples: Vec<[f64; 3]>,
    mean: [f64; 3],
    axes: [[f64; 3]; 3],
    ext: [f64; 3],
    obb_center: [f64; 3],
    pmin: [f64; 3],
    pmax: [f64; 3],
    volume: f64,
    plan_area: f64,
}

impl PartGeo {
    fn new(ctx: &MeshContext, comps: &[usize]) -> Self {
        let mut faces = Vec::new();
        let mut wverts = Vec::new();
        for &c in comps {
            faces.extend_from_slice(&ctx.comp_faces[c]);
            wverts.extend_from_slice(&ctx.comp_verts[c]);
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &vi in &wverts {
            let p = ctx.wverts[vi];
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        if wverts.is_empty() {
            lo = [0.0; 3];
            hi = [0.0; 3];
        }
        let size = sub3(hi, lo);
        let center = mul3(add3(lo, hi), 0.5);

        let mut area_pts = Vec::new();
        let mut all_pts = Vec::new();
        for &c in comps {
            for &xi in &ctx.comp_x_idx[c] {
                let p = ctx.x_pts[xi];
                all_pts.push(p);
                if ctx.x_is_area[xi] {
                    area_pts.push(p);
                }
            }
        }
        let samples = if area_pts.len() >= 8 { area_pts } else { all_pts };
        let mut mean = [0.0; 3];
        if !samples.is_empty() {
            for &p in &samples {
                mean = add3(mean, p);
            }
            mean = mul3(mean, 1.0 / samples.len() as f64);
        }
        let axes = if samples.len() > 3 {
            let mut cov = [[0.0; 3]; 3];
            for &p in &samples {
                let d = sub3(p, mean);
                for r in 0..3 {
                    for c in 0..3 {
                        cov[r][c] += d[r] * d[c];
                    }
                }
            }
            let inv = 1.0 / (samples.len() - 1) as f64;
            for r in 0..3 {
                for c in 0..3 {
                    cov[r][c] *= inv;
                }
            }
            jacobi_eigen_3x3(cov).1
        } else {
            mat3_id()
        };

        let mut pmin = [f64::INFINITY; 3];
        let mut pmax = [f64::NEG_INFINITY; 3];
        for &vi in &wverts {
            let d = sub3(ctx.wverts[vi], mean);
            for k in 0..3 {
                let pr = dot3(d, axes[k]);
                pmin[k] = pmin[k].min(pr);
                pmax[k] = pmax[k].max(pr);
            }
        }
        if wverts.is_empty() {
            pmin = [0.0; 3];
            pmax = [0.0; 3];
        }
        let ext = sub3(pmax, pmin);
        let mid = mul3(add3(pmin, pmax), 0.5);
        let obb_center = add3(
            mean,
            add3(
                mul3(axes[0], mid[0]),
                add3(mul3(axes[1], mid[1]), mul3(axes[2], mid[2])),
            ),
        );
        let volume = ext[0].max(1e-6) * ext[1].max(1e-6) * ext[2].max(1e-6);
        let plan_area = size[0].max(1e-6) * size[2].max(1e-6);

        Self {
            comps: comps.to_vec(),
            faces,
            wverts,
            lo,
            hi,
            size,
            center,
            samples,
            mean,
            axes,
            ext,
            obb_center,
            pmin,
            pmax,
            volume,
            plan_area,
        }
    }

    fn sorted_extents(&self) -> ([f64; 3], [[f64; 3]; 3]) {
        let mut ord = [0usize, 1, 2];
        ord.sort_by(|&a, &b| self.ext[b].total_cmp(&self.ext[a]));
        (
            [self.ext[ord[0]], self.ext[ord[1]], self.ext[ord[2]]],
            [self.axes[ord[0]], self.axes[ord[1]], self.axes[ord[2]]],
        )
    }

    fn roundness(&self) -> f64 {
        let (_, [b1, b2, _]) = self.sorted_extents();
        let mut rmax = [0.0f64; 16];
        for &p in &self.samples {
            let v = sub3(p, self.obb_center);
            let u = dot3(v, b1);
            let w = dot3(v, b2);
            let r = u.hypot(w);
            let ang = (w.atan2(u) + PI) / (2.0 * PI) * 16.0;
            let bin = (ang.floor() as isize).clamp(0, 15) as usize;
            if r > rmax[bin] {
                rmax[bin] = r;
            }
        }
        let filled: Vec<f64> = rmax.iter().copied().filter(|&r| r > 1e-9).collect();
        if filled.len() < 12 {
            return 0.0;
        }
        let mn = filled.iter().copied().fold(f64::INFINITY, f64::min);
        let mx = filled.iter().copied().fold(0.0f64, f64::max);
        mn / mx.max(1e-12)
    }
}

struct ContactInfo {
    center: [f64; 3],
    lo: [f64; 3],
    hi: [f64; 3],
    dirs: [[f64; 3]; 3],
    sd: [f64; 3],
    line: bool,
}

fn contact_info(pts: Option<&Vec<[f64; 3]>>) -> Option<ContactInfo> {
    let pts = pts?;
    if pts.len() < 3 {
        return None;
    }
    let mut center = [0.0; 3];
    for &p in pts {
        center = add3(center, p);
    }
    center = mul3(center, 1.0 / pts.len() as f64);

    let mut lo = [0.0; 3];
    let mut hi = [0.0; 3];
    for k in 0..3 {
        let mut vals: Vec<f64> = pts.iter().map(|p| p[k]).collect();
        vals.sort_by(|a, b| a.total_cmp(b));
        let i0 = ((0.005 * (vals.len() - 1) as f64).round() as usize).min(vals.len() - 1);
        let i1 = ((0.995 * (vals.len() - 1) as f64).round() as usize).min(vals.len() - 1);
        lo[k] = vals[i0];
        hi[k] = vals[i1];
    }

    let mut cov = [[0.0; 3]; 3];
    for &p in pts {
        let d = sub3(p, center);
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += d[r] * d[c];
            }
        }
    }
    let inv = 1.0 / (pts.len() - 1) as f64;
    for r in 0..3 {
        for c in 0..3 {
            cov[r][c] *= inv;
        }
    }
    let (w, dirs) = jacobi_eigen_3x3(cov);
    let w0 = w[0].max(0.0);
    let w1 = w[1].max(0.0);
    let w2 = w[2].max(0.0);
    let line = w0 > 0.0 && (w1 / w0.max(1e-18)).sqrt() < 0.18;
    Some(ContactInfo {
        center,
        lo,
        hi,
        dirs,
        sd: [w0.sqrt(), w1.sqrt(), w2.sqrt()],
        line,
    })
}

fn part_contacts(
    ctx: &MeshContext,
    groups: &[Vec<usize>],
) -> (Vec<Vec<f64>>, HashMap<(usize, usize), Vec<[f64; 3]>>) {
    let n = groups.len();
    let mut area = vec![vec![0.0; n]; n];
    let mut pts: HashMap<(usize, usize), Vec<[f64; 3]>> = HashMap::new();
    let mut owner = HashMap::new();
    for (i, g) in groups.iter().enumerate() {
        for &c in g {
            owner.insert(c, i);
        }
    }
    for (&(a, b), idx) in &ctx.contact {
        let (Some(&i), Some(&j)) = (owner.get(&a), owner.get(&b)) else {
            continue;
        };
        if i == j {
            continue;
        }
        area[i][j] += ctx.contact_area(a, b);
        if !idx.is_empty() {
            let entry = pts.entry((i, j)).or_default();
            for &xi in idx {
                entry.push(ctx.x_pts[xi]);
            }
        }
    }
    (area, pts)
}

fn group_gap(ctx: &MeshContext, gi: &[usize], gj: &[usize]) -> f64 {
    let mut best = f64::INFINITY;
    for &a in gi {
        for &b in gj {
            best = best.min(ctx.comp_gap(a, b));
        }
    }
    best
}

// ======================================================================================
// Tree, role classification, pivots, axes, names
// ======================================================================================

fn pick_root(ctx: &MeshContext, geos: &[PartGeo]) -> usize {
    let mut big = 0usize;
    for i in 1..geos.len() {
        if geos[i].volume > geos[big].volume {
            big = i;
        }
    }
    let ground_tol = (0.03 * ctx.height).max(ctx.band);
    if geos[big].lo[1] - ctx.ground_y > ground_tol {
        let mut best = None;
        for (i, g) in geos.iter().enumerate() {
            if g.lo[1] - ctx.ground_y <= ground_tol && g.volume >= 0.6 * geos[big].volume {
                if best.map(|b: usize| g.volume > geos[b].volume).unwrap_or(true) {
                    best = Some(i);
                }
            }
        }
        if let Some(b) = best {
            return b;
        }
    }
    big
}

fn build_tree(
    ctx: &MeshContext,
    groups: &[Vec<usize>],
    root: usize,
    area: &[Vec<f64>],
) -> Vec<i32> {
    let n = groups.len();
    let mut parent = vec![-1i32; n];
    let mut in_tree = vec![false; n];
    in_tree[root] = true;
    let mut in_count = 1usize;
    let mut gaps: HashMap<(usize, usize), f64> = HashMap::new();

    while in_count < n {
        let mut best: Option<(usize, usize)> = None;
        let mut best_area = 0.0;
        for j in 0..n {
            if in_tree[j] {
                continue;
            }
            for i in 0..n {
                if !in_tree[i] {
                    continue;
                }
                let sym = area[i][j] + area[j][i];
                if sym > best_area {
                    best_area = sym;
                    best = Some((i, j));
                }
            }
        }
        if best.is_none() {
            let mut best_gap = f64::INFINITY;
            for j in 0..n {
                if in_tree[j] {
                    continue;
                }
                for i in 0..n {
                    if !in_tree[i] {
                        continue;
                    }
                    let key = (i.min(j), i.max(j));
                    let g = *gaps
                        .entry(key)
                        .or_insert_with(|| group_gap(ctx, &groups[i], &groups[j]));
                    if g < best_gap {
                        best_gap = g;
                        best = Some((i, j));
                    }
                }
            }
        }
        let Some((i, j)) = best else { break };
        parent[j] = i as i32;
        in_tree[j] = true;
        in_count += 1;
    }
    parent
}

fn bfs_order(parent: &[i32], root: usize) -> Vec<usize> {
    let mut kids: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, &p) in parent.iter().enumerate() {
        if p >= 0 {
            kids.entry(p as usize).or_default().push(i);
        }
    }
    let mut out = Vec::with_capacity(parent.len());
    let mut q = VecDeque::new();
    q.push_back(root);
    while let Some(i) = q.pop_front() {
        out.push(i);
        if let Some(ks) = kids.get(&i) {
            for &k in ks {
                q.push_back(k);
            }
        }
    }
    out
}

fn orient_axis(axis: [f64; 3], pivot: [f64; 3], probe: [f64; 3], want: [f64; 3]) -> [f64; 3] {
    let a = unit(axis, UP);
    let lever = sub3(probe, pivot);
    let vel = cross3(a, lever);
    if norm3(vel) < 1e-9 || norm3(want) < 1e-9 {
        return a;
    }
    if dot3(vel, want) >= 0.0 {
        a
    } else {
        [-a[0], -a[1], -a[2]]
    }
}

fn axis_tip(geo: &PartGeo, pivot: [f64; 3]) -> [f64; 3] {
    let a1 = geo.axes[0];
    let t0 = add3(geo.mean, mul3(a1, geo.pmin[0]));
    let t1 = add3(geo.mean, mul3(a1, geo.pmax[0]));
    if norm3(sub3(t0, pivot)) > norm3(sub3(t1, pivot)) {
        t0
    } else {
        t1
    }
}

fn classify_part(
    ctx: &MeshContext,
    geos: &[PartGeo],
    i: usize,
    parent: i32,
    roles: &HashMap<usize, String>,
    cpts: &HashMap<(usize, usize), Vec<[f64; 3]>>,
) -> (String, String) {
    let g = &geos[i];
    let pg = if parent >= 0 { Some(&geos[parent as usize]) } else { None };
    let ([e1, e2, e3], [a1, _a2, a3]) = g.sorted_extents();
    let h = ctx.height;
    let near_ground = (g.lo[1] - ctx.ground_y) <= (0.06 * h).max(ctx.band);
    let elong = e1 / e2.max(1e-9);
    let thin = e3 / e1.max(1e-9);
    let con = if parent >= 0 {
        contact_info(cpts.get(&(i, parent as usize)))
    } else {
        None
    };
    let round = if thin < 0.75 { g.roundness() } else { 0.0 };
    let disc = (e2 / e1.max(1e-9) > 0.72) && thin < 0.75 && round > 0.82;

    if disc && a3[1].abs() < 0.4 && near_ground {
        return (
            "wheel".into(),
            format!("round disc {:.2} wide, thin along its axle, touches the ground", e1),
        );
    }
    if near_ground && elong > 2.2 && a1[1].abs() < 0.35 {
        let mut inside = 0usize;
        for (&j, r) in roles {
            if r == "wheel" {
                let c = geos[j].obb_center;
                if c[0] >= g.lo[0] - ctx.band
                    && c[0] <= g.hi[0] + ctx.band
                    && c[1] >= g.lo[1] - ctx.band
                    && c[1] <= g.hi[1] + ctx.band
                    && c[2] >= g.lo[2] - ctx.band
                    && c[2] <= g.hi[2] + ctx.band
                {
                    inside += 1;
                }
            }
        }
        if inside >= 2 {
            return (
                "track".into(),
                format!("long ground-level loop around {} wheels", inside),
            );
        }
    }

    let mut on_top = false;
    if let Some(pg) = pg {
        let above = g.mean[1] > pg.mean[1] && g.lo[1] >= pg.lo[1] + 0.5 * pg.size[1];
        if let Some(ref c) = con {
            let bottom_contact = (c.center[1] - g.lo[1]) <= 0.35 * g.size[1].max(1e-9);
            let flat_contact =
                c.sd[2] < 0.25 * c.sd[0].max(1e-9) && c.dirs[2][1].abs() > 0.7;
            on_top = above
                && bottom_contact
                && (flat_contact || c.line || g.size[1] < 0.8 * g.size[0].max(g.size[2]));
        } else {
            on_top = above && (g.lo[1] - pg.hi[1]) < 2.0 * ctx.band;
        }
    }

    if pg.is_some() && thin < 0.2 && !near_ground {
        let mut patch_frac = 0.0;
        let mut hub_mid = true;
        if let Some(ref c) = con {
            let mut patch = sub3(c.hi, c.lo);
            patch.sort_by(|a, b| a.total_cmp(b));
            patch_frac = (patch[1] * patch[2]) / (e1 * e2).max(1e-9);
            let off = sub3(c.center, g.obb_center);
            let off_proj = sub3(off, mul3(a3, dot3(off, a3)));
            hub_mid = norm3(off_proj) < 0.2 * e1;
        }
        if hub_mid
            && (con.is_none() || patch_frac < 0.08)
            && (elong > 2.5 || disc || e2 / e1.max(1e-9) > 0.7)
        {
            return ("rotor".into(), "thin blade/disc mounted on a small hub".into());
        }
    }

    if elong > 3.5 && a1[1].abs() > 0.75 && g.size[1] > 0.08 * h {
        return (
            "antenna".into(),
            format!("long thin vertical piece ({:.2} tall)", e1),
        );
    }

    if elong > 2.8 && a1[1].abs() < 0.6 && parent >= 0 {
        let prole = roles
            .get(&(parent as usize))
            .map(|s| s.as_str())
            .unwrap_or("");
        if matches!(prole, "turret" | "root" | "generic") {
            return (
                "barrel".into(),
                format!("long thin piece ({:.2} long) attached to the {}", e1, prole),
            );
        }
    }

    if let Some(pg) = pg {
        if on_top {
            let coverage = g.plan_area / pg.plan_area.max(1e-9);
            let spans = g.size[0] >= 0.8 * pg.size[0] && g.size[2] >= 0.8 * pg.size[2];
            if coverage >= 0.55 && spans {
                let pname = roles
                    .get(&(parent as usize))
                    .map(|s| s.as_str())
                    .unwrap_or("parent");
                return (
                    "lid".into(),
                    format!("plate covering {:.0}% of the {}'s top", coverage * 100.0, pname),
                );
            }
            if roles.get(&(parent as usize)).map(|s| s.as_str()) == Some("root") {
                let aspect = g.size[0].max(g.size[2]) / g.size[0].min(g.size[2]).max(1e-9);
                if aspect < 2.5 {
                    return (
                        "turret".into(),
                        format!(
                            "compact block on top of the root ({:.0}% of its footprint)",
                            coverage * 100.0
                        ),
                    );
                }
            }
        }
        let pg_max = pg.size[0].max(pg.size[1]).max(pg.size[2]);
        if e3 / e2.max(1e-9) < 0.35
            && a3[1].abs() < 0.35
            && !near_ground
            && e1 >= 0.2 * pg_max
            && e2 >= 0.25 * pg.size[1]
        {
            let off = dot3(sub3(g.mean, pg.mean), a3);
            let reach = 0.5
                * (pg.size[0] * a3[0].abs()
                    + pg.size[1] * a3[1].abs()
                    + pg.size[2] * a3[2].abs());
            if off.abs() > 0.5 * reach {
                return ("door".into(), "vertical plate on the side of its parent".into());
            }
        }
    }

    ("generic".into(), "no clear role".into())
}

fn role_reparent(parent: &[i32], roles: &[String], root: usize) -> Vec<i32> {
    let mut out = parent.to_vec();
    for (i, r) in roles.iter().enumerate() {
        if i == root || (r != "wheel" && r != "track") {
            continue;
        }
        let mut p = out[i];
        let mut guard = 0;
        while p >= 0
            && matches!(
                roles[p as usize].as_str(),
                "wheel" | "track" | "antenna" | "rotor"
            )
            && guard < 64
        {
            p = out[p as usize];
            guard += 1;
        }
        out[i] = if p >= 0 { p } else { root as i32 };
    }
    out
}

fn auto_pivot(
    ctx: &MeshContext,
    geos: &[PartGeo],
    i: usize,
    parent: i32,
    role: &str,
    cpts: &HashMap<(usize, usize), Vec<[f64; 3]>>,
) -> [f64; 3] {
    let g = &geos[i];
    let con = if parent >= 0 {
        contact_info(cpts.get(&(i, parent as usize)))
    } else {
        None
    };
    match role {
        "root" => [g.center[0], g.lo[1], g.center[2]],
        "wheel" | "rotor" => g.obb_center,
        "track" => g.center,
        "turret" => {
            if let Some(c) = con {
                [c.center[0], g.lo[1], c.center[2]]
            } else {
                [g.center[0], g.lo[1], g.center[2]]
            }
        }
        "barrel" | "antenna" => {
            let (_, [a1, _, _]) = g.sorted_extents();
            let ref_pt = con
                .as_ref()
                .map(|c| c.center)
                .or_else(|| if parent >= 0 { Some(geos[parent as usize].mean) } else { None })
                .unwrap_or(g.mean);
            let mut t = dot3(sub3(ref_pt, g.mean), a1);
            let mut pmin = f64::INFINITY;
            let mut pmax = f64::NEG_INFINITY;
            for &vi in &g.wverts {
                let pr = dot3(sub3(ctx.wverts[vi], g.mean), a1);
                pmin = pmin.min(pr);
                pmax = pmax.max(pr);
            }
            if pmin <= pmax {
                t = t.clamp(pmin, pmax);
            }
            let mid = sub3(g.obb_center, mul3(a1, dot3(sub3(g.obb_center, g.mean), a1)));
            add3(mid, mul3(a1, t))
        }
        "lid" => {
            let (lo, hi, y) = if let Some(c) = con {
                (c.lo, c.hi, c.lo[1])
            } else {
                (g.lo, g.hi, g.lo[1])
            };
            [0.5 * (lo[0] + hi[0]), y, lo[2]]
        }
        "door" => {
            let (_, [_, _, a3]) = g.sorted_extents();
            let inner = con.as_ref().map(|c| c.center).unwrap_or(g.mean);
            if a3[0].abs() >= a3[2].abs() {
                [inner[0], g.center[1], g.hi[2]]
            } else {
                [g.hi[0], g.center[1], inner[2]]
            }
        }
        _ => con.map(|c| c.center).unwrap_or(g.center),
    }
}

fn auto_axis(
    geos: &[PartGeo],
    i: usize,
    parent: i32,
    role: &str,
    preset: &str,
    pivot: [f64; 3],
    cpts: &HashMap<(usize, usize), Vec<[f64; 3]>>,
) -> [f64; 3] {
    let g = &geos[i];
    let (_, [a1, _, a3]) = g.sorted_extents();
    let pg = if parent >= 0 { Some(&geos[parent as usize]) } else { None };
    match preset {
        "yaw" => UP,
        "roll" => {
            if role == "antenna" || role == "barrel" {
                let tip = axis_tip(g, pivot);
                snap_axis(unit(sub3(tip, pivot), a1), 12.0).0
            } else {
                FRONT
            }
        }
        "pitch" => {
            if role == "barrel" {
                let d = sub3(a1, mul3(UP, dot3(a1, UP)));
                let ax = snap_axis(cross3(UP, unit(d, FRONT)), 12.0).0;
                let tip = axis_tip(g, pivot);
                orient_axis(ax, pivot, tip, UP)
            } else {
                orient_axis([1.0, 0.0, 0.0], pivot, add3(g.center, mul3(FRONT, 0.5 * g.size[2])), UP)
            }
        }
        "spin_auto" => {
            let (ax, _) = snap_axis(a3, 12.0);
            if role == "wheel" || ax[1].abs() < 0.5 {
                let mut drive = unit(cross3(ax, UP), FRONT);
                let ref_v = if dot3(drive, FRONT).abs() > 0.1 { FRONT } else { [1.0, 0.0, 0.0] };
                if dot3(drive, ref_v) < 0.0 {
                    drive = [-drive[0], -drive[1], -drive[2]];
                }
                let top = add3(pivot, mul3(UP, 0.5 * g.size[1].max(1e-6)));
                orient_axis(ax, pivot, top, drive)
            } else if ax[1] >= 0.0 {
                ax
            } else {
                [-ax[0], -ax[1], -ax[2]]
            }
        }
        "hinge_auto" | "fixed" | "custom" => match role {
            "lid" => orient_axis([1.0, 0.0, 0.0], pivot, g.center, UP),
            "door" => {
                let pmean = pg.map(|p| p.mean).unwrap_or(g.mean);
                let mut want = sub3(g.mean, pmean);
                want = sub3(want, mul3(UP, dot3(want, UP)));
                let sgn = if dot3(want, a3) < 0.0 { -1.0 } else { 1.0 };
                orient_axis(UP, pivot, g.mean, mul3(a3, sgn))
            }
            "wheel" | "rotor" => auto_axis(geos, i, parent, role, "spin_auto", pivot, cpts),
            "turret" => UP,
            "barrel" => auto_axis(geos, i, parent, role, "pitch", pivot, cpts),
            "antenna" => auto_axis(geos, i, parent, role, "roll", pivot, cpts),
            _ => {
                if parent >= 0 {
                    if let Some(con) = contact_info(cpts.get(&(i, parent as usize))) {
                        if con.line {
                            let ax = snap_axis(con.dirs[0], 12.0).0;
                            return orient_axis(
                                ax,
                                pivot,
                                g.mean,
                                if ax[1].abs() < 0.7 { UP } else { FRONT },
                            );
                        }
                    }
                }
                UP
            }
        },
        _ => UP,
    }
}

fn auto_names(geos: &[PartGeo], roles: &[String], root: usize, object_name: &str) -> Vec<String> {
    let n = geos.len();
    let mut names = vec![String::new(); n];
    let has_role = |r: &str| roles.iter().any(|x| x == r);
    let root_name = if has_role("turret") || has_role("track") {
        "Hull".to_string()
    } else if has_role("wheel") || has_role("door") {
        "Body".to_string()
    } else if has_role("lid") {
        "Base".to_string()
    } else {
        let c = camel(object_name);
        if c.is_empty() { "Body".to_string() } else { c }
    };
    names[root] = sanitize_name(&root_name, "Body");
    let rc = geos[root].center;
    let side_w = 0.08 * geos[root].size[0].max(1e-6);
    let side = |i: usize| -> &'static str {
        let dx = geos[i].center[0] - rc[0];
        if dx.abs() < side_w { "C" } else if dx > 0.0 { "L" } else { "R" }
    };

    for s in ["L", "R", "C"] {
        let mut wl: Vec<usize> = (0..n)
            .filter(|&i| roles[i] == "wheel" && side(i) == s)
            .collect();
        wl.sort_by(|&a, &b| geos[b].center[2].total_cmp(&geos[a].center[2]));
        for (k, i) in wl.into_iter().enumerate() {
            names[i] = format!("Wheel_{}{}", s, k + 1);
        }
    }

    let mut counters: HashMap<String, usize> = HashMap::new();
    for i in 0..n {
        if !names[i].is_empty() {
            continue;
        }
        let stem = match roles[i].as_str() {
            "door" => format!("Door_{}", side(i)),
            "track" => format!("Track_{}", side(i)),
            "turret" => "Turret".to_string(),
            "barrel" => "Barrel".to_string(),
            "lid" => "Lid".to_string(),
            "rotor" => "Rotor".to_string(),
            "antenna" => "Antenna".to_string(),
            _ => "Part".to_string(),
        };
        *counters.entry(stem.clone()).or_insert(0) += 1;
        names[i] = stem;
    }

    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut out = Vec::with_capacity(n);
    for (i, n_str) in names.iter().enumerate() {
        if n_str.starts_with("Wheel_") || i == root {
            out.push(n_str.clone());
            continue;
        }
        let k = seen.entry(n_str.clone()).or_insert(0);
        *k += 1;
        if n_str == "Part" {
            out.push(format!("Part_{}", *k));
        } else if *k == 1 && counters.get(n_str).copied().unwrap_or(0) <= 1 {
            out.push(n_str.clone());
        } else {
            out.push(format!("{}_{}", n_str, *k));
        }
    }
    unique_names(&out)
}

fn part_stats(g: &PartGeo) -> PartStats {
    let (ext, [a1, _, a3]) = g.sorted_extents();
    PartStats {
        faces: g.faces.len(),
        verts: g.wverts.len(),
        components: g.comps.len(),
        bbox: [round3(g.lo, 4), round3(g.hi, 4)],
        size: round3(g.size, 4),
        extents: round3(ext, 4),
        long_axis: round3(a1, 4),
        thin_axis: round3(a3, 4),
        center: round3(g.center, 4),
    }
}

pub fn default_clips_for(parts: &[PartEntry]) -> Vec<String> {
    let roles: HashSet<&str> = parts.iter().map(|p| p.role.as_str()).collect();
    let mut want: HashSet<&str> = HashSet::new();
    want.insert("idle");
    if roles.contains("wheel") || roles.contains("track") || roles.contains("rotor") {
        want.insert("drive");
    }
    if roles.contains("turret") || roles.contains("barrel") {
        want.insert("turret_sweep");
    }
    if roles.contains("barrel") {
        want.insert("fire");
    }
    if roles.contains("lid") || roles.contains("door") {
        want.insert("open_close");
    }
    if roles.contains("antenna") {
        want.insert("wave");
    }
    let has_mover = roles
        .iter()
        .any(|r| !matches!(*r, "root" | "generic" | "none"));
    if parts.len() == 1 || !has_mover {
        want.insert("spin");
    }
    CLIP_IDS
        .iter()
        .filter(|c| want.contains(**c))
        .map(|s| (*s).to_string())
        .collect()
}

fn apply_custom_from(p: &mut PartEntry, old: &PartEntry, include_parent: bool) {
    let cu = &old.custom;
    if cu.get("name").copied().unwrap_or(false) && !old.name.is_empty() {
        p.name = old.name.clone();
    }
    if cu.get("pivot").copied().unwrap_or(false) {
        p.pivot = old.pivot;
    }
    if cu.get("axis").copied().unwrap_or(false) {
        p.axis = old.axis;
        p.axis_preset = old.axis_preset.clone();
    }
    if cu.get("limits").copied().unwrap_or(false) {
        p.limits = old.limits.clone();
    }
    if cu.get("chain").copied().unwrap_or(false) {
        p.chain = old.chain;
    }
    if include_parent && cu.get("parent").copied().unwrap_or(false) {
        p.parent = old.parent.clone();
    }
    for (k, &v) in cu {
        if v && (include_parent || k != "parent") {
            p.custom.insert(k.clone(), true);
        }
    }
}

fn fix_tree(doc: &mut PartsDoc) {
    let ids: HashSet<String> = doc.parts.iter().map(|p| p.id.clone()).collect();
    if !ids.contains(&doc.root) {
        doc.root = doc.parts.first().map(|p| p.id.clone()).unwrap_or_default();
    }
    let root = doc.root.clone();
    let guess = doc.guess_roles;
    for p in &mut doc.parts {
        if p.id == root {
            p.parent = None;
            p.role = "root".to_string();
            continue;
        }
        let bad_par = p
            .parent
            .as_ref()
            .map(|par| !ids.contains(par) || par == &p.id)
            .unwrap_or(true);
        if bad_par {
            p.parent = Some(root.clone());
        }
        if p.role == "root" {
            p.role = if guess { "generic" } else { "none" }.to_string();
        }
    }
    // Break any cycle
    let par_map: HashMap<String, Option<String>> = doc
        .parts
        .iter()
        .map(|p| (p.id.clone(), p.parent.clone()))
        .collect();
    for p in &mut doc.parts {
        let mut seen = HashSet::new();
        let mut cur = Some(p.id.clone());
        while let Some(cid) = cur {
            if !seen.insert(cid.clone()) {
                p.parent = Some(root.clone());
                break;
            }
            cur = par_map.get(&cid).cloned().flatten();
        }
    }
    let raw_names: Vec<String> = doc.parts.iter().map(|p| p.name.clone()).collect();
    let uniq = unique_names(&raw_names);
    for (p, n) in doc.parts.iter_mut().zip(uniq) {
        p.name = n;
    }
}

fn analyze_groups(
    ctx: &MeshContext,
    groups: &[Vec<usize>],
    object_name: &str,
    keep: Option<&[Option<PartEntry>]>,
    guess_roles: bool,
) -> PartsDoc {
    let geos: Vec<PartGeo> = groups.iter().map(|g| PartGeo::new(ctx, g)).collect();
    let n = geos.len();
    let (area, cpts) = part_contacts(ctx, groups);
    let root = pick_root(ctx, &geos);
    let mut parent = build_tree(ctx, groups, root, &area);

    let mut roles = vec![if guess_roles { "generic" } else { "none" }.to_string(); n];
    let mut reasons = vec![if guess_roles { "" } else { "detached piece" }.to_string(); n];
    roles[root] = "root".to_string();
    reasons[root] = if n > 1 { "biggest part" } else { "single part" }.to_string();

    let order = bfs_order(&parent, root);
    let mut known: HashMap<usize, String> = HashMap::new();
    known.insert(root, "root".to_string());
    if guess_roles {
        for pass in 0..2 {
            for &i in &order {
                if i == root {
                    continue;
                }
                if pass == 1 && known.contains_key(&i) {
                    continue;
                }
                let (r, why) = classify_part(ctx, &geos, i, parent[i], &known, &cpts);
                if pass == 0 && r != "wheel" {
                    continue;
                }
                roles[i] = r.clone();
                reasons[i] = why;
                known.insert(i, r);
            }
        }
    }
    parent = role_reparent(&parent, &roles, root);

    let mut ids: Vec<String> = (0..n).map(|i| format!("p{}", i)).collect();
    if let Some(ks) = keep {
        for (i, kp) in ks.iter().enumerate() {
            if let Some(ref old) = kp {
                ids[i] = old.id.clone();
                if old.custom.get("role").copied().unwrap_or(false)
                    && ROLES.contains(&old.role.as_str())
                    && i != root
                {
                    roles[i] = old.role.clone();
                }
            }
        }
    }
    let names = auto_names(&geos, &roles, root, object_name);
    let mut parts = Vec::with_capacity(n);
    for i in 0..n {
        let role = roles[i].clone();
        let def = role_default(&role);
        let pv = auto_pivot(ctx, &geos, i, parent[i], &role, &cpts);
        let ax = auto_axis(&geos, i, parent[i], &role, def.axis_preset, pv, &cpts);
        let par_id = if parent[i] >= 0 {
            Some(ids[parent[i] as usize].clone())
        } else {
            None
        };
        let anchors: Vec<[f64; 3]> = groups[i]
            .iter()
            .map(|&c| round3(ctx.comp_cent[c], 5))
            .collect();
        let pv_r = round3(pv, 5);
        let ax_r = round3(unit(ax, UP), 5);
        let mut p = PartEntry {
            id: ids[i].clone(),
            name: names[i].clone(),
            role: role.clone(),
            parent: par_id.clone(),
            pivot: pv_r,
            axis: ax_r,
            axis_preset: def.axis_preset.to_string(),
            limits: PartLimits {
                min: def.min,
                max: def.max,
                rpm: def.rpm,
            },
            chain: def.chain,
            anchors,
            reason: reasons[i].clone(),
            custom: BTreeMap::new(),
            stats: part_stats(&geos[i]),
            auto: PartAuto {
                role,
                pivot: pv_r,
                axis: ax_r,
                parent: par_id,
            },
        };
        if let Some(ks) = keep {
            if let Some(ref old) = ks[i] {
                apply_custom_from(&mut p, old, true);
            }
        }
        parts.push(p);
    }

    let clips = default_clips_for(&parts);
    let mut doc = PartsDoc {
        version: PARTS_VERSION,
        mesh_sig: ctx.signature(),
        parts,
        root: ids[root].clone(),
        clips,
        toon: true,
        export_mode: "skinned".to_string(),
        band: round_n(ctx.band, 6),
        guess_roles,
    };
    fix_tree(&mut doc);
    doc
}

fn carry_user_edits(doc: &mut PartsDoc, prev: &PartsDoc, ctx: &MeshContext) {
    let old: Vec<&PartEntry> = prev
        .parts
        .iter()
        .filter(|p| p.custom.values().any(|&v| v))
        .collect();
    if old.is_empty() {
        return;
    }
    let tol = 0.05 * ctx.diag;
    for p in &mut doc.parts {
        let c = p.stats.center;
        let s = p.stats.size;
        let matched = old.iter().find(|o| {
            let dc = norm3(sub3(o.stats.center, c));
            let close_sz = (0..3).all(|k| (o.stats.size[k] - s[k]).abs() <= tol + 0.2 * s[k].abs());
            dc < tol && close_sz
        });
        if let Some(best) = matched {
            if best.custom.get("role").copied().unwrap_or(false) && ROLES.contains(&best.role.as_str())
            {
                p.role = best.role.clone();
            }
            apply_custom_from(p, best, false);
        }
    }
    fix_tree(doc);
}

pub fn detect_parts(
    ctx: &MeshContext,
    object_name: &str,
    prev: Option<&PartsDoc>,
    guess_roles: Option<bool>,
) -> PartsDoc {
    let gr = guess_roles.unwrap_or_else(|| prev.map(|p| p.guess_roles).unwrap_or(false));
    let mut groups = ctx.auto_groups();
    let mut doc = analyze_groups(ctx, &groups, object_name, None, gr);

    // Fold small static generic details into their parent when role guessing is enabled
    if gr && doc.parts.len() > 1 {
        let id_to_idx: HashMap<String, usize> = doc
            .parts
            .iter()
            .enumerate()
            .map(|(i, p)| (p.id.clone(), i))
            .collect();
        let mut host: Vec<usize> = (0..groups.len()).collect();
        let mut any = false;
        for (i, p) in doc.parts.iter().enumerate() {
            if p.role != "generic" {
                continue;
            }
            let Some(ref par) = p.parent else { continue };
            let Some(&pi) = id_to_idx.get(par) else { continue };
            if norm3(p.stats.size) < 0.15 * ctx.diag {
                host[i] = pi;
                any = true;
            }
        }
        if any {
            let mut merged: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for i in 0..groups.len() {
                let mut t = i;
                while host[t] != t {
                    t = host[t];
                }
                merged.entry(t).or_default().extend_from_slice(&groups[i]);
            }
            groups = merged.into_values().collect();
            groups.sort_by(|a, b| {
                let aa: f64 = a.iter().map(|&c| ctx.comp_area[c]).sum();
                let ab: f64 = b.iter().map(|&c| ctx.comp_area[c]).sum();
                ab.total_cmp(&aa)
            });
            doc = analyze_groups(ctx, &groups, object_name, None, gr);
        }
    }
    if let Some(p) = prev {
        if !p.parts.is_empty() {
            carry_user_edits(&mut doc, p, ctx);
        }
    }
    doc
}

pub fn reconcile(doc: &PartsDoc, ctx: &MeshContext, object_name: &str) -> (PartsDoc, bool) {
    if doc.mesh_sig == ctx.signature() {
        return (doc.clone(), false);
    }
    let mut fresh = detect_parts(ctx, object_name, Some(doc), None);
    // The document's own choices are the user's, not something detection derives from the mesh.
    fresh.clips = doc.clips.clone();
    fresh.toon = doc.toon;
    fresh.export_mode = doc.export_mode.clone();
    (fresh, true)
}

pub fn part_groups(doc: &PartsDoc, ctx: &MeshContext) -> Result<Vec<Vec<usize>>, String> {
    ctx.groups_from_anchors(&doc.parts)
        .ok_or_else(|| "Parts have no anchors; detect parts again.".to_string())
}

// ======================================================================================
// Interactive edits: update, set_root, merge, split, transform_doc, follow_mesh_edit
// ======================================================================================

pub fn set_root(doc: &mut PartsDoc, pid: &str) -> Result<(), String> {
    if !doc.parts.iter().any(|p| p.id == pid) {
        return Err(format!("Unknown part id '{}'.", pid));
    }
    if doc.root == pid {
        return Ok(());
    }
    let old = doc.root.clone();
    let par_map: HashMap<String, Option<String>> = doc
        .parts
        .iter()
        .map(|p| (p.id.clone(), p.parent.clone()))
        .collect();
    let mut chain = Vec::new();
    let mut cur = Some(pid.to_string());
    while let Some(cid) = cur {
        chain.push(cid.clone());
        cur = par_map.get(&cid).cloned().flatten();
    }
    for pair in chain.windows(2) {
        let child = &pair[0];
        let par = &pair[1];
        if let Some(p) = doc.parts.iter_mut().find(|x| &x.id == par) {
            p.parent = Some(child.clone());
        }
    }
    if let Some(p) = doc.parts.iter_mut().find(|x| x.id == pid) {
        p.parent = None;
        p.role = "root".to_string();
    }
    let guess = doc.guess_roles;
    if let Some(p) = doc.parts.iter_mut().find(|x| x.id == old) {
        p.role = if guess { "generic" } else { "none" }.to_string();
        p.custom.remove("role");
    }
    doc.root = pid.to_string();
    Ok(())
}

pub fn recompute_part(doc: &mut PartsDoc, ctx: &MeshContext, pid: &str, only_pivot_axis: bool) {
    let Ok(groups) = part_groups(doc, ctx) else { return };
    let geos: Vec<PartGeo> = groups.iter().map(|g| PartGeo::new(ctx, g)).collect();
    let (_, cpts) = part_contacts(ctx, &groups);
    let idx_map: HashMap<String, usize> = doc
        .parts
        .iter()
        .enumerate()
        .map(|(i, p)| (p.id.clone(), i))
        .collect();
    let Some(&i) = idx_map.get(pid) else { return };
    if groups[i].is_empty() {
        return;
    }
    let pi = doc.parts[i]
        .parent
        .as_ref()
        .and_then(|par| idx_map.get(par))
        .map(|&k| k as i32)
        .unwrap_or(-1);
    let role = doc.parts[i].role.clone();
    let def = role_default(&role);
    let cu = doc.parts[i].custom.clone();

    if !cu.get("pivot").copied().unwrap_or(false) {
        doc.parts[i].pivot = round3(auto_pivot(ctx, &geos, i, pi, &role, &cpts), 5);
    }
    if !cu.get("axis").copied().unwrap_or(false) {
        let mut preset = doc.parts[i].axis_preset.clone();
        if preset == "custom" || preset.is_empty() {
            preset = def.axis_preset.to_string();
        }
        doc.parts[i].axis_preset = preset.clone();
        let pv = doc.parts[i].pivot;
        doc.parts[i].axis = round3(auto_axis(&geos, i, pi, &role, &preset, pv, &cpts), 5);
    }
    if !only_pivot_axis {
        if !cu.get("limits").copied().unwrap_or(false) {
            doc.parts[i].limits = PartLimits {
                min: def.min,
                max: def.max,
                rpm: def.rpm,
            };
        }
        if !cu.get("chain").copied().unwrap_or(false) {
            doc.parts[i].chain = def.chain;
        }
    }
    doc.parts[i].stats = part_stats(&geos[i]);
}

pub fn apply_updates(doc: &mut PartsDoc, updates: &[PartUpdate]) -> Result<Vec<String>, String> {
    let mut touched = Vec::new();
    for u in updates {
        let Some(pos) = doc.parts.iter().position(|p| p.id == u.id) else {
            return Err(format!("Unknown part id '{}'.", u.id));
        };
        if u.reset {
            let is_root = doc.root == u.id;
            let ids: HashSet<String> = doc.parts.iter().map(|p| p.id.clone()).collect();
            let p = &mut doc.parts[pos];
            p.custom.clear();
            if !is_root && ROLES.contains(&p.auto.role.as_str()) {
                p.role = p.auto.role.clone();
            }
            if !is_root {
                if let Some(ref ap) = p.auto.parent {
                    if ids.contains(ap) {
                        p.parent = Some(ap.clone());
                    }
                }
            }
            p.axis_preset = role_default(&p.role).axis_preset.to_string();
            touched.push(u.id.clone());
            continue;
        }
        if let Some(ref name) = u.name {
            let p = &mut doc.parts[pos];
            p.name = sanitize_name(name, &p.name);
            p.custom.insert("name".into(), true);
        }
        if let Some(ref role) = u.role {
            if !ROLES.contains(&role.as_str()) {
                return Err(format!("Unknown role '{}'.", role));
            }
            if u.id == doc.root && role != "root" {
                return Err(
                    "The root part keeps the Root role; make another part the root first.".into(),
                );
            }
            if role == "root" && u.id != doc.root {
                set_root(doc, &u.id)?;
            } else if role != &doc.parts[pos].role {
                let p = &mut doc.parts[pos];
                p.role = role.clone();
                p.custom.insert("role".into(), true);
                if u.pivot.is_none() {
                    p.custom.remove("pivot");
                }
                if u.axis.is_none() {
                    p.custom.remove("axis");
                }
                if u.limits.is_none() {
                    p.custom.remove("limits");
                }
                if u.chain.is_none() {
                    p.custom.remove("chain");
                }
                if u.axis_preset.is_none() {
                    p.axis_preset = role_default(role).axis_preset.to_string();
                }
                touched.push(u.id.clone());
            }
        }
        if let Some(ref par_opt) = u.parent {
            if u.id == doc.root {
                if par_opt.as_deref().map(|s| !s.is_empty()).unwrap_or(false) {
                    return Err("The root part has no parent.".into());
                }
            } else {
                let Some(par) = par_opt.as_deref().filter(|s| !s.is_empty()) else {
                    return Err("Unknown parent None.".into());
                };
                if par == u.id || !doc.parts.iter().any(|p| p.id == par) {
                    return Err(format!("Unknown parent '{}'.", par));
                }
                // Cycle check
                let par_map: HashMap<String, Option<String>> = doc
                    .parts
                    .iter()
                    .map(|p| (p.id.clone(), p.parent.clone()))
                    .collect();
                let mut cur = Some(par.to_string());
                while let Some(cid) = cur {
                    if cid == u.id {
                        return Err("That would make a part its own ancestor.".into());
                    }
                    cur = par_map.get(&cid).cloned().flatten();
                }
                let p = &mut doc.parts[pos];
                p.parent = Some(par.to_string());
                p.custom.insert("parent".into(), true);
                if !p.custom.get("pivot").copied().unwrap_or(false) {
                    touched.push(u.id.clone());
                }
            }
        }
        if let Some(pv) = u.pivot {
            if !pv.iter().all(|v| v.is_finite()) {
                return Err("pivot must be three finite numbers.".into());
            }
            let p = &mut doc.parts[pos];
            p.pivot = round3(pv, 5);
            p.custom.insert("pivot".into(), true);
        } else if u.pivot_auto {
            doc.parts[pos].custom.remove("pivot");
            touched.push(u.id.clone());
        }
        if let Some(ref pre) = u.axis_preset {
            if !AXIS_PRESETS.contains(&pre.as_str()) {
                return Err(format!("Unknown axis preset '{}'.", pre));
            }
            let p = &mut doc.parts[pos];
            p.axis_preset = pre.clone();
            if pre == "custom" {
                if u.axis.is_none() {
                    p.custom.insert("axis".into(), true);
                }
            } else {
                p.custom.remove("axis");
                touched.push(u.id.clone());
            }
        }
        if let Some(ax) = u.axis {
            if !ax.iter().all(|v| v.is_finite()) || norm3(ax) < 1e-9 {
                return Err("axis must be a non-zero vector of three numbers.".into());
            }
            let p = &mut doc.parts[pos];
            p.axis = round3(unit(ax, UP), 5);
            p.axis_preset = "custom".to_string();
            p.custom.insert("axis".into(), true);
        }
        if let Some(ref lp) = u.limits {
            let p = &mut doc.parts[pos];
            if let Some(v) = lp.min {
                if !v.is_finite() {
                    return Err("limits.min must be finite.".into());
                }
                p.limits.min = v.clamp(-360.0, 360.0);
            }
            if let Some(v) = lp.max {
                if !v.is_finite() {
                    return Err("limits.max must be finite.".into());
                }
                p.limits.max = v.clamp(-360.0, 360.0);
            }
            if let Some(v) = lp.rpm {
                if !v.is_finite() {
                    return Err("limits.rpm must be finite.".into());
                }
                p.limits.rpm = v.clamp(-3000.0, 3000.0);
            }
            if p.limits.min > p.limits.max {
                std::mem::swap(&mut p.limits.min, &mut p.limits.max);
            }
            p.custom.insert("limits".into(), true);
        }
        if let Some(ch) = u.chain {
            let p = &mut doc.parts[pos];
            p.chain = ch.clamp(1, 4) as u32;
            p.custom.insert("chain".into(), true);
        }
    }
    fix_tree(doc);
    Ok(touched)
}

pub fn merge_parts(
    doc: &mut PartsDoc,
    ctx: &MeshContext,
    ids_in: &[String],
    into_opt: Option<&str>,
) -> Result<String, String> {
    let valid_set: HashSet<&str> = doc.parts.iter().map(|p| p.id.as_str()).collect();
    let mut ids: Vec<String> = Vec::new();
    for id in ids_in {
        if valid_set.contains(id.as_str()) && !ids.contains(id) {
            ids.push(id.clone());
        }
    }
    if ids.len() < 2 {
        return Err("Pick at least two parts to merge.".into());
    }
    let into = if let Some(t) = into_opt.filter(|s| ids.iter().any(|x| x == s)) {
        t.to_string()
    } else if ids.iter().any(|x| x == &doc.root) {
        doc.root.clone()
    } else {
        let par_map: HashMap<String, Option<String>> = doc
            .parts
            .iter()
            .map(|p| (p.id.clone(), p.parent.clone()))
            .collect();
        let depth = |pid: &str| -> usize {
            let mut d = 0usize;
            let mut cur = par_map.get(pid).cloned().flatten();
            while let Some(c) = cur {
                d += 1;
                if d > 64 {
                    break;
                }
                cur = par_map.get(&c).cloned().flatten();
            }
            d
        };
        ids.iter()
            .min_by_key(|id| {
                let anc = doc
                    .parts
                    .iter()
                    .find(|p| &p.id == *id)
                    .map(|p| p.anchors.len())
                    .unwrap_or(0);
                (depth(id), std::cmp::Reverse(anc))
            })
            .cloned()
            .unwrap()
    };

    let mut extra_anchors = Vec::new();
    let mut keep_parent = doc
        .parts
        .iter()
        .find(|p| p.id == into)
        .and_then(|p| p.parent.clone());
    for pid in &ids {
        if pid == &into {
            continue;
        }
        let p_clone = doc.parts.iter().find(|p| &p.id == pid).cloned().unwrap();
        extra_anchors.extend_from_slice(&p_clone.anchors);
        for q in &mut doc.parts {
            if q.parent.as_deref() == Some(pid.as_str()) {
                q.parent = if q.id == into {
                    keep_parent.clone()
                } else {
                    Some(into.clone())
                };
            }
        }
        if keep_parent.as_deref() == Some(pid.as_str()) {
            keep_parent = p_clone.parent.clone();
        }
    }
    if let Some(keep) = doc.parts.iter_mut().find(|p| p.id == into) {
        keep.anchors.extend(extra_anchors);
        keep.parent = keep_parent;
    }
    let drop_set: HashSet<&str> = ids
        .iter()
        .filter(|x| *x != &into)
        .map(|s| s.as_str())
        .collect();
    doc.parts.retain(|p| !drop_set.contains(p.id.as_str()));
    fix_tree(doc);
    recompute_part(doc, ctx, &into, false);
    Ok(into)
}

pub fn split_part(
    doc: &mut PartsDoc,
    ctx: &MeshContext,
    pid: &str,
    object_name: &str,
) -> Result<Vec<String>, String> {
    let Some(pos) = doc.parts.iter().position(|p| p.id == pid) else {
        return Err(format!("Unknown part id '{}'.", pid));
    };
    let groups = part_groups(doc, ctx)?;
    let comps = &groups[pos];
    let big: Vec<usize> = comps
        .iter()
        .copied()
        .filter(|&c| ctx.comp_diag[c] >= ctx.tiny_frac * ctx.diag)
        .collect();
    if big.len() < 2 {
        return Err(
            "This part is one connected piece. Cut through the joint with the Cut tool, click Apply, then Find Parts.".into()
        );
    }
    let mut sub: BTreeMap<usize, Vec<usize>> = big.iter().map(|&b| (b, vec![b])).collect();
    for &c in comps {
        if sub.contains_key(&c) {
            continue;
        }
        let mut best = None;
        let mut best_ar = 0.0;
        for &b in &big {
            let ar = ctx.contact_area(c, b) + ctx.contact_area(b, c);
            if ar > best_ar {
                best_ar = ar;
                best = Some(b);
            }
        }
        let host = best.unwrap_or_else(|| ctx.nearest_comp(c, &big));
        sub.entry(host).or_default().push(c);
    }
    let mut pieces: Vec<Vec<usize>> = sub.into_values().collect();
    pieces.sort_by(|a, b| {
        let aa: f64 = a.iter().map(|&c| ctx.comp_area[c]).sum();
        let ab: f64 = b.iter().map(|&c| ctx.comp_area[c]).sum();
        ab.total_cmp(&aa)
    });

    let mut new_groups = Vec::new();
    let mut keep: Vec<Option<PartEntry>> = Vec::new();
    let mut owner_new: Vec<Option<String>> = Vec::new();
    for (p, g) in doc.parts.iter().zip(groups.iter()) {
        if p.id == pid {
            continue;
        }
        new_groups.push(g.clone());
        let mut kp = p.clone();
        for k in ["name", "role", "pivot", "axis", "limits", "chain", "parent"] {
            kp.custom.insert(k.into(), true);
        }
        keep.push(Some(kp));
        owner_new.push(Some(p.id.clone()));
    }
    let orig = doc.parts[pos].clone();
    for (idx_p, g) in pieces.into_iter().enumerate() {
        new_groups.push(g);
        if idx_p == 0 {
            let mut kp = orig.clone();
            kp.custom.clear();
            kp.custom.insert("name".into(), true);
            keep.push(Some(kp));
            owner_new.push(Some(pid.to_string()));
        } else {
            keep.push(None);
            owner_new.push(None);
        }
    }

    let mut fresh = analyze_groups(ctx, &new_groups, object_name, Some(&keep), doc.guess_roles);
    let mut existing: HashSet<String> = doc.parts.iter().map(|p| p.id.clone()).collect();
    let used: HashSet<String> = fresh.parts.iter().map(|p| p.id.clone()).collect();
    let mut k = 0usize;
    let mut new_ids = Vec::new();
    for i in 0..fresh.parts.len() {
        if owner_new[i].is_none() {
            while existing.contains(&format!("s{}", k)) || used.contains(&format!("s{}", k)) {
                k += 1;
            }
            let new_id = format!("s{}", k);
            let old_id = fresh.parts[i].id.clone();
            fresh.parts[i].id = new_id.clone();
            existing.insert(new_id.clone());
            for q in &mut fresh.parts {
                if q.parent.as_deref() == Some(old_id.as_str()) {
                    q.parent = Some(new_id.clone());
                }
            }
            if fresh.root == old_id {
                fresh.root = new_id.clone();
            }
            new_ids.push(new_id);
        }
    }
    let old_root = doc.root.clone();
    doc.parts = fresh.parts;
    doc.root = fresh.root;
    if old_root != pid
        && doc.parts.iter().any(|p| p.id == old_root)
        && doc.root != old_root
    {
        let _ = set_root(doc, &old_root);
    }
    doc.mesh_sig = ctx.signature();
    fix_tree(doc);
    let mut out = vec![pid.to_string()];
    out.extend(new_ids);
    Ok(out)
}

/// Transform a `PartsDoc` by a 4x4 similarity matrix (used when Front & Size moves the prop).
pub fn transform_doc(doc: &PartsDoc, mat: &[[f64; 4]; 4]) -> PartsDoc {
    let a = [
        [mat[0][0], mat[0][1], mat[0][2]],
        [mat[1][0], mat[1][1], mat[1][2]],
        [mat[2][0], mat[2][1], mat[2][2]],
    ];
    let t = [mat[0][3], mat[1][3], mat[2][3]];
    let pt = |v: [f64; 3]| round3(add3(mat3_mul_vec(a, v), t), 5);
    let dr = |v: [f64; 3]| round3(unit(mat3_mul_vec(a, v), UP), 5);

    let mut out = doc.clone();
    for p in &mut out.parts {
        p.pivot = pt(p.pivot);
        p.axis = dr(p.axis);
        for anc in &mut p.anchors {
            *anc = pt(*anc);
        }
        p.auto.pivot = pt(p.auto.pivot);
        p.auto.axis = dr(p.auto.axis);
        p.stats.center = round3(add3(mat3_mul_vec(a, p.stats.center), t), 4);
        p.stats.long_axis = round3(unit(mat3_mul_vec(a, p.stats.long_axis), UP), 4);
        p.stats.thin_axis = round3(unit(mat3_mul_vec(a, p.stats.thin_axis), UP), 4);
        let lo = p.stats.bbox[0];
        let hi = p.stats.bbox[1];
        let mut nlo = [f64::INFINITY; 3];
        let mut nhi = [f64::NEG_INFINITY; 3];
        for &x in &[lo[0], hi[0]] {
            for &y in &[lo[1], hi[1]] {
                for &z in &[lo[2], hi[2]] {
                    let m = add3(mat3_mul_vec(a, [x, y, z]), t);
                    for k in 0..3 {
                        nlo[k] = nlo[k].min(m[k]);
                        nhi[k] = nhi[k].max(m[k]);
                    }
                }
            }
        }
        p.stats.bbox = [round3(nlo, 4), round3(nhi, 4)];
        p.stats.size = round3(sub3(nhi, nlo), 4);
    }
    out
}

/// Pure in-memory mesh-edit follower: updates part transforms via per-part Kabsch rigid fit.
/// Returns `Some(updated_doc)` when any part moved, or `None` when unchanged or mismatched.
pub fn follow_mesh_edit_doc(
    doc: &PartsDoc,
    before_glb: &[u8],
    new_positions: &[[f32; 3]],
) -> Option<PartsDoc> {
    let ctx = MeshContext::from_glb_bytes(before_glb, 0.02, 0.04).ok()?;
    if new_positions.len() != ctx.verts.len() {
        return None;
    }
    let groups = part_groups(doc, &ctx).ok()?;
    let mut first = vec![0usize; ctx.wverts.len()];
    for i in (0..ctx.vmap.len()).rev() {
        first[ctx.vmap[i]] = i;
    }
    let tol = 1e-6 * ctx.diag;
    let mut out = doc.clone();
    let mut moved = false;
    for (i, comps) in groups.iter().enumerate() {
        if comps.is_empty() {
            continue;
        }
        let mut a_pts = Vec::new();
        let mut b_pts = Vec::new();
        let mut max_diff = 0.0f64;
        for &c in comps {
            for &wv in &ctx.comp_verts[c] {
                let pa = ctx.wverts[wv];
                let pb_f = new_positions[first[wv]];
                let pb = [pb_f[0] as f64, pb_f[1] as f64, pb_f[2] as f64];
                for k in 0..3 {
                    max_diff = max_diff.max((pb[k] - pa[k]).abs());
                }
                a_pts.push(pa);
                b_pts.push(pb);
            }
        }
        if max_diff <= tol {
            continue;
        }
        let m = kabsch_rigid_fit(&a_pts, &b_pts);
        let sub = PartsDoc {
            parts: vec![out.parts[i].clone()],
            ..out.clone()
        };
        out.parts[i] = transform_doc(&sub, &m).parts.remove(0);
        moved = true;
    }
    if moved { Some(out) } else { None }
}

/// Pure bytes-in/bytes-out mesh-edit follower over `parts.json` bytes.
/// Returns `Ok(Some(updated_json_bytes))` when any part moved, or `Ok(None)` otherwise.
pub fn follow_mesh_edit_bytes(
    parts_json: &[u8],
    before_glb: &[u8],
    new_positions: &[[f32; 3]],
) -> Result<Option<Vec<u8>>, crate::error::KernelError> {
    let Some(doc) = decode_doc_bytes(parts_json) else {
        return Ok(None);
    };
    match follow_mesh_edit_doc(&doc, before_glb, new_positions) {
        Some(updated) => Ok(Some(encode_doc_bytes(&updated)?)),
        None => Ok(None),
    }
}

/// Public hook for `/mesh/save-edits`: follow Grab > Part vertex moves via per-part Kabsch rigid fit.
pub fn follow_mesh_edit(odir: &Path, before_glb: &[u8], new_positions: &[[f32; 3]]) -> bool {
    let Some(doc) = load_doc(odir) else {
        return false;
    };
    if let Some(updated) = follow_mesh_edit_doc(&doc, before_glb, new_positions) {
        let _ = save_doc(odir, &updated);
        true
    } else {
        false
    }
}

// ======================================================================================
// Bones, Skinning & Procedural Motion Clips
// ======================================================================================

pub struct BoneRig {
    pub names: Vec<String>,
    pub parents: Vec<i32>,
    pub heads: Vec<[f64; 3]>,
    pub rots: Vec<[[f64; 3]; 3]>,
    pub local_t: Vec<[f64; 3]>,
    pub local_r: Vec<[f64; 4]>,
    pub local_axes: Vec<[f64; 3]>,
    pub part_of: Vec<Option<String>>,
    pub main: HashMap<String, usize>,
    pub chains: HashMap<String, Vec<usize>>,
    pub tips: HashMap<String, [f64; 3]>,
}

fn ordered_parts(doc: &PartsDoc) -> Vec<&PartEntry> {
    let by_id: HashMap<&str, &PartEntry> = doc.parts.iter().map(|p| (p.id.as_str(), p)).collect();
    let mut kids: HashMap<&str, Vec<&str>> = HashMap::new();
    for p in &doc.parts {
        if let Some(ref par) = p.parent {
            kids.entry(par.as_str()).or_default().push(p.id.as_str());
        }
    }
    let mut out = Vec::with_capacity(doc.parts.len());
    let mut q = VecDeque::new();
    if by_id.contains_key(doc.root.as_str()) {
        q.push_back(doc.root.as_str());
    }
    while let Some(pid) = q.pop_front() {
        if let Some(&p) = by_id.get(pid) {
            out.push(p);
        }
        if let Some(ks) = kids.get(pid) {
            for &k in ks {
                q.push_back(k);
            }
        }
    }
    out
}

pub fn build_bones(doc: &PartsDoc, ctx: &MeshContext, groups: &[Vec<usize>]) -> BoneRig {
    let idx_map: HashMap<&str, usize> = doc
        .parts
        .iter()
        .enumerate()
        .map(|(i, p)| (p.id.as_str(), i))
        .collect();
    let order = ordered_parts(doc);

    let mut names = vec!["Root".to_string()];
    let mut parents = vec![-1i32];
    let mut heads = vec![[0.0, ctx.ground_y, 0.0]];
    let mut rots = vec![mat3_id()];
    let mut local_axes = vec![UP];
    let mut part_of: Vec<Option<String>> = vec![None];
    let mut main: HashMap<String, usize> = HashMap::new();
    let mut chains: HashMap<String, Vec<usize>> = HashMap::new();
    let mut tips: HashMap<String, [f64; 3]> = HashMap::new();

    for p in order {
        let axis = unit(p.axis, UP);
        let local = nearest_world_axis(axis);
        let mut r = rot_between(local, axis);
        if mat3_close_id(r, 1e-9) {
            r = mat3_id();
        }
        let pb = p
            .parent
            .as_ref()
            .and_then(|par| main.get(par))
            .copied()
            .unwrap_or(0);
        let b = names.len();
        names.push(p.name.clone());
        parents.push(pb as i32);
        heads.push(p.pivot);
        rots.push(r);
        local_axes.push(local);
        part_of.push(Some(p.id.clone()));
        main.insert(p.id.clone(), b);
        chains.insert(p.id.clone(), vec![b]);

        let n_chain = p.chain.max(1) as usize;
        let pi = idx_map[p.id.as_str()];
        if n_chain > 1 && !groups[pi].is_empty() {
            let g = PartGeo::new(ctx, &groups[pi]);
            let tip = axis_tip(&g, heads[b]);
            let seg = mul3(sub3(tip, heads[b]), 1.0 / n_chain as f64);
            for k in 1..n_chain {
                let prev_cb = *chains[&p.id].last().unwrap();
                let cb = names.len();
                names.push(format!("{}_{}", p.name, k));
                parents.push(prev_cb as i32);
                heads.push(add3(heads[b], mul3(seg, k as f64)));
                rots.push(r);
                local_axes.push(local);
                part_of.push(Some(p.id.clone()));
                chains.get_mut(&p.id).unwrap().push(cb);
            }
            tips.insert(p.id.clone(), tip);
        }
    }

    let mut local_t = Vec::with_capacity(names.len());
    let mut local_r = Vec::with_capacity(names.len());
    for i in 0..names.len() {
        let pb = parents[i];
        if pb < 0 {
            local_t.push(heads[i]);
            local_r.push(quat_from_matrix(rots[i]));
        } else {
            let rp_t = mat3_t(rots[pb as usize]);
            let dt = sub3(heads[i], heads[pb as usize]);
            local_t.push(mat3_mul_vec(rp_t, dt));
            local_r.push(quat_from_matrix(mat3_mul(rp_t, rots[i])));
        }
    }

    BoneRig {
        names,
        parents,
        heads,
        rots,
        local_t,
        local_r,
        local_axes,
        part_of,
        main,
        chains,
        tips,
    }
}

/// Public helper (also used by `propicons::part_pixels`): part index per mesh vertex.
pub fn vertex_parts(doc: &PartsDoc, ctx: &MeshContext, groups: &[Vec<usize>]) -> Vec<usize> {
    let mut comp_part = vec![0usize; ctx.ncomp.max(1)];
    for (i, g) in groups.iter().enumerate() {
        for &c in g {
            comp_part[c] = i;
        }
    }
    let root_i = doc
        .parts
        .iter()
        .position(|p| p.id == doc.root)
        .unwrap_or(0);
    ctx.vmap
        .iter()
        .map(|&wv| {
            let c = ctx.wvcomp[wv];
            if c >= 0 {
                comp_part[c as usize]
            } else {
                root_i
            }
        })
        .collect()
}

fn skin_weights(
    doc: &PartsDoc,
    ctx: &MeshContext,
    bones: &BoneRig,
    groups: &[Vec<usize>],
) -> (Vec<[u16; 4]>, Vec<[f32; 4]>) {
    let vp = vertex_parts(doc, ctx, groups);
    let n = ctx.verts.len();
    let mut joints = vec![[0u16; 4]; n];
    let mut weights = vec![[0.0f32; 4]; n];
    for (i, p) in doc.parts.iter().enumerate() {
        let chain = &bones.chains[&p.id];
        if chain.len() <= 1 {
            let b0 = chain[0] as u16;
            for v in 0..n {
                if vp[v] == i {
                    joints[v][0] = b0;
                    weights[v][0] = 1.0;
                }
            }
            continue;
        }
        let head = bones.heads[chain[0]];
        let tip = bones.tips.get(&p.id).copied().unwrap_or_else(|| {
            let last = bones.heads[*chain.last().unwrap()];
            let prev = bones.heads[chain[chain.len() - 2]];
            add3(last, sub3(last, prev))
        });
        let d = sub3(tip, head);
        let len = norm3(d).max(1e-9);
        let dir = mul3(d, 1.0 / len);
        let nc = chain.len();
        for v in 0..n {
            if vp[v] != i {
                continue;
            }
            let t = (dot3(sub3(ctx.verts[v], head), dir) / len).clamp(0.0, 1.0) * nc as f64;
            let mut w = vec![0.0f64; nc];
            for k in 0..nc {
                let c = k as f64 + 0.5;
                w[k] = (1.0 - (t - c).abs()).max(0.0);
            }
            if t <= 0.5 {
                w[0] = 1.0;
            }
            if t >= nc as f64 - 0.5 {
                w[nc - 1] = 1.0;
            }
            let mut ord: Vec<usize> = (0..nc).collect();
            ord.sort_by(|&a, &b| w[b].total_cmp(&w[a]));
            let w0 = w[ord[0]];
            let w1 = w[ord[1]];
            let s = (w0 + w1).max(1e-9);
            joints[v][0] = chain[ord[0]] as u16;
            weights[v][0] = (w0 / s) as f32;
            if w1 > 0.0 {
                joints[v][1] = chain[ord[1]] as u16;
                weights[v][1] = (w1 / s) as f32;
            }
        }
    }
    for w in &mut weights {
        let s = w[0] + w[1] + w[2] + w[3];
        w[0] += 1.0 - s;
    }
    (joints, weights)
}

#[derive(Default)]
struct BoneTrack {
    rot: Option<Vec<[f64; 4]>>,
    trans: Option<Vec<[f64; 3]>>,
    scale: Option<Vec<[f64; 3]>>,
}

struct BuiltClip {
    name: String,
    times: Vec<f64>,
    tracks: HashMap<usize, BoneTrack>,
}

fn clip_times(dur: f64, fps: f64) -> Vec<f64> {
    let n = ((dur * fps).round() as usize + 1).max(2);
    (0..n).map(|i| dur * i as f64 / (n - 1) as f64).collect()
}

fn bone_axis_angles(bones: &BoneRig, b: usize, angles: &[f64], axis_world: [f64; 3]) -> Vec<[f64; 4]> {
    let local = mat3_mul_vec(mat3_t(bones.rots[b]), unit(axis_world, UP));
    let r0 = bones.local_r[b];
    let mut qs: Vec<[f64; 4]> = angles
        .iter()
        .map(|&a| quat_mul(r0, quat_axis_angle(local, a)))
        .collect();
    quat_continuous(&mut qs);
    qs
}

fn bone_offsets(bones: &BoneRig, b: usize, offsets_world: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let pb = bones.parents[b];
    let rp_t = if pb >= 0 { mat3_t(bones.rots[pb as usize]) } else { mat3_id() };
    let base = bones.local_t[b];
    offsets_world
        .iter()
        .map(|&o| add3(base, mat3_mul_vec(rp_t, o)))
        .collect()
}

fn build_clips(
    doc: &PartsDoc,
    bones: &BoneRig,
    ctx: &MeshContext,
    clip_ids: &[String],
    toon: bool,
    rigid_chains: bool,
) -> (Vec<BuiltClip>, Vec<String>) {
    let by_role = |r: &str| -> Vec<&PartEntry> {
        doc.parts.iter().filter(|p| p.role == r).collect()
    };
    let root_p = doc
        .parts
        .iter()
        .find(|p| p.id == doc.root)
        .unwrap_or(&doc.parts[0]);
    let rb = bones.main[&root_p.id];
    let h = ctx.height;
    let mut out = Vec::new();
    let mut notes = Vec::new();

    let spin_fps = |roles: &[&str], dur: f64| -> f64 {
        let mut mx = 0.0f64;
        for &r in roles {
            for p in by_role(r) {
                let rpm = p.limits.rpm.abs();
                let revs = if rpm > 0.0 {
                    ((rpm / 60.0 * dur).round() as i32).max(1) as f64
                } else {
                    0.0
                };
                mx = mx.max(revs * 360.0 / dur);
            }
        }
        FPS.max((mx / 60.0).ceil())
    };

    let add_spinners = |tracks: &mut HashMap<usize, BoneTrack>, t: &[f64], roles: &[&str], dur: f64| {
        for &r in roles {
            for p in by_role(r) {
                if p.axis_preset == "fixed" || p.limits.rpm.abs() < 1e-6 {
                    continue;
                }
                let revs = ((p.limits.rpm.abs() / 60.0 * dur).round() as i32).max(1) as f64
                    * if p.limits.rpm > 0.0 { 1.0 } else { -1.0 };
                let angs: Vec<f64> = t.iter().map(|&ti| 2.0 * PI * revs * ti / dur).collect();
                let b = bones.main[&p.id];
                tracks.entry(b).or_default().rot = Some(bone_axis_angles(bones, b, &angs, p.axis));
            }
        }
    };

    for cid in clip_ids {
        match cid.as_str() {
            "idle" => {
                let dur = 2.0;
                let t = clip_times(dur, spin_fps(&["rotor"], dur));
                let mut tracks: HashMap<usize, BoneTrack> = HashMap::new();
                let offs: Vec<[f64; 3]> = t
                    .iter()
                    .map(|&ti| [0.0, 0.008 * h * (4.0 * PI * ti / dur).sin(), 0.0])
                    .collect();
                tracks.entry(rb).or_default().trans = Some(bone_offsets(bones, rb, &offs));
                if toon {
                    let sc: Vec<[f64; 3]> = t
                        .iter()
                        .map(|&ti| {
                            let s = 0.025 * (4.0 * PI * ti / dur).sin();
                            [1.0 - 0.5 * s, 1.0 + s, 1.0 - 0.5 * s]
                        })
                        .collect();
                    tracks.entry(rb).or_default().scale = Some(sc);
                }
                add_spinners(&mut tracks, &t, &["rotor"], dur);
                out.push(BuiltClip { name: "Idle".into(), times: t, tracks });
            }
            "drive" => {
                if by_role("wheel").is_empty()
                    && by_role("rotor").is_empty()
                    && by_role("track").is_empty()
                {
                    notes.push("Drive: no wheels or rotors, skipped.".into());
                    continue;
                }
                let dur = 2.0;
                let t = clip_times(dur, spin_fps(&["wheel", "rotor"], dur));
                let mut tracks: HashMap<usize, BoneTrack> = HashMap::new();
                add_spinners(&mut tracks, &t, &["wheel", "rotor"], dur);
                let pitch: Vec<f64> = t
                    .iter()
                    .map(|&ti| 0.8f64.to_radians() * (4.0 * PI * ti / dur).sin())
                    .collect();
                tracks.entry(rb).or_default().rot =
                    Some(bone_axis_angles(bones, rb, &pitch, [1.0, 0.0, 0.0]));
                let bob: Vec<[f64; 3]> = t
                    .iter()
                    .map(|&ti| [0.0, 0.004 * h * (8.0 * PI * ti / dur).sin(), 0.0])
                    .collect();
                tracks.entry(rb).or_default().trans = Some(bone_offsets(bones, rb, &bob));
                if !by_role("track").is_empty() {
                    notes.push("Drive: tracks don't scroll in the GLB (an atlas texture can't be UV-scrolled); scroll the track material's UV offset in-engine (see PARTS.txt).".into());
                }
                out.push(BuiltClip { name: "Drive".into(), times: t, tracks });
            }
            "turret_sweep" => {
                let tur = by_role("turret");
                let bar = by_role("barrel");
                if tur.is_empty() && bar.is_empty() {
                    notes.push("Turret Sweep: no turret or barrel, skipped.".into());
                    continue;
                }
                let dur = 4.0;
                let t = clip_times(dur, FPS);
                let mut tracks: HashMap<usize, BoneTrack> = HashMap::new();
                for p in tur {
                    if p.axis_preset == "fixed" {
                        continue;
                    }
                    let angs: Vec<f64> = t
                        .iter()
                        .map(|&ti| {
                            let s = (2.0 * PI * ti / dur).sin();
                            if s >= 0.0 {
                                s * p.limits.max.to_radians()
                            } else {
                                -s * p.limits.min.to_radians()
                            }
                        })
                        .collect();
                    let b = bones.main[&p.id];
                    tracks.entry(b).or_default().rot = Some(bone_axis_angles(bones, b, &angs, p.axis));
                }
                for p in bar {
                    if p.axis_preset == "fixed" {
                        continue;
                    }
                    let angs: Vec<f64> = t
                        .iter()
                        .map(|&ti| {
                            let s = (4.0 * PI * ti / dur).sin();
                            if s >= 0.0 {
                                s * p.limits.max.to_radians()
                            } else {
                                -s * p.limits.min.to_radians()
                            }
                        })
                        .collect();
                    let b = bones.main[&p.id];
                    tracks.entry(b).or_default().rot = Some(bone_axis_angles(bones, b, &angs, p.axis));
                }
                out.push(BuiltClip { name: "Turret_Sweep".into(), times: t, tracks });
            }
            "fire" => {
                let bar = by_role("barrel");
                if bar.is_empty() {
                    notes.push("Fire: no barrel, skipped.".into());
                    continue;
                }
                let dur = 1.0;
                let t = clip_times(dur, 60.0);
                let mut tracks: HashMap<usize, BoneTrack> = HashMap::new();
                let kick: Vec<f64> = t
                    .iter()
                    .map(|&ti| {
                        if ti < 0.05 {
                            smoothstep(ti / 0.05)
                        } else {
                            (-(ti - 0.05) / 0.12).exp()
                        }
                    })
                    .collect();
                let back: Vec<f64> = t
                    .iter()
                    .map(|&ti| {
                        if ti < 0.05 {
                            ti / 0.05
                        } else {
                            1.0 - smoothstep((ti - 0.05) / 0.55)
                        }
                    })
                    .collect();
                let mut recoil_dir = [0.0; 3];
                for p in bar {
                    let b = bones.main[&p.id];
                    let head = bones.heads[b];
                    let len = p.stats.extents[0].max(p.stats.extents[1]).max(p.stats.extents[2]).max(0.1);
                    let mut d = snap_axis(unit(p.stats.long_axis, FRONT), 12.0).0;
                    if dot3(sub3(p.stats.center, head), d) < 0.0 {
                        d = [-d[0], -d[1], -d[2]];
                    }
                    recoil_dir = add3(recoil_dir, d);
                    let offs: Vec<[f64; 3]> = back
                        .iter()
                        .map(|&bk| mul3(d, -0.18 * len * bk))
                        .collect();
                    tracks.entry(b).or_default().trans = Some(bone_offsets(bones, b, &offs));
                }
                let rd = unit(sub3(recoil_dir, mul3(UP, dot3(recoil_dir, UP))), FRONT);
                let tilt_ax = unit(cross3(UP, rd), [1.0, 0.0, 0.0]);
                let angs: Vec<f64> = kick.iter().map(|&k| -2.5f64.to_radians() * k).collect();
                tracks.entry(rb).or_default().rot = Some(bone_axis_angles(bones, rb, &angs, tilt_ax));
                let slide: Vec<[f64; 3]> = kick.iter().map(|&k| mul3(rd, -0.01 * h * k)).collect();
                tracks.entry(rb).or_default().trans = Some(bone_offsets(bones, rb, &slide));
                if toon {
                    let sc: Vec<[f64; 3]> = t
                        .iter()
                        .zip(kick.iter())
                        .map(|(&ti, &k)| {
                            let s = 0.06 * k * (ti.clamp(0.0, 1.0) * 18.0).cos();
                            [1.0 + 0.5 * s, 1.0 - s, 1.0 + 0.5 * s]
                        })
                        .collect();
                    tracks.entry(rb).or_default().scale = Some(sc);
                }
                out.push(BuiltClip { name: "Fire".into(), times: t, tracks });
            }
            "open_close" => {
                let movers: Vec<&PartEntry> = by_role("lid")
                    .into_iter()
                    .chain(by_role("door"))
                    .filter(|p| p.axis_preset != "fixed")
                    .collect();
                if movers.is_empty() {
                    notes.push("Open / Close: no lids or doors, skipped.".into());
                    continue;
                }
                let dur = 1.2;
                let t = clip_times(dur, FPS);
                let e_open: Vec<f64> = t.iter().map(|&ti| smoothstep(ti / dur)).collect();
                let e_close: Vec<f64> = e_open.iter().map(|&e| 1.0 - e).collect();
                for (name, curve) in [("Open", &e_open), ("Close", &e_close)] {
                    let mut tracks: HashMap<usize, BoneTrack> = HashMap::new();
                    for p in &movers {
                        let target = if p.limits.max.abs() >= p.limits.min.abs() {
                            p.limits.max
                        } else {
                            p.limits.min
                        };
                        let angs: Vec<f64> = curve.iter().map(|&c| c * target.to_radians()).collect();
                        let b = bones.main[&p.id];
                        tracks.entry(b).or_default().rot =
                            Some(bone_axis_angles(bones, b, &angs, p.axis));
                    }
                    out.push(BuiltClip { name: name.into(), times: t.clone(), tracks });
                }
            }
            "spin" => {
                let dur = 2.0;
                let t = clip_times(dur, FPS);
                let mut tracks: HashMap<usize, BoneTrack> = HashMap::new();
                let revs = if root_p.limits.rpm >= 0.0 { 1.0 } else { -1.0 };
                let angs: Vec<f64> = t.iter().map(|&ti| 2.0 * PI * revs * ti / dur).collect();
                tracks.entry(rb).or_default().rot = Some(bone_axis_angles(bones, rb, &angs, UP));
                let bob: Vec<[f64; 3]> = t
                    .iter()
                    .map(|&ti| [0.0, 0.06 * h * (0.5 - 0.5 * (2.0 * PI * ti / dur).cos()), 0.0])
                    .collect();
                tracks.entry(rb).or_default().trans = Some(bone_offsets(bones, rb, &bob));
                out.push(BuiltClip { name: "Spin".into(), times: t, tracks });
            }
            "wave" => {
                let ants: Vec<&PartEntry> = by_role("antenna")
                    .into_iter()
                    .filter(|p| p.axis_preset != "fixed")
                    .collect();
                if ants.is_empty() {
                    notes.push("Wave: no antennas / flags, skipped.".into());
                    continue;
                }
                let dur = 2.0;
                let t = clip_times(dur, FPS);
                let mut tracks: HashMap<usize, BoneTrack> = HashMap::new();
                for p in ants {
                    let amp = p.limits.min.abs().max(p.limits.max.abs()).max(1.0).to_radians();
                    let chain = &bones.chains[&p.id];
                    let long_ax = unit(p.stats.long_axis, UP);
                    let s1 = snap_axis(unit(cross3(long_ax, FRONT), [1.0, 0.0, 0.0]), 12.0).0;
                    let s2 = snap_axis(unit(cross3(long_ax, s1), [0.0, 0.0, 1.0]), 12.0).0;
                    let here = if rigid_chains { &chain[..1] } else { chain.as_slice() };
                    for (k, &b) in here.iter().enumerate() {
                        let a = amp / here.len().max(1) as f64 * (1.0 + 0.35 * k as f64);
                        let ang1: Vec<f64> = t
                            .iter()
                            .map(|&ti| a * (2.0 * PI * ti / dur - 0.9 * k as f64).sin())
                            .collect();
                        let q1 = bone_axis_angles(bones, b, &ang1, s1);
                        let loc2 = mat3_mul_vec(mat3_t(bones.rots[b]), s2);
                        let mut qs: Vec<[f64; 4]> = t
                            .iter()
                            .zip(q1.iter())
                            .map(|(&ti, &qa)| {
                                let ph = 2.0 * PI * ti / dur - 0.9 * k as f64;
                                quat_mul(qa, quat_axis_angle(loc2, 0.35 * a * (2.0 * ph).sin()))
                            })
                            .collect();
                        quat_continuous(&mut qs);
                        tracks.entry(b).or_default().rot = Some(qs);
                    }
                }
                out.push(BuiltClip { name: "Wave".into(), times: t, tracks });
            }
            _ => {}
        }
    }
    (out, notes)
}

// ======================================================================================
// GLB baking (`skinned`, `nodes`, `static`) via shared `GlbDoc`
// ======================================================================================

fn append_clips_to_gltf(
    glb: &mut GlbDoc,
    clips: &[BuiltClip],
    node_of_bone: &HashMap<usize, usize>,
) -> Vec<Value> {
    let mut anims = Vec::new();
    for clip in clips {
        let tf: Vec<f32> = clip.times.iter().map(|&t| t as f32).collect();
        let t_acc = glb.append_f32_accessor(&tf, "SCALAR", None, true);
        let mut samplers = Vec::new();
        let mut channels = Vec::new();
        let mut keys: Vec<usize> = clip.tracks.keys().copied().collect();
        keys.sort_unstable();
        for b in keys {
            let Some(&node) = node_of_bone.get(&b) else { continue };
            let tr = &clip.tracks[&b];
            if let Some(ref rot) = tr.rot {
                let mut flat = Vec::with_capacity(rot.len() * 4);
                for q in rot {
                    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
                        .sqrt()
                        .max(1e-12);
                    flat.push((q[0] / len) as f32);
                    flat.push((q[1] / len) as f32);
                    flat.push((q[2] / len) as f32);
                    flat.push((q[3] / len) as f32);
                }
                let o_acc = glb.append_f32_accessor(&flat, "VEC4", None, false);
                let si = samplers.len();
                samplers.push(json!({"input": t_acc, "output": o_acc, "interpolation": "LINEAR"}));
                channels.push(json!({"sampler": si, "target": {"node": node, "path": "rotation"}}));
            }
            if let Some(ref trans) = tr.trans {
                let flat: Vec<f32> = trans
                    .iter()
                    .flat_map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
                    .collect();
                let o_acc = glb.append_f32_accessor(&flat, "VEC3", None, false);
                let si = samplers.len();
                samplers.push(json!({"input": t_acc, "output": o_acc, "interpolation": "LINEAR"}));
                channels.push(json!({"sampler": si, "target": {"node": node, "path": "translation"}}));
            }
            if let Some(ref scale) = tr.scale {
                let flat: Vec<f32> = scale
                    .iter()
                    .flat_map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
                    .collect();
                let o_acc = glb.append_f32_accessor(&flat, "VEC3", None, false);
                let si = samplers.len();
                samplers.push(json!({"input": t_acc, "output": o_acc, "interpolation": "LINEAR"}));
                channels.push(json!({"sampler": si, "target": {"node": node, "path": "scale"}}));
            }
        }
        if !channels.is_empty() {
            anims.push(json!({"name": clip.name, "samplers": samplers, "channels": channels}));
        }
    }
    anims
}

fn attach_material_if_textured(glb: &mut GlbDoc, mesh: &MeshData) -> Option<usize> {
    let png = mesh.texture_png.as_ref()?;
    let img_bv = glb.append_buffer_view(png, None);
    let mut mat = json!({
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0},
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
        },
        "doubleSided": false,
    });
    if mesh.alpha_cutout {
        mat["alphaMode"] = json!("MASK");
        mat["alphaCutoff"] = json!(0.5);
    }
    glb.gltf["materials"] = json!([mat]);
    glb.gltf["textures"] = json!([{"source": 0, "sampler": 0}]);
    glb.gltf["samplers"] = json!([{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}]);
    glb.gltf["images"] = json!([{"bufferView": img_bv, "mimeType": "image/png"}]);
    Some(0)
}

fn mesh_name(object_name: &str) -> String {
    let c = camel(object_name);
    let stem = if c.is_empty() { "Prop" } else { c.as_str() };
    format!("{}_Mesh", sanitize_name(stem, "Prop"))
}

pub fn bake_prop_glb(
    ctx: &MeshContext,
    doc: &PartsDoc,
    mode_in: &str,
    clip_ids_opt: Option<&[String]>,
    toon_opt: Option<bool>,
    object_name: &str,
) -> Result<(Vec<u8>, Value), String> {
    let mode = if EXPORT_MODES.contains(&mode_in) {
        mode_in
    } else {
        "skinned"
    };
    let clip_ids: Vec<String> = clip_ids_opt
        .unwrap_or(&doc.clips)
        .iter()
        .filter(|c| CLIP_IDS.contains(&c.as_str()))
        .cloned()
        .collect();
    let toon = toon_opt.unwrap_or(doc.toon);
    let groups = part_groups(doc, ctx)?;
    let bones = build_bones(doc, ctx, &groups);

    let mut wiggle_active_verts = super::rig3d::active_wiggle_verts(&ctx.wiggle);
    if mode == "static" {
        let mut glb = write_glb_bytes(&ctx.mesh)?;
        if !ctx.wiggle.is_empty() {
            glb = super::glb_patch::apply_glb_edits(&glb, None, None, Some(&ctx.wiggle))?;
        }
        let info = json!({
            "preset": RIG_PRESET,
            "mode": "static",
            "parts": doc.parts.len(),
            "notes": [],
            "bone_count": 0,
            "bones": [],
            "parents": [],
            "animations": [],
            "has_wiggle": wiggle_active_verts > 0,
            "wiggle_active_verts": wiggle_active_verts,
        });
        return Ok((glb, info));
    }

    let (clips, mut notes) = build_clips(doc, &bones, ctx, &clip_ids, toon, mode == "nodes");
    let mut glb_doc = GlbDoc::new_empty("Polysprite Rust Parts3D");
    let mat_idx = attach_material_if_textured(&mut glb_doc, &ctx.mesh);

    if mode == "skinned" {
        let (joints, weights) = skin_weights(doc, ctx, &bones, &groups);
        let pos_flat: Vec<f32> = ctx.mesh.positions.iter().flat_map(|p| *p).collect();
        let pos_acc = glb_doc.append_f32_accessor(&pos_flat, "VEC3", Some(34962), true);
        let mut attrs = serde_json::Map::new();
        attrs.insert("POSITION".into(), json!(pos_acc));
        if !ctx.wiggle.is_empty() {
            let wa = glb_doc.append_f32_accessor(ctx.wiggle.as_flattened(), "VEC3", Some(34962), false);
            attrs.insert("_WIGGLE".into(), json!(wa));
        }
        if ctx.mesh.normals.len() == ctx.mesh.positions.len() {
            let n_flat: Vec<f32> = ctx.mesh.normals.iter().flat_map(|n| *n).collect();
            let n_acc = glb_doc.append_f32_accessor(&n_flat, "VEC3", Some(34962), false);
            attrs.insert("NORMAL".into(), json!(n_acc));
        }
        if ctx.mesh.uvs.len() == ctx.mesh.positions.len() {
            let u_flat: Vec<f32> = ctx.mesh.uvs.iter().flat_map(|u| *u).collect();
            let u_acc = glb_doc.append_f32_accessor(&u_flat, "VEC2", Some(34962), false);
            attrs.insert("TEXCOORD_0".into(), json!(u_acc));
        }
        // JOINTS_0
        let nb = bones.names.len();
        let j_acc = if nb <= 255 {
            let j8: Vec<[u8; 4]> = joints
                .iter()
                .map(|j| [j[0] as u8, j[1] as u8, j[2] as u8, j[3] as u8])
                .collect();
            glb_doc.append_u8_vec4_accessor(&j8, Some(34962))
        } else {
            glb_doc.append_u16_vec4_accessor(&joints, Some(34962))
        };
        attrs.insert("JOINTS_0".into(), json!(j_acc));
        let w_flat: Vec<f32> = weights.iter().flat_map(|w| *w).collect();
        let w_acc = glb_doc.append_f32_accessor(&w_flat, "VEC4", Some(34962), false);
        attrs.insert("WEIGHTS_0".into(), json!(w_acc));

        let idx_acc = glb_doc.append_u32_accessor(&ctx.mesh.indices, Some(34963));

        let mut prim = json!({"attributes": Value::Object(attrs), "indices": idx_acc, "mode": 4});
        if let Some(m) = mat_idx {
            prim["material"] = json!(m);
        }
        glb_doc.gltf["meshes"] = json!([{"name": mesh_name(object_name), "primitives": [prim]}]);

        let mut kids: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, &pb) in bones.parents.iter().enumerate() {
            if pb >= 0 {
                kids.entry(pb as usize).or_default().push(i);
            }
        }
        let mut nodes = Vec::with_capacity(nb + 1);
        for i in 0..nb {
            let mut n = json!({
                "name": bones.names[i],
                "translation": round3(bones.local_t[i], 6),
            });
            let q = bones.local_r[i];
            if (q[0]).abs() > 1e-9 || (q[1]).abs() > 1e-9 || (q[2]).abs() > 1e-9 || (q[3] - 1.0).abs() > 1e-9 {
                n["rotation"] = json!([round_n(q[0], 7), round_n(q[1], 7), round_n(q[2], 7), round_n(q[3], 7)]);
            }
            if let Some(ks) = kids.get(&i) {
                if !ks.is_empty() {
                    n["children"] = json!(ks);
                }
            }
            nodes.push(n);
        }
        // Inverse bind matrices (column-major): M^-1 = [R^T | -R^T h]
        let mut ibm_flat = Vec::with_capacity(nb * 16);
        for i in 0..nb {
            let rt = mat3_t(bones.rots[i]);
            let t_inv = mat3_mul_vec(rt, mul3(bones.heads[i], -1.0));
            // column-major 4x4
            ibm_flat.extend_from_slice(&[
                rt[0][0] as f32, rt[1][0] as f32, rt[2][0] as f32, 0.0,
                rt[0][1] as f32, rt[1][1] as f32, rt[2][1] as f32, 0.0,
                rt[0][2] as f32, rt[1][2] as f32, rt[2][2] as f32, 0.0,
                t_inv[0] as f32, t_inv[1] as f32, t_inv[2] as f32, 1.0,
            ]);
        }
        let ibm_acc = glb_doc.append_f32_accessor(&ibm_flat, "MAT4", None, false);
        glb_doc.gltf["skins"] = json!([{
            "name": "Armature",
            "joints": (0..nb).collect::<Vec<_>>(),
            "inverseBindMatrices": ibm_acc,
            "skeleton": 0,
        }]);
        let mesh_node = nodes.len();
        nodes.push(json!({"name": mesh_name(object_name), "mesh": 0, "skin": 0}));
        glb_doc.gltf["nodes"] = Value::Array(nodes);
        glb_doc.gltf["scenes"] = json!([{"name": "Scene", "nodes": [0, mesh_node]}]);

        let node_of_bone: HashMap<usize, usize> = (0..nb).map(|i| (i, i)).collect();
        let anims = append_clips_to_gltf(&mut glb_doc, &clips, &node_of_bone);
        let anim_names: Vec<String> = anims
            .iter()
            .filter_map(|a| a.get("name").and_then(|v| v.as_str()).map(|s| s.to_string()))
            .collect();
        if !anims.is_empty() {
            glb_doc.gltf["animations"] = Value::Array(anims);
        }
        let glb = glb_doc.into_bytes()?;
        let info = json!({
            "preset": RIG_PRESET,
            "mode": "skinned",
            "parts": doc.parts.len(),
            "notes": notes,
            "bone_count": nb,
            "bones": bones.names,
            "parents": bones.parents,
            "animations": anim_names,
            "has_wiggle": wiggle_active_verts > 0,
            "wiggle_active_verts": wiggle_active_verts,
        });
        Ok((glb, info))
    } else {
        // mode == "nodes": one node per part with pivot-local mesh
        let vp = vertex_parts(doc, ctx, &groups);
        wiggle_active_verts = 0;
        let mut meshes_json = Vec::new();
        let mut part_mesh: HashMap<usize, usize> = HashMap::new();
        for (i, p) in doc.parts.iter().enumerate() {
            let b = bones.main[&p.id];
            let rt = mat3_t(bones.rots[b]);
            let head = bones.heads[b];
            let mut local_tris = Vec::new();
            for f in &ctx.faces {
                if vp[f[0]] == i {
                    local_tris.push(*f);
                }
            }
            if local_tris.is_empty() {
                continue;
            }
            let mut v_remap: HashMap<usize, u32> = HashMap::new();
            let mut lpos = Vec::new();
            let mut lnrm = Vec::new();
            let mut luv = Vec::new();
            let mut lwiggle = Vec::new();
            let mut lidx = Vec::new();
            let has_nrm = ctx.mesh.normals.len() == ctx.mesh.positions.len();
            let has_uv = ctx.mesh.uvs.len() == ctx.mesh.positions.len();
            for f in local_tris {
                for vi in f {
                    let ni = *v_remap.entry(vi).or_insert_with(|| {
                        let id = (lpos.len() / 3) as u32;
                        if !ctx.wiggle.is_empty() {
                            lwiggle.push(ctx.wiggle[vi]);
                        }
                        let wp = ctx.verts[vi];
                        let lp = mat3_mul_vec(rt, sub3(wp, head));
                        lpos.extend_from_slice(&[lp[0] as f32, lp[1] as f32, lp[2] as f32]);
                        if has_nrm {
                            let wn = ctx.mesh.normals[vi];
                            let ln = mat3_mul_vec(rt, [wn[0] as f64, wn[1] as f64, wn[2] as f64]);
                            lnrm.extend_from_slice(&[ln[0] as f32, ln[1] as f32, ln[2] as f32]);
                        }
                        if has_uv {
                            luv.extend_from_slice(&ctx.mesh.uvs[vi]);
                        }
                        id
                    });
                    lidx.push(ni);
                }
            }
            let mut attrs = serde_json::Map::new();
            let pa = glb_doc.append_f32_accessor(&lpos, "VEC3", Some(34962), true);
            attrs.insert("POSITION".into(), json!(pa));
            if !lwiggle.is_empty() {
                wiggle_active_verts += super::rig3d::active_wiggle_verts(&lwiggle);
                let wa = glb_doc.append_f32_accessor(lwiggle.as_flattened(), "VEC3", Some(34962), false);
                attrs.insert("_WIGGLE".into(), json!(wa));
            }
            if has_nrm {
                let na = glb_doc.append_f32_accessor(&lnrm, "VEC3", Some(34962), false);
                attrs.insert("NORMAL".into(), json!(na));
            }
            if has_uv {
                let ua = glb_doc.append_f32_accessor(&luv, "VEC2", Some(34962), false);
                attrs.insert("TEXCOORD_0".into(), json!(ua));
            }
            let iacc = glb_doc.append_u32_accessor(&lidx, Some(34963));
            let mut prim = json!({"attributes": Value::Object(attrs), "indices": iacc, "mode": 4});
            if let Some(m) = mat_idx {
                prim["material"] = json!(m);
            }
            part_mesh.insert(i, meshes_json.len());
            meshes_json.push(json!({"name": format!("{}_Mesh", p.name), "primitives": [prim]}));
        }
        glb_doc.gltf["meshes"] = Value::Array(meshes_json);

        let mut main_bones = vec![0usize];
        for p in ordered_parts(doc) {
            main_bones.push(bones.main[&p.id]);
        }
        let node_of_bone: HashMap<usize, usize> = main_bones
            .iter()
            .enumerate()
            .map(|(k, &b)| (b, k))
            .collect();
        let mut kids: HashMap<usize, Vec<usize>> = HashMap::new();
        for &b in &main_bones[1..] {
            let mut pb = bones.parents[b];
            while pb > 0 && !node_of_bone.contains_key(&(pb as usize)) {
                pb = bones.parents[pb as usize];
            }
            kids.entry(node_of_bone[&(pb.max(0) as usize)])
                .or_default()
                .push(node_of_bone[&b]);
        }
        let mut nodes = Vec::with_capacity(main_bones.len());
        for (ni, &b) in main_bones.iter().enumerate() {
            let mut n = json!({
                "name": bones.names[b],
                "translation": round3(bones.local_t[b], 6),
            });
            let q = bones.local_r[b];
            if q[0].abs() > 1e-9 || q[1].abs() > 1e-9 || q[2].abs() > 1e-9 || (q[3] - 1.0).abs() > 1e-9 {
                n["rotation"] = json!([round_n(q[0], 7), round_n(q[1], 7), round_n(q[2], 7), round_n(q[3], 7)]);
            }
            if let Some(ref pid) = bones.part_of[b] {
                if let Some(pi) = doc.parts.iter().position(|p| &p.id == pid) {
                    if let Some(&mi) = part_mesh.get(&pi) {
                        n["mesh"] = json!(mi);
                    }
                }
            }
            if let Some(ks) = kids.get(&ni) {
                if !ks.is_empty() {
                    n["children"] = json!(ks);
                }
            }
            nodes.push(n);
        }
        glb_doc.gltf["nodes"] = Value::Array(nodes);
        glb_doc.gltf["scenes"] = json!([{"name": "Scene", "nodes": [0]}]);

        let anims = append_clips_to_gltf(&mut glb_doc, &clips, &node_of_bone);
        let anim_names: Vec<String> = anims
            .iter()
            .filter_map(|a| a.get("name").and_then(|v| v.as_str()).map(|s| s.to_string()))
            .collect();
        if !anims.is_empty() {
            glb_doc.gltf["animations"] = Value::Array(anims);
        }
        if doc.parts.iter().any(|p| bones.chains[&p.id].len() > 1) {
            notes.push("Node export: chain bones collapse to one rigid node per part (antennas sway as one piece).".into());
        }
        let glb = glb_doc.into_bytes()?;
        let node_names: Vec<String> = main_bones.iter().map(|&b| bones.names[b].clone()).collect();
        let info = json!({
            "preset": RIG_PRESET,
            "mode": "nodes",
            "parts": doc.parts.len(),
            "notes": notes,
            "bone_count": 0,
            "node_count": main_bones.len(),
            "nodes": node_names,
            "bones": [],
            "parents": [],
            "animations": anim_names,
            "has_wiggle": wiggle_active_verts > 0,
            "wiggle_active_verts": wiggle_active_verts,
        });
        Ok((glb, info))
    }
}

#[derive(Serialize)]
pub struct ComponentMotionTracks {
    pub name: String,
    pub fps: f32,
    pub joints: std::collections::BTreeMap<String, crate::anim3d::UnifiedJointTrack>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub root: Option<Vec<[f32; 3]>>,
}

pub fn component_motion_tracks(
    doc: &PartsDoc,
    ctx: &MeshContext,
    clip_id: &str,
) -> Result<ComponentMotionTracks, String> {
    if !CLIP_IDS.contains(&clip_id) {
        return Err(format!("Unknown prop preset '{}'.", clip_id));
    }
    let groups = part_groups(doc, ctx)?;
    let bones = build_bones(doc, ctx, &groups);
    let (clips, _notes) = build_clips(doc, &bones, ctx, &[clip_id.to_string()], doc.toon, false);
    let built = clips
        .into_iter()
        .next()
        .ok_or_else(|| format!("Preset '{}' could not be built for these parts.", clip_id))?;

    let mut joints: std::collections::BTreeMap<String, crate::anim3d::UnifiedJointTrack> =
        std::collections::BTreeMap::new();
    let mut root_track: Option<Vec<[f32; 3]>> = None;

    for (bi, tr) in built.tracks {
        let Some(bname) = bones.names.get(bi) else { continue };
        let rq = bones.local_r.get(bi).copied().unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let rq_inv = [-rq[0], -rq[1], -rq[2], rq[3]];
        let rt = bones.local_t.get(bi).copied().unwrap_or([0.0, 0.0, 0.0]);

        let r: Vec<[f32; 4]> = tr
            .rot
            .map(|qs| {
                qs.into_iter()
                    .map(|q| {
                        // Convert absolute local bone rotation back to local_delta: q_delta = q_rest^-1 * q
                        let d = [
                            rq_inv[3] * q[0] + rq_inv[0] * q[3] + rq_inv[1] * q[2] - rq_inv[2] * q[1],
                            rq_inv[3] * q[1] - rq_inv[0] * q[2] + rq_inv[1] * q[3] + rq_inv[2] * q[0],
                            rq_inv[3] * q[2] + rq_inv[0] * q[1] - rq_inv[1] * q[0] + rq_inv[2] * q[3],
                            rq_inv[3] * q[3] - rq_inv[0] * q[0] - rq_inv[1] * q[1] - rq_inv[2] * q[2],
                        ];
                        [d[0] as f32, d[1] as f32, d[2] as f32, d[3] as f32]
                    })
                    .collect()
            })
            .unwrap_or_default();

        let t: Option<Vec<[f32; 3]>> = tr.trans.map(|ts| {
            ts.into_iter()
                .map(|v| [(v[0] - rt[0]) as f32, (v[1] - rt[1]) as f32, (v[2] - rt[2]) as f32])
                .collect()
        });

        let s: Option<Vec<[f32; 3]>> = tr.scale.map(|ss| {
            ss.into_iter()
                .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
                .collect()
        });

        if bi == 0 && t.is_some() {
            root_track = t;
            if !r.is_empty() || s.is_some() {
                joints.insert(bname.clone(), crate::anim3d::UnifiedJointTrack { r, t: None, s });
            }
        } else if !r.is_empty() || t.is_some() || s.is_some() {
            joints.insert(bname.clone(), crate::anim3d::UnifiedJointTrack { r, t, s });
        }
    }

    let fps = if built.times.len() > 1 {
        let dt = (built.times[built.times.len() - 1] - built.times[0])
            / (built.times.len() - 1) as f64;
        if dt > 1e-4 { (1.0 / dt).round() as f32 } else { 30.0 }
    } else {
        30.0
    };
    Ok(ComponentMotionTracks { name: built.name, fps, joints, root: root_track })
}

/// Materialize a built-in prop preset clip as a UnifiedClip in local-delta space.
pub fn build_prop_preset_unified_clip(
    doc: &PartsDoc,
    ctx: &MeshContext,
    clip_id: &str,
) -> Result<crate::anim3d::UnifiedClip, String> {
    let ComponentMotionTracks { name, fps, joints, root } = component_motion_tracks(doc, ctx, clip_id)?;
    let mut uclip = crate::anim3d::UnifiedClip {
        id: clip_id.to_string(),
        name,
        space: "local_delta".to_string(),
        fps,
        stepped_fps: None,
        play: "loop".to_string(),
        loop_clip: true,
        in_place: false,
        source: "preset".to_string(),
        duration: 0.0,
        joints,
        root,
        meta: json!({"core": {"preset": clip_id}}),
    };
    uclip.duration = uclip.computed_duration();
    Ok(uclip)
}

// ======================================================================================
// Built-in offline shape-and-place part naming (Q5)
// ======================================================================================

#[derive(Serialize)]
pub struct ComponentBounds {
    pub id: String,
    pub role: String,
    pub root: bool,
    pub center: [f64; 3],
    pub extent: [f64; 3],
}

pub fn component_name_bounds(doc: &PartsDoc, ctx: &MeshContext) -> Result<([f64; 3], [f64; 3], Vec<ComponentBounds>), String> {
    let groups = part_groups(doc, ctx)?;
    let mut overall_min = [f64::INFINITY; 3];
    let mut overall_max = [f64::NEG_INFINITY; 3];
    for p in &ctx.mesh.positions {
        for k in 0..3 {
            let v = p[k] as f64;
            if v < overall_min[k] { overall_min[k] = v; }
            if v > overall_max[k] { overall_max[k] = v; }
        }
    }
    let mut bounds = Vec::with_capacity(doc.parts.len());
    for (pi, part) in doc.parts.iter().enumerate() {
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        let mut any = false;
        if let Some(tris) = groups.get(pi) {
            for &ti in tris {
                let base = ti * 3;
                if base + 2 < ctx.mesh.indices.len() {
                    for k in 0..3 {
                        let vi = ctx.mesh.indices[base + k] as usize;
                        if let Some(p) = ctx.mesh.positions.get(vi) {
                            any = true;
                            for a in 0..3 {
                                let v = p[a] as f64;
                                if v < bmin[a] { bmin[a] = v; }
                                if v > bmax[a] { bmax[a] = v; }
                            }
                        }
                    }
                }
            }
        }
        let (cx, cy, cz, ext) = if any {
            (
                0.5 * (bmin[0] + bmax[0]),
                0.5 * (bmin[1] + bmax[1]),
                0.5 * (bmin[2] + bmax[2]),
                [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]],
            )
        } else {
            (part.pivot[0], part.pivot[1], part.pivot[2], [0.0, 0.0, 0.0])
        };

        bounds.push(ComponentBounds {
            id: part.id.clone(), role: part.role.clone(), root: part.parent.is_none(),
            center: [cx, cy, cz], extent: ext,
        });
    }
    Ok((overall_min, overall_max, bounds))
}

/// Suggest clean human names for parts using geometry and role.
pub fn suggest_part_names(doc: &PartsDoc, ctx: &MeshContext) -> Result<HashMap<String, String>, String> {
    let (overall_min, overall_max, bounds) = component_name_bounds(doc, ctx)?;
    let center = std::array::from_fn::<_, 3, _>(|k| 0.5 * (overall_min[k] + overall_max[k]));
    let span = std::array::from_fn::<_, 3, _>(|k| (overall_max[k] - overall_min[k]).max(1e-4));
    struct PartGeom {
        id: String,
        base: String,
        cx: f64,
        cy: f64,
        cz: f64,
        is_root: bool,
    }
    let mut geoms = Vec::with_capacity(bounds.len());
    for part in bounds {
        let [cx, cy, cz] = part.center;
        let ext = part.extent;
        let is_root = part.root;
        let rel_y = (cy - overall_min[1]) / span[1];
        let max_ext = ext[0].max(ext[1]).max(ext[2]).max(1e-4);
        let min_ext = ext[0].min(ext[1]).min(ext[2]).max(1e-4);
        let slender = max_ext / min_ext > 2.6;

        let base = if is_root {
            "Body".to_string()
        } else {
            match part.role.as_str() {
                "wheel" => "Wheel".to_string(),
                "turret" => "Turret".to_string(),
                "barrel" => "Barrel".to_string(),
                "lid" => "Lid".to_string(),
                "door" => "Door".to_string(),
                "rotor" => "Rotor".to_string(),
                "antenna" | "sway" => "Antenna".to_string(),
                "hinge" => "Hinge".to_string(),
                _ => {
                    // Shape-and-place fallback when role is still/rigid
                    if rel_y < 0.28 && (cx - center[0]).abs() > span[0] * 0.18 && ext[1] > ext[0] * 0.6 {
                        "Wheel".to_string()
                    } else if slender && ext[2] == max_ext && rel_y > 0.45 {
                        "Barrel".to_string()
                    } else if slender && ext[1] == max_ext && rel_y > 0.6 {
                        "Antenna".to_string()
                    } else if rel_y > 0.65 && (cx - center[0]).abs() < span[0] * 0.2 {
                        "Top".to_string()
                    } else {
                        "Part".to_string()
                    }
                }
            }
        };
        geoms.push(PartGeom { id: part.id.clone(), base, cx, cy, cz, is_root });
    }

    // Group by base name to add positional suffixes (FL/FR/RL/RR, L/R, Front/Back, Top/Bottom).
    let mut by_base: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, g) in geoms.iter().enumerate() {
        by_base.entry(g.base.clone()).or_default().push(i);
    }

    let mut out: HashMap<String, String> = HashMap::new();
    let mut used: HashSet<String> = HashSet::new();
    for (base, idxs) in by_base {
        if idxs.len() == 1 {
            let g = &geoms[idxs[0]];
            let mut nm = base.clone();
            if !g.is_root && base == "Door" {
                let dx = g.cx - center[0];
                if dx.abs() > span[0] * 0.12 {
                    nm = format!("{} {}", base, if dx > 0.0 { "L" } else { "R" });
                }
            }
            used.insert(nm.clone());
            out.insert(g.id.clone(), nm);
            continue;
        }
        // Multiple parts share the same base name: assign spatial tags from position.
        for &i in &idxs {
            let g = &geoms[i];
            let dx = g.cx - center[0];
            let dz = g.cz - center[2];
            let dy = g.cy - center[1];
            let lr = if dx > span[0] * 0.08 {
                "L"
            } else if dx < -span[0] * 0.08 {
                "R"
            } else {
                ""
            };
            let fb = if dz > span[2] * 0.08 {
                "F"
            } else if dz < -span[2] * 0.08 {
                "R"
            } else {
                ""
            };
            let candidate = if !fb.is_empty() && !lr.is_empty() {
                format!("{} {}{}", base, fb, lr)
            } else if !lr.is_empty() {
                format!("{} {}", base, lr)
            } else if !fb.is_empty() {
                format!("{} {}", base, if fb == "F" { "Front" } else { "Back" })
            } else if dy > span[1] * 0.08 {
                format!("{} Top", base)
            } else if dy < -span[1] * 0.08 {
                format!("{} Bottom", base)
            } else {
                base.clone()
            };
            let mut final_name = candidate.clone();
            let mut n = 2usize;
            while used.contains(&final_name) {
                final_name = format!("{} {}", candidate, n);
                n += 1;
            }
            used.insert(final_name.clone());
            out.insert(g.id.clone(), final_name);
        }
    }
    Ok(out)
}

// ======================================================================================
// PARTS.txt generator
// ======================================================================================

fn axis_name(v: [f64; 3]) -> String {
    let mut k = 0usize;
    if v[1].abs() > v[k].abs() { k = 1; }
    if v[2].abs() > v[k].abs() { k = 2; }
    if v[k].abs() > 0.999 {
        let sgn = if v[k] < 0.0 { "-" } else { "+" };
        let ax = ["X", "Y", "Z"][k];
        format!("{}{}", sgn, ax)
    } else {
        format!("({:.3}, {:.3}, {:.3})", v[0], v[1], v[2])
    }
}

fn vec_godot(v: [f64; 3]) -> String {
    let r = [v[0].round() as i32, v[1].round() as i32, v[2].round() as i32];
    let exact = (0..3).all(|k| (v[k] - r[k] as f64).abs() < 1e-6);
    if exact {
        match r {
            [1, 0, 0] => return "Vector3.RIGHT".into(),
            [-1, 0, 0] => return "Vector3.LEFT".into(),
            [0, 1, 0] => return "Vector3.UP".into(),
            [0, -1, 0] => return "Vector3.DOWN".into(),
            [0, 0, 1] => return "Vector3.BACK".into(),
            [0, 0, -1] => return "Vector3.FORWARD".into(),
            _ => {}
        }
    }
    format!("Vector3({:.4}, {:.4}, {:.4})", v[0], v[1], v[2])
}

fn vec_unity(v: [f64; 3]) -> String {
    let u = [v[0], -v[1], -v[2]];
    let r = [u[0].round() as i32, u[1].round() as i32, u[2].round() as i32];
    let exact = (0..3).all(|k| (u[k] - r[k] as f64).abs() < 1e-6);
    if exact {
        match r {
            [1, 0, 0] => return "Vector3.right".into(),
            [-1, 0, 0] => return "Vector3.left".into(),
            [0, 1, 0] => return "Vector3.up".into(),
            [0, -1, 0] => return "Vector3.down".into(),
            [0, 0, 1] => return "Vector3.forward".into(),
            [0, 0, -1] => return "Vector3.back".into(),
            _ => {}
        }
    }
    format!("new Vector3({:.4}f, {:.4}f, {:.4}f)", u[0], u[1], u[2])
}

pub fn parts_txt(
    doc: &PartsDoc,
    ctx: &MeshContext,
    mode: &str,
    info: Option<&Value>,
    object_name: &str,
) -> String {
    let groups = part_groups(doc, ctx).unwrap_or_default();
    let bones = build_bones(doc, ctx, &groups);
    let by_id: HashMap<&str, &PartEntry> = doc.parts.iter().map(|p| (p.id.as_str(), p)).collect();
    let mut lines = Vec::new();
    let title = if object_name.is_empty() { "Prop" } else { object_name };
    let hdr = format!("PARTS - {}", title);
    lines.push("=".repeat(hdr.len()));
    lines.insert(0, hdr);
    lines.push(String::new());
    let rig_desc = match mode {
        "skinned" => "skinned (one bone per part)",
        "nodes" => "node per part",
        _ => "static (no parts)",
    };
    lines.push(format!("Rig: {}", rig_desc));
    lines.push("Space: Y up, ground at Y = 0, front faces +Z, metres. Angles in degrees, positive = the".into());
    lines.push("listed axis by the right-hand rule (glTF / Godot). Unity axes are converted below.".into());
    lines.push(String::new());
    lines.push("Tree".into());
    lines.push("----".into());
    lines.push(if mode != "static" { "Root  (ground origin)" } else { "(static: one mesh)" }.into());

    fn walk(doc: &PartsDoc, by_id: &HashMap<&str, &PartEntry>, pid: &str, depth: usize, out: &mut Vec<String>) {
        if let Some(&p) = by_id.get(pid) {
            out.push(format!("{}{}  [{}]", "  ".repeat(depth), p.name, role_label(&p.role)));
            for q in &doc.parts {
                if q.parent.as_deref() == Some(pid) {
                    walk(doc, by_id, &q.id, depth + 1, out);
                }
            }
        }
    }
    walk(doc, &by_id, &doc.root, 1, &mut lines);
    lines.push(String::new());
    lines.push("Parts".into());
    lines.push("-----".into());
    for p in ordered_parts(doc) {
        let b = bones.main[&p.id];
        let la = bones.local_axes[b];
        let par_name = p
            .parent
            .as_deref()
            .and_then(|pid| by_id.get(pid))
            .map(|x| x.name.as_str())
            .unwrap_or("Root");
        lines.push(p.name.clone());
        lines.push(format!("  role: {}   parent: {}", p.role, par_name));
        lines.push(format!(
            "  pivot: ({:.3}, {:.3}, {:.3})   axis: {} ({})",
            p.pivot[0], p.pivot[1], p.pivot[2], axis_name(p.axis), p.axis_preset
        ));
        if matches!(p.role.as_str(), "wheel" | "rotor" | "track") {
            lines.push(format!("  speed: {} rpm", p.limits.rpm));
        } else if p.role != "root" {
            lines.push(format!("  limits: {} .. {} deg", p.limits.min, p.limits.max));
        }
        let rest_id = mat3_close_id(bones.rots[b], 1e-9);
        if mode == "skinned" {
            let ch: Vec<&str> = bones.chains[&p.id]
                .iter()
                .map(|&x| bones.names[x].as_str())
                .collect();
            let extra = if ch.len() > 1 {
                format!("  (+ chain: {})", ch[1..].join(", "))
            } else {
                String::new()
            };
            lines.push(format!("  bone: {}{}", ch[0], extra));
        } else if mode == "nodes" {
            lines.push(format!("  node: {}", p.name));
        }
        lines.push(format!(
            "  rotate about local {}{}",
            axis_name(la),
            if rest_id {
                "  (rest rotation = identity)"
            } else {
                "  (rest rotation tilts this axis onto the part axis; multiply by the rest)"
            }
        ));
        if p.role == "track" {
            lines.push("  track: give the track its own material in-engine and scroll its UV offset (not baked: the atlas can't scroll)".into());
        }
    }
    lines.push(String::new());
    if let Some(inf) = info {
        if let Some(anims) = inf.get("animations").and_then(|v| v.as_array()) {
            let names: Vec<&str> = anims.iter().filter_map(|x| x.as_str()).collect();
            if !names.is_empty() {
                lines.push(format!("Clips: {}", names.join(", ")));
                lines.push(String::new());
            }
        }
        if let Some(ns) = inf.get("notes").and_then(|v| v.as_array()) {
            let mut any = false;
            for n in ns {
                if let Some(s) = n.as_str() {
                    lines.push(format!("Note: {}", s));
                    any = true;
                }
            }
            if any {
                lines.push(String::new());
            }
        }
    }

    let tur = doc
        .parts
        .iter()
        .find(|p| p.role == "turret")
        .or_else(|| doc.parts.iter().find(|p| p.role != "root"))
        .unwrap_or(&doc.parts[0]);
    let tb = bones.main[&tur.id];
    let la = bones.local_axes[tb];
    let mut path_parts = Vec::new();
    let mut cur = Some(tur);
    while let Some(c) = cur {
        path_parts.push(c.name.as_str());
        cur = c.parent.as_deref().and_then(|pid| by_id.get(pid).copied());
    }
    path_parts.reverse();
    let upath = if mode != "static" {
        format!("Root/{}", path_parts.join("/"))
    } else {
        path_parts.first().copied().unwrap_or("Prop").to_string()
    };
    let sec = format!("Rotate {} from a script", tur.name);
    lines.push("-".repeat(sec.len()));
    lines.insert(lines.len() - 1, sec);
    match mode {
        "skinned" => {
            lines.push("Godot 4 (GDScript, on the imported scene; Skeleton3D path may differ):".into());
            lines.push("  var skel := find_child(\"Skeleton3D\") as Skeleton3D".into());
            lines.push(format!(
                "  skel.set_bone_pose_rotation(skel.find_bone(\"{}\"), Quaternion({}, deg_to_rad(angle)))",
                tur.name,
                vec_godot(la)
            ));
            lines.push("Unity (C#, glTFast / UnityGLTF import):".into());
            lines.push(format!("  var t = transform.Find(\"{}\");", upath));
            lines.push(format!("  t.localRotation = Quaternion.AngleAxis(angle, {});", vec_unity(la)));
        }
        "nodes" => {
            lines.push("Godot 4 (GDScript):".into());
            lines.push(format!("  var n: Node3D = find_child(\"{}\")", tur.name));
            lines.push(format!("  n.quaternion = Quaternion({}, deg_to_rad(angle))", vec_godot(la)));
            lines.push("Unity (C#, glTFast / UnityGLTF import):".into());
            lines.push(format!("  var t = transform.Find(\"{}\");", upath));
            lines.push(format!("  t.localRotation = Quaternion.AngleAxis(angle, {});", vec_unity(la)));
        }
        _ => {
            lines.push("Static export: no parts to rotate. Choose Rig: Skinned or Nodes.".into());
        }
    }
    if mode != "static" && !mat3_close_id(bones.rots[tb], 1e-9) {
        lines.push("(This part's rest rotation isn't identity: multiply the rest rotation by the above.)".into());
    }
    lines.push(String::new());
    lines.join("\n")
}

// ======================================================================================
// Session glue & public API functions
// ======================================================================================

pub fn parts_path(odir: &Path) -> PathBuf {
    odir.join(PARTS_FILE)
}

/// Decode `PartsDoc` from JSON UTF-8 bytes (pure, zero disk I/O).
pub fn decode_doc_bytes(json_bytes: &[u8]) -> Option<PartsDoc> {
    let doc: PartsDoc = serde_json::from_slice(json_bytes).ok()?;
    if doc.parts.is_empty() {
        None
    } else {
        Some(doc)
    }
}

/// Encode `PartsDoc` to pretty-printed JSON UTF-8 bytes (pure, zero disk I/O).
pub fn encode_doc_bytes(doc: &PartsDoc) -> Result<Vec<u8>, crate::error::KernelError> {
    serde_json::to_vec_pretty(doc).map_err(|e| crate::error::KernelError::internal(e.to_string()))
}

pub fn load_doc(odir: &Path) -> Option<PartsDoc> {
    let p = parts_path(odir);
    let bytes = fs::read(&p).ok()?;
    decode_doc_bytes(&bytes)
}

pub fn save_doc(odir: &Path, doc: &PartsDoc) -> Result<(), String> {
    let _ = fs::create_dir_all(odir);
    let val = serde_json::to_value(doc).map_err(|e| e.to_string())?;
    atomic_write_json(&parts_path(odir), &val)
}

/// The choices every parts payload carries: roles, axis presets, role defaults, clip library and
/// export modes (the `/props/parts` answer's fixed fields).
pub fn parts_choices() -> serde_json::Map<String, Value> {
    let role_defs: serde_json::Map<String, Value> = ROLES
        .iter()
        .map(|&r| {
            let d = role_default(r);
            (
                r.to_string(),
                json!({"axis_preset": d.axis_preset, "min": d.min, "max": d.max, "rpm": d.rpm, "chain": d.chain}),
            )
        })
        .collect();
    let mut m = serde_json::Map::new();
    m.insert("roles".into(), json!(ROLES.iter().map(|&r| json!({"id": r, "label": role_label(r)})).collect::<Vec<_>>()));
    m.insert("axis_presets".into(), json!(AXIS_PRESETS));
    m.insert("role_defaults".into(), Value::Object(role_defs));
    m.insert(
        "clip_library".into(),
        json!(CLIPS.iter().map(|c| json!({"id": c.id, "label": c.label, "names": c.names, "hint": c.hint})).collect::<Vec<_>>()),
    );
    m.insert("export_modes".into(), json!(EXPORT_MODES));
    m
}

/// The doc's fields of the `/props/parts` answer: the parts (without anchors, with their bones,
/// bone axis, rest_identity and tip), root, clips, toon, export_mode, guess_roles, the model's
/// box and available_clips.
pub fn parts_doc_payload(doc: &PartsDoc, ctx: &MeshContext) -> serde_json::Map<String, Value> {
    let groups = part_groups(doc, ctx).ok();
    let bones = groups.as_ref().map(|g| build_bones(doc, ctx, g));
    let mut parts_out = Vec::with_capacity(doc.parts.len());
    for p in &doc.parts {
        let mut pv = serde_json::to_value(p).unwrap_or(Value::Null);
        if let Some(m) = pv.as_object_mut() {
            m.remove("anchors");
            if let Some(ref b) = bones {
                if let Some(&bi) = b.main.get(&p.id) {
                    let bnames: Vec<String> = b.chains[&p.id].iter().map(|&x| b.names[x].clone()).collect();
                    m.insert("bones".into(), json!(bnames));
                    m.insert("bone_axis_local".into(), json!(round3(b.local_axes[bi], 5)));
                    m.insert("rest_identity".into(), json!(mat3_close_id(b.rots[bi], 1e-9)));
                    if let Some(&tip) = b.tips.get(&p.id) {
                        m.insert("tip".into(), json!(round3(tip, 5)));
                    }
                }
            }
        }
        parts_out.push(pv);
    }
    let mut m = serde_json::Map::new();
    m.insert("parts".into(), Value::Array(parts_out));
    m.insert("root".into(), json!(doc.root));
    m.insert("clips".into(), json!(doc.clips));
    m.insert("toon".into(), json!(doc.toon));
    m.insert("export_mode".into(), json!(doc.export_mode));
    m.insert("guess_roles".into(), json!(doc.guess_roles));
    m.insert(
        "model".into(),
        json!({
            "bbox": [round3(ctx.lo, 4), round3(ctx.hi, 4)],
            "diag": round_n(ctx.diag, 5),
            "height": round_n(ctx.height, 5),
        }),
    );
    m.insert("available_clips".into(), available_clips(doc));
    m
}

pub fn available_clips(doc: &PartsDoc) -> Value {
    let active_roles: HashSet<&str> = doc
        .parts
        .iter()
        .filter(|p| p.axis_preset != "fixed" || p.role == "root")
        .map(|p| p.role.as_str())
        .collect();
    json!({
        "idle": true,
        "drive": active_roles.contains("wheel") || active_roles.contains("rotor") || active_roles.contains("track"),
        "turret_sweep": active_roles.contains("turret") || active_roles.contains("barrel"),
        "fire": active_roles.contains("barrel"),
        "open_close": active_roles.contains("lid") || active_roles.contains("door"),
        "spin": true,
        "wave": active_roles.contains("antenna"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_mesh(lo: [f32; 3], hi: [f32; 3]) -> MeshData {
        let [x0, y0, z0] = lo;
        let [x1, y1, z1] = hi;
        let positions = vec![
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ];
        let indices = vec![
            0, 2, 1, 0, 3, 2, // -z
            4, 5, 6, 4, 6, 7, // +z
            0, 1, 5, 0, 5, 4, // -y
            3, 7, 6, 3, 6, 2, // +y
            0, 4, 7, 0, 7, 3, // -x
            1, 2, 6, 1, 6, 5, // +x
        ];
        MeshData {
            positions,
            normals: vec![[0.0, 1.0, 0.0]; 8],
            uvs: vec![[0.5, 0.5]; 8],
            indices,
            texture_png: None,
            alpha_cutout: false,
        }
    }

    fn merge_meshes(a: MeshData, b: MeshData) -> MeshData {
        let off = a.positions.len() as u32;
        let mut out = a;
        out.positions.extend(b.positions);
        out.normals.extend(b.normals);
        out.uvs.extend(b.uvs);
        out.indices.extend(b.indices.into_iter().map(|i| i + off));
        out
    }

    #[test]
    fn test_detect_bake_and_parts_txt() {
        // Box chest base + lid sitting cleanly on top
        let base = box_mesh([-0.4, 0.0, -0.25], [0.4, 0.4, 0.25]);
        let lid = box_mesh([-0.4, 0.405, -0.25], [0.4, 0.65, 0.25]);
        let mesh = merge_meshes(base, lid);
        let ctx = MeshContext::from_mesh(mesh, 0.03, 0.04).unwrap();
        assert_eq!(ctx.ncomp, 2);

        let doc = detect_parts(&ctx, "Chest", None, Some(true));
        assert_eq!(doc.parts.len(), 2);
        assert!(doc.parts.iter().any(|p| p.role == "lid"));

        let (glb_sk, info_sk) = bake_prop_glb(&ctx, &doc, "skinned", None, Some(true), "Chest").unwrap();
        assert_eq!(&glb_sk[0..4], b"glTF");
        assert!(info_sk["bone_count"].as_u64().unwrap() >= 3);

        let (glb_nd, info_nd) = bake_prop_glb(&ctx, &doc, "nodes", None, Some(true), "Chest").unwrap();
        assert_eq!(&glb_nd[0..4], b"glTF");
        assert!(info_nd["node_count"].as_u64().unwrap() >= 3);

        let txt = parts_txt(&doc, &ctx, "skinned", Some(&info_sk), "Chest");
        assert!(txt.contains("PARTS - Chest"));
        assert!(txt.contains("Godot 4"));
        assert!(txt.contains("Unity"));
    }

    /// A body with six equal blocks on top: groups of equal area, the case that came out in a
    /// different order on every run while the groups were collected from a `HashMap`.
    fn body_with_equal_blocks() -> MeshData {
        let mut mesh = box_mesh([-1.0, 0.0, -0.5], [1.0, 0.5, 0.5]);
        for k in 0..6 {
            // dyadic coordinates, so the six areas are exactly equal
            let x = -0.875 + 0.25 * k as f32;
            mesh = merge_meshes(mesh, box_mesh([x, 0.50390625, -0.125], [x + 0.125, 0.75, 0.125]));
        }
        mesh
    }

    #[test]
    fn test_reconcile_keeps_clips_toon_and_export_mode() {
        let chest = |lid_top: f32| {
            let base = box_mesh([-0.4, 0.0, -0.25], [0.4, 0.4, 0.25]);
            let lid = box_mesh([-0.4, 0.405, -0.25], [0.4, lid_top, 0.25]);
            MeshContext::from_mesh(merge_meshes(base, lid), 0.03, 0.04).unwrap()
        };
        let mut doc = detect_parts(&chest(0.65), "Chest", None, Some(true));
        assert!(doc.clips.contains(&"idle".to_string()));
        doc.clips = vec!["open_close".to_string()];
        doc.toon = false;
        doc.export_mode = "nodes".to_string();

        let (kept, changed) = reconcile(&doc, &chest(0.8), "Chest");
        assert!(changed);
        assert_eq!(kept.clips, ["open_close"]);
        assert!(!kept.toon);
        assert_eq!(kept.export_mode, "nodes");
    }

    #[test]
    fn test_part_order_is_detection_order() {
        let docs: Vec<String> = (0..8)
            .map(|_| {
                let ctx = MeshContext::from_mesh(body_with_equal_blocks(), 0.03, 0.04).unwrap();
                let doc = detect_parts(&ctx, "Rack", None, Some(false));
                serde_json::to_string(&doc).unwrap()
            })
            .collect();
        assert!(docs.iter().all(|d| d == &docs[0]), "detect_parts differs between runs");

        // Equal blocks keep the order they have in the mesh (here left to right), and the ids,
        // names and bones follow it.
        let ctx = MeshContext::from_mesh(body_with_equal_blocks(), 0.03, 0.04).unwrap();
        let doc = detect_parts(&ctx, "Rack", None, Some(false));
        assert_eq!(doc.parts.len(), 7);
        let ids: Vec<&str> = doc.parts.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, ["p0", "p1", "p2", "p3", "p4", "p5", "p6"]);
        let xs: Vec<f64> = doc.parts[1..].iter().map(|p| p.stats.center[0]).collect();
        assert!(xs.windows(2).all(|w| w[0] < w[1]), "blocks out of mesh order: {:?}", xs);
        let names: Vec<&str> = doc.parts[1..].iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["Part_1", "Part_2", "Part_3", "Part_4", "Part_5", "Part_6"]);

        // A split of the same mesh merged into one part gives the same order on every run too.
        let merged: Vec<String> = (0..4)
            .map(|_| {
                let ctx = MeshContext::from_mesh(body_with_equal_blocks(), 0.03, 0.04).unwrap();
                let mut d = detect_parts(&ctx, "Rack", None, Some(false));
                let ids: Vec<String> = d.parts[1..].iter().map(|p| p.id.clone()).collect();
                merge_parts(&mut d, &ctx, &ids, None).unwrap();
                let into = d.parts.iter().find(|p| p.id != d.root).unwrap().id.clone();
                split_part(&mut d, &ctx, &into, "Rack").unwrap();
                serde_json::to_string(&d).unwrap()
            })
            .collect();
        assert!(merged.iter().all(|d| d == &merged[0]), "split_part differs between runs");
    }

    #[test]
    fn test_kabsch_translation_and_rotation() {
        let a = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]];
        // 90 deg about Y + translate (2, 3, -1)
        let b: Vec<[f64; 3]> = a.iter().map(|p| [p[2] + 2.0, p[1] + 3.0, -p[0] - 1.0]).collect();
        let m = kabsch_rigid_fit(&a, &b);
        for (pa, pb) in a.iter().zip(b.iter()) {
            let x = m[0][0] * pa[0] + m[0][1] * pa[1] + m[0][2] * pa[2] + m[0][3];
            let y = m[1][0] * pa[0] + m[1][1] * pa[1] + m[1][2] * pa[2] + m[1][3];
            let z = m[2][0] * pa[0] + m[2][1] * pa[1] + m[2][2] * pa[2] + m[2][3];
            assert!((x - pb[0]).abs() < 1e-6);
            assert!((y - pb[1]).abs() < 1e-6);
            assert!((z - pb[2]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_parts_pure_bytes_encode_decode_and_follow_mesh_edit() {
        let mesh = body_with_equal_blocks();
        let glb = crate::glb_io::save_glb(&mesh).unwrap();
        let ctx = MeshContext::from_glb_bytes(&glb, 0.03, 0.04).unwrap();
        let doc = detect_parts(&ctx, "Rack", None, Some(false));
        let json_bytes = encode_doc_bytes(&doc).unwrap();
        let decoded = decode_doc_bytes(&json_bytes).unwrap();
        assert_eq!(decoded.parts.len(), doc.parts.len());

        // Translate all vertices +0.5 on Y -> follow_mesh_edit_bytes updates doc bytes
        let shifted: Vec<[f32; 3]> = mesh
            .positions
            .iter()
            .map(|p| [p[0], p[1] + 0.5, p[2]])
            .collect();
        let updated_bytes = follow_mesh_edit_bytes(&json_bytes, &glb, &shifted)
            .unwrap()
            .expect("shifted mesh should update parts");
        let updated = decode_doc_bytes(&updated_bytes).unwrap();
        assert!((updated.parts[0].pivot[1] - (doc.parts[0].pivot[1] + 0.5)).abs() < 1e-3);
    }
}
