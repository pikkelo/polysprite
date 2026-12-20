//! Pure-Rust Ramp-Aware Palette Tuner & Palette Editor engine.
//!
//! Turns a flat palette into hue-family ramps (dark -> light), supports per-ramp
//! level counts (Ward merge with `keep_extremes` pinning / widest-SSE median-L split),
//! mapping nudges (contrast / brightness), hue shift, monotone DP preset matching,
//! ramp-local border-banded Bayer dithering, merge/split/set recipe edits, and
//! PNG `polysprite_ramps` / `polysprite_anchors` metadata helpers.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use image::{RgbImage, Rgba, RgbaImage};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use super::pixel::remap_palette;

pub const RECIPE_VERSION: i64 = 1;
pub const MAX_LEVELS: usize = 16;
pub const MAX_RAMPS: usize = 64;
pub const NEUTRAL_VC: f32 = 7.0;
pub const HUE_TOL: f32 = 28.0;
pub const CHROMA_RATIO: f64 = 2.4;
pub const GROUP_STOP: f64 = 1.0;
pub const ADJ_PULL: f64 = 2.0;
pub const PRESET_HUE_TOL: f32 = 34.0;
pub const HUE_SHIFT_MAX: f64 = 24.0;
pub const COOL_HUE: f64 = 285.0;
pub const WARM_HUE: f64 = 85.0;
pub const CONTRAST_GAIN: f64 = 1.0;
pub const BRIGHTNESS_GAIN: f64 = 12.0;
pub const GROUP_MATCH_DE: f32 = 8.0;
pub const KEY_MATCH_MAX: f64 = 1.25;
pub const COLLAPSE_COST: f64 = 1.0;
pub const PALETTE_LIMITED_SLACK: usize = 8;
pub const PRESET_HUE_COST: f64 = 0.15;

pub const RAMPS_META_KEY: &str = "polysprite_ramps";
pub const ANCHORS_META_KEY: &str = "polysprite_anchors";

const NUDGES: [&str; 3] = ["contrast", "hue_shift", "brightness"];

// ---------------------------------------------------------------------------
// Color space & hex helpers (matching OpenCV float32 RGB <-> CIELAB D65)
// ---------------------------------------------------------------------------

#[inline]
pub fn srgb_u8_to_lab(rgb: [u8; 3]) -> [f32; 3] {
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
    let rl = lin(rgb[0]);
    let gl = lin(rgb[1]);
    let bl = lin(rgb[2]);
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
    let a = 500.0 * (fx - fy);
    let b = 200.0 * (fy - fz);
    [l, a, b]
}

#[inline]
pub fn lab_to_srgb_u8(lab: [f32; 3]) -> [u8; 3] {
    #[inline]
    fn finv(t: f32) -> f32 {
        let t3 = t * t * t;
        if t3 > 0.008856 {
            t3
        } else {
            (t - 16.0 / 116.0) / 7.787
        }
    }
    #[inline]
    fn gam(c: f32) -> u8 {
        let v = c.clamp(0.0, 1.0);
        let s = if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round().clamp(0.0, 255.0) as u8
    }
    let l = lab[0].clamp(0.0, 100.0);
    let fy = (l + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;
    let x = 0.950456 * finv(fx);
    let y = if l > 8.0 { fy * fy * fy } else { l / 903.3 };
    let z = 1.088754 * finv(fz);

    let rl = 3.240479 * x - 1.537150 * y - 0.498535 * z;
    let gl = -0.969256 * x + 1.875991 * y + 0.041556 * z;
    let bl = 0.055648 * x - 0.204043 * y + 1.057311 * z;
    [gam(rl), gam(gl), gam(bl)]
}

#[inline]
fn lch(lab: [f32; 3]) -> (f32, f32, f32) {
    let c = lab[1].hypot(lab[2]);
    let h = lab[2].atan2(lab[1]).to_degrees().rem_euclid(360.0);
    (lab[0], c, h)
}

#[inline]
fn visible_chroma(lab: [f32; 3]) -> f32 {
    let (l, c, _) = lch(lab);
    c * (l / 25.0).min(1.0)
}

#[inline]
fn hue_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).abs() % 360.0;
    d.min(360.0 - d)
}

#[inline]
pub fn pack_rgb(c: [u8; 3]) -> u32 {
    ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32)
}

#[inline]
pub fn unpack_rgb(k: u32) -> [u8; 3] {
    [((k >> 16) & 255) as u8, ((k >> 8) & 255) as u8, (k & 255) as u8]
}

#[inline]
pub fn rgb_to_hex(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

pub fn parse_hex_rgb(s: &str) -> Option<[u8; 3]> {
    let t = s.trim();
    let hex = t.strip_prefix('#').unwrap_or(t);
    if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some([r, g, b])
}

fn is_hex_lower_7(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 7
        && b[0] == b'#'
        && b[1..]
            .iter()
            .all(|&c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
}

#[inline]
fn round_dp(x: f64, scale: f64) -> f64 {
    (x * scale).round() / scale
}

#[inline]
fn lab_dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    d0 * d0 + d1 * d1 + d2 * d2
}

#[inline]
fn lab_dist2_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    d0 * d0 + d1 * d1 + d2 * d2
}

// ---------------------------------------------------------------------------
// Recipe normalization & matching
// ---------------------------------------------------------------------------

pub fn default_recipe() -> Value {
    json!({
        "version": RECIPE_VERSION,
        "enabled": false,
        "global": {
            "levels": 0,
            "contrast": 0.0,
            "hue_shift": 0.0,
            "brightness": 0.0,
            "keep_extremes": true,
        },
        "ramps": [],
        "groups": [],
    })
}

fn clamp_f64(v: Option<&Value>, lo: f64, hi: f64, default: f64) -> f64 {
    let Some(val) = v else {
        return default;
    };
    let x = if let Some(f) = val.as_f64() {
        f
    } else if let Some(s) = val.as_str() {
        match s.trim().parse::<f64>() {
            Ok(f) => f,
            Err(_) => return default,
        }
    } else {
        return default;
    };
    if !x.is_finite() {
        return default;
    }
    x.clamp(lo, hi)
}

fn parse_i64(v: Option<&Value>) -> Option<i64> {
    let val = v?;
    if let Some(i) = val.as_i64() {
        return Some(i);
    }
    if let Some(f) = val.as_f64() {
        if f.is_finite() {
            return Some(f as i64);
        }
    }
    if let Some(s) = val.as_str() {
        if let Ok(i) = s.trim().parse::<i64>() {
            return Some(i);
        }
        if let Ok(f) = s.trim().parse::<f64>() {
            if f.is_finite() {
                return Some(f as i64);
            }
        }
    }
    None
}

fn normalize_key(v: Option<&Value>) -> Option<Value> {
    let obj = v?.as_object()?;
    let h = clamp_f64(obj.get("h"), 0.0, 360.0, 0.0).rem_euclid(360.0);
    let c = clamp_f64(obj.get("c"), 0.0, 200.0, 0.0);
    let l = clamp_f64(obj.get("l"), 0.0, 100.0, 0.0);
    let neutral = obj
        .get("neutral")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    Some(json!({
        "h": h,
        "c": c,
        "l": l,
        "neutral": neutral,
    }))
}

pub fn normalize_recipe(raw: Option<&Value>) -> Value {
    let mut out = default_recipe();
    let Some(obj) = raw.and_then(|v| v.as_object()) else {
        return out;
    };
    let enabled = match obj.get("enabled") {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x.is_finite() && x != 0.0),
        _ => false,
    };
    out["enabled"] = json!(enabled);

    if let Some(g) = obj.get("global").and_then(|v| v.as_object()) {
        let lv = parse_i64(g.get("levels"))
            .unwrap_or(0)
            .clamp(-(MAX_LEVELS as i64), MAX_LEVELS as i64);
        out["global"]["levels"] = json!(lv);
        for n in NUDGES {
            out["global"][n] = json!(clamp_f64(g.get(n), -1.0, 1.0, 0.0));
        }
        let ke = g
            .get("keep_extremes")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        out["global"]["keep_extremes"] = json!(ke);
    }

    let mut ramps = Vec::new();
    if let Some(arr) = obj.get("ramps").and_then(|v| v.as_array()) {
        for r in arr.iter().take(MAX_RAMPS * 2) {
            let Some(ro) = r.as_object() else { continue };
            let Some(key) = normalize_key(ro.get("key")) else {
                continue;
            };
            let lv = match ro.get("levels") {
                None | Some(Value::Null) => Value::Null,
                Some(v) => match parse_i64(Some(v)) {
                    Some(n) => json!(n.clamp(1, MAX_LEVELS as i64)),
                    None => Value::Null,
                },
            };
            let mut ent = Map::new();
            ent.insert("key".into(), key);
            ent.insert("levels".into(), lv);
            for n in NUDGES {
                ent.insert(n.into(), json!(clamp_f64(ro.get(n), -1.0, 1.0, 0.0)));
            }
            let tgt_val = match ro.get("target").and_then(|v| v.as_object()) {
                Some(to) if to.get("id").is_some_and(|x| !x.is_null())
                    || to.get("key").is_some_and(|x| !x.is_null()) =>
                {
                    let tid = to
                        .get("id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .chars()
                        .take(16)
                        .collect::<String>();
                    let tk = normalize_key(to.get("key")).unwrap_or(Value::Null);
                    json!({"id": tid, "key": tk})
                }
                _ => Value::Null,
            };
            ent.insert("target".into(), tgt_val);
            if let Some(nm) = ro.get("name").and_then(|v| v.as_str()) {
                let tr: String = nm.trim().chars().take(40).collect();
                if !tr.is_empty() {
                    ent.insert("name".into(), json!(tr));
                }
            }
            ramps.push(Value::Object(ent));
        }
    }
    out["ramps"] = Value::Array(ramps);

    let mut groups = Vec::new();
    if let Some(arr) = obj.get("groups").and_then(|v| v.as_array()) {
        for grp in arr.iter().take(MAX_RAMPS) {
            let Some(pts) = grp.get("seeds").and_then(|v| v.as_array()) else {
                continue;
            };
            let mut clean = Vec::new();
            for p in pts.iter().take(256) {
                let Some(pa) = p.as_array() else { continue };
                if pa.len() != 3 {
                    continue;
                }
                let q0 = pa[0].as_f64();
                let q1 = pa[1].as_f64();
                let q2 = pa[2].as_f64();
                if let (Some(a), Some(b), Some(c)) = (q0, q1, q2) {
                    if a.is_finite() && b.is_finite() && c.is_finite() {
                        clean.push(json!([
                            round_dp(a, 1000.0),
                            round_dp(b, 1000.0),
                            round_dp(c, 1000.0),
                        ]));
                    }
                }
            }
            if !clean.is_empty() {
                groups.push(json!({"seeds": clean}));
            }
        }
    }
    out["groups"] = Value::Array(groups);

    if let Some(raw_order) = obj.get("order").and_then(|v| v.as_array()) {
        let order: Vec<Value> = raw_order
            .iter()
            .take(MAX_RAMPS * 2)
            .filter_map(|x| normalize_key(Some(x)))
            .collect();
        if !order.is_empty() {
            out["order"] = Value::Array(order);
        }
    }

    if let Some(pal) = obj.get("palette").and_then(|v| v.as_object()) {
        if let Some(mode) = pal.get("mode").and_then(|v| v.as_str()) {
            if matches!(mode, "auto" | "preset" | "concept" | "tpose") {
                let pname: String = pal
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .chars()
                    .take(200)
                    .collect();
                let ac = parse_i64(pal.get("auto_colors"))
                    .unwrap_or(24)
                    .clamp(2, 256);
                out["palette"] = json!({
                    "mode": mode,
                    "name": pname,
                    "auto_colors": ac,
                });
            }
        }
    }

    if let Some(nm) = obj.get("name").and_then(|v| v.as_str()) {
        let tr: String = nm.trim().chars().take(60).collect();
        if !tr.is_empty() {
            out["name"] = json!(tr);
        }
    }
    out
}

pub fn recipe_is_active(recipe: Option<&Value>) -> bool {
    recipe
        .and_then(|v| v.as_object())
        .and_then(|m| m.get("enabled"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

fn ramp_settings_changed(levels: Option<usize>, nudges: [f64; 3]) -> bool {
    levels.is_some() || nudges.iter().any(|&v| v.abs() > 1e-6)
}

pub fn key_distance(a: &Value, b: &Value) -> f64 {
    let na = a.get("neutral").and_then(|v| v.as_bool()).unwrap_or(false);
    let nb = b.get("neutral").and_then(|v| v.as_bool()).unwrap_or(false);
    if na != nb {
        return f64::INFINITY;
    }
    let la = a.get("l").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let lb = b.get("l").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let dl = (la - lb).abs() / 40.0;
    if na {
        return dl;
    }
    let ha = a.get("h").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let hb = b.get("h").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let ca = a.get("c").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let cb = b.get("c").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let dh = hue_diff(ha, hb) / 30.0;
    let dc = ((ca + 3.0) / (cb + 3.0)).ln().abs() / 2.0f64.ln() * 0.5;
    dh + dc + dl
}

fn match_keys(detected: &[Value], stored: &[Value], max_d: f64) -> HashMap<usize, usize> {
    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    for (i, dk) in detected.iter().enumerate() {
        for (j, st) in stored.iter().enumerate() {
            let d = key_distance(dk, st);
            if d <= max_d {
                pairs.push((d, i, j));
            }
        }
    }
    pairs.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut used_i = HashSet::new();
    let mut used_j = HashSet::new();
    let mut out = HashMap::new();
    for (_, i, j) in pairs {
        if used_i.contains(&i) || used_j.contains(&j) {
            continue;
        }
        out.insert(i, j);
        used_i.insert(i);
        used_j.insert(j);
    }
    out
}

// ---------------------------------------------------------------------------
// Ramp key, naming, and seed grouping
// ---------------------------------------------------------------------------

pub fn ramp_key(labs: &[[f32; 3]], weights: Option<&[f64]>) -> Value {
    if labs.is_empty() {
        return json!({"h": 0.0, "c": 0.0, "l": 0.0, "neutral": true});
    }
    let mut w_sum = 0.0f64;
    let mut m = [0.0f64; 3];
    let mut vc_sum = 0.0f64;
    for (i, &lab) in labs.iter().enumerate() {
        let w = weights.map(|ws| ws[i].max(1e-6)).unwrap_or(1.0);
        w_sum += w;
        m[0] += lab[0] as f64 * w;
        m[1] += lab[1] as f64 * w;
        m[2] += lab[2] as f64 * w;
        vc_sum += visible_chroma(lab) as f64 * w;
    }
    m[0] /= w_sum;
    m[1] /= w_sum;
    m[2] /= w_sum;
    let c = m[1].hypot(m[2]);
    let h = m[2].atan2(m[1]).to_degrees().rem_euclid(360.0);
    let neutral = (vc_sum / w_sum) < (NEUTRAL_VC as f64) && c < 8.0;
    json!({
        "h": round_dp(h, 100.0),
        "c": round_dp(c, 100.0),
        "l": round_dp(m[0], 100.0),
        "neutral": neutral,
    })
}

const HUE_NAMES: [(f64, &str); 10] = [
    (25.0, "Rose"),
    (50.0, "Red"),
    (80.0, "Orange"),
    (115.0, "Yellow"),
    (170.0, "Green"),
    (235.0, "Teal"),
    (290.0, "Blue"),
    (320.0, "Violet"),
    (345.0, "Magenta"),
    (361.0, "Rose"),
];

pub fn ramp_name(key: &Value) -> String {
    if key.get("neutral").and_then(|v| v.as_bool()).unwrap_or(false) {
        return "Neutrals".to_string();
    }
    let h = key.get("h").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let c = key.get("c").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let l = key.get("l").and_then(|v| v.as_f64()).unwrap_or(0.0);
    if (25.0..85.0).contains(&h) && c < 32.0 {
        return if l >= 55.0 { "Skin" } else { "Brown" }.to_string();
    }
    let base = HUE_NAMES
        .iter()
        .find(|&&(lim, _)| h < lim)
        .map(|&(_, nm)| nm)
        .unwrap_or("Rose");
    if c < 14.0 {
        format!("Grey-{}", base.to_ascii_lowercase())
    } else if l < 28.0 {
        format!("Dark {}", base.to_ascii_lowercase())
    } else {
        base.to_string()
    }
}

fn unique_names(ramps: &mut [Value]) {
    let mut by: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, r) in ramps.iter().enumerate() {
        let nm = r
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        by.entry(nm).or_default().push(idx);
    }
    for (name, mut idxs) in by {
        if idxs.len() < 2 {
            continue;
        }
        idxs.sort_by(|&a, &b| {
            let la = ramps[a]
                .get("key")
                .and_then(|k| k.get("l"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let lb = ramps[b]
                .get("key")
                .and_then(|k| k.get("l"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            la.total_cmp(&lb)
        });
        if idxs.len() == 2 {
            ramps[idxs[0]]["name"] = json!(format!("{} (dark)", name));
            ramps[idxs[1]]["name"] = json!(format!("{} (light)", name));
        } else {
            for (k, &ri) in idxs.iter().enumerate() {
                ramps[ri]["name"] = json!(format!("{} {}", name, k + 1));
            }
        }
    }
}

fn group_chromatic(
    lab: &[[f32; 3]],
    idx: &[usize],
    weights: &[f64],
    adjacency: Option<&[f64]>,
    adj_n: usize,
    hue_tol: f32,
) -> Vec<Vec<usize>> {
    let n = idx.len();
    if n == 0 {
        return Vec::new();
    }
    let mut cs = Vec::with_capacity(n);
    let mut hs = Vec::with_capacity(n);
    for &s in idx {
        let (_, c, h) = lch(lab[s]);
        cs.push(c as f64);
        hs.push(h as f64);
    }
    let ln_cr = CHROMA_RATIO.ln();
    let mut dist = vec![0.0f64; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let rel = (cs[i].min(cs[j]) / 18.0).clamp(0.35, 1.0);
            let dh = (hue_diff(hs[i], hs[j]) / hue_tol as f64) * rel;
            let dc = ((cs[i] + 3.0) / (cs[j] + 3.0)).ln().abs() / ln_cr;
            let mut d = (dh * dh + dc * dc).sqrt();
            if let Some(adj) = adjacency {
                let aij = adj[idx[i] * adj_n + idx[j]];
                let wi = weights[idx[i]].max(1.0);
                let wj = weights[idx[j]].max(1.0);
                let aff = (aij / (wi * wj).sqrt()).clamp(0.0, 0.5);
                d /= 1.0 + ADJ_PULL * aff;
            }
            dist[i * n + j] = d;
            dist[j * n + i] = d;
        }
    }

    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    while clusters.len() > 1 {
        let mut best = f64::INFINITY;
        let mut bi = 0usize;
        let mut bj = 0usize;
        for a in 0..clusters.len() {
            for b in (a + 1)..clusters.len() {
                let mut sum = 0.0f64;
                for &ia in &clusters[a] {
                    for &ib in &clusters[b] {
                        sum += dist[ia * n + ib];
                    }
                }
                let mean = sum / ((clusters[a].len() * clusters[b].len()) as f64);
                if mean < best {
                    best = mean;
                    bi = a;
                    bj = b;
                }
            }
        }
        if !best.is_finite() || best > GROUP_STOP {
            break;
        }
        let moved = clusters.remove(bj);
        clusters[bi].extend(moved);
    }
    clusters
        .into_iter()
        .map(|cl| cl.into_iter().map(|i| idx[i]).collect())
        .collect()
}

fn adopt_dark_shades(
    seed_lab: &[[f32; 3]],
    mut neutral: Vec<usize>,
    fams: &mut [Vec<usize>],
    weights: &[f64],
    adjacency: &[f64],
    adj_n: usize,
    hue_tol: f32,
) -> Vec<usize> {
    let mut moved = true;
    while moved {
        moved = false;
        let mut order = neutral.clone();
        order.sort_by(|&a, &b| seed_lab[b][0].total_cmp(&seed_lab[a][0]));
        for s in order {
            if !neutral.contains(&s) {
                continue;
            }
            let (ls, cs, hs) = lch(seed_lab[s]);
            if cs < 8.0 || ls > 30.0 {
                continue;
            }
            let ws = weights[s].max(1.0);
            let mut best: Option<usize> = None;
            let mut best_aff = 0.0f64;
            for (fi, fam) in fams.iter().enumerate() {
                let flabs: Vec<[f32; 3]> = fam.iter().map(|&j| seed_lab[j]).collect();
                let fw: Vec<f64> = fam.iter().map(|&j| weights[j]).collect();
                let fk = ramp_key(&flabs, Some(&fw));
                let fh = fk.get("h").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let min_l = fam
                    .iter()
                    .map(|&j| seed_lab[j][0])
                    .fold(f32::INFINITY, f32::min);
                if hue_diff(hs as f64, fh) > (hue_tol as f64) * 1.2 || min_l > ls + 30.0 {
                    continue;
                }
                let aff: f64 = fam
                    .iter()
                    .map(|&j| adjacency[s * adj_n + j] / (ws * weights[j].max(1.0)).sqrt())
                    .sum();
                if aff > best_aff {
                    best = Some(fi);
                    best_aff = aff;
                }
            }
            let Some(best_fi) = best else { continue };
            let aff_n: f64 = neutral
                .iter()
                .filter(|&&j| j != s)
                .map(|&j| adjacency[s * adj_n + j] / (ws * weights[j].max(1.0)).sqrt())
                .sum();
            if best_aff >= aff_n {
                fams[best_fi].push(s);
                neutral.retain(|&x| x != s);
                moved = true;
            }
        }
    }
    neutral
}

pub fn detect_ramps(
    seed_lab: &[[f32; 3]],
    weights: Option<&[f64]>,
    adjacency: Option<&[f64]>,
    groups: &[Vec<[f32; 3]>],
    hue_tol: f32,
) -> Vec<Vec<usize>> {
    let n = seed_lab.len();
    if n == 0 {
        return Vec::new();
    }
    let w_owned: Vec<f64> = match weights {
        Some(w) => w.to_vec(),
        None => vec![1.0; n],
    };

    let mut ramps: Vec<Vec<usize>> = Vec::new();
    let mut free: Vec<usize> = (0..n).collect();

    if !groups.is_empty() {
        let mut owner: Vec<Option<usize>> = vec![None; n];
        let mut best: Vec<f32> = vec![f32::INFINITY; n];
        for (gi, pts) in groups.iter().enumerate() {
            if pts.is_empty() {
                continue;
            }
            for i in 0..n {
                let mut md = f32::INFINITY;
                for &p in pts {
                    let d = lab_dist2(seed_lab[i], p).sqrt();
                    if d < md {
                        md = d;
                    }
                }
                if md <= GROUP_MATCH_DE && md < best[i] {
                    owner[i] = Some(gi);
                    best[i] = md;
                }
            }
        }
        for gi in 0..groups.len() {
            let mem: Vec<usize> = (0..n).filter(|&i| owner[i] == Some(gi)).collect();
            if !mem.is_empty() {
                ramps.push(mem);
            }
        }
        free = (0..n).filter(|&i| owner[i].is_none()).collect();
    }

    let mut neutral = Vec::new();
    let mut chroma = Vec::new();
    for &i in &free {
        if visible_chroma(seed_lab[i]) < NEUTRAL_VC {
            neutral.push(i);
        } else {
            chroma.push(i);
        }
    }

    let mut fams = group_chromatic(seed_lab, &chroma, &w_owned, adjacency, n, hue_tol);
    if let Some(adj) = adjacency {
        if !neutral.is_empty() && !fams.is_empty() {
            neutral = adopt_dark_shades(seed_lab, neutral, &mut fams, &w_owned, adj, n, hue_tol);
        }
    }
    if !neutral.is_empty() {
        ramps.push(neutral);
    }
    ramps.extend(fams);
    ramps.retain(|r| !r.is_empty());

    for r in &mut ramps {
        r.sort_by(|&a, &b| seed_lab[a][0].total_cmp(&seed_lab[b][0]).then_with(|| a.cmp(&b)));
    }
    ramps.sort_by(|a, b| {
        let la: Vec<[f32; 3]> = a.iter().map(|&i| seed_lab[i]).collect();
        let wa: Vec<f64> = a.iter().map(|&i| w_owned[i]).collect();
        let ka = ramp_key(&la, Some(&wa));
        let lb: Vec<[f32; 3]> = b.iter().map(|&i| seed_lab[i]).collect();
        let wb: Vec<f64> = b.iter().map(|&i| w_owned[i]).collect();
        let kb = ramp_key(&lb, Some(&wb));
        let na = ka.get("neutral").and_then(|v| v.as_bool()).unwrap_or(false);
        let nb = kb.get("neutral").and_then(|v| v.as_bool()).unwrap_or(false);
        let va = if na {
            ka.get("l").and_then(|v| v.as_f64()).unwrap_or(0.0)
        } else {
            ka.get("h").and_then(|v| v.as_f64()).unwrap_or(0.0)
        };
        let vb = if nb {
            kb.get("l").and_then(|v| v.as_f64()).unwrap_or(0.0)
        } else {
            kb.get("h").and_then(|v| v.as_f64()).unwrap_or(0.0)
        };
        (if na { 0u8 } else { 1u8 })
            .cmp(&(if nb { 0u8 } else { 1u8 }))
            .then_with(|| va.total_cmp(&vb))
    });
    ramps
}

// ---------------------------------------------------------------------------
// Levels, mapping nudges, hue shift, and monotone preset match
// ---------------------------------------------------------------------------

struct LevelCluster {
    center: [f64; 3],
    members: Vec<usize>,
    pinned: bool,
}

fn cluster_mean(members: &[usize], mem_lab: &[[f64; 3]], mem_w: &[f64]) -> ([f64; 3], f64) {
    let mut sum = [0.0f64; 3];
    let mut w_sum = 0.0f64;
    for &mi in members {
        let w = mem_w[mi];
        w_sum += w;
        sum[0] += mem_lab[mi][0] * w;
        sum[1] += mem_lab[mi][1] * w;
        sum[2] += mem_lab[mi][2] * w;
    }
    let denom = w_sum.max(1e-9);
    ([sum[0] / denom, sum[1] / denom, sum[2] / denom], w_sum)
}

pub fn ramp_levels(
    seed_lab: &[[f32; 3]],
    mem_lab: &[[f64; 3]],
    mem_w: &[f64],
    mem_seed: &[usize],
    n_target: usize,
    keep_extremes: bool,
) -> Vec<[f32; 3]> {
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); seed_lab.len()];
    for (idx, &s) in mem_seed.iter().enumerate() {
        if s < buckets.len() {
            buckets[s].push(idx);
        }
    }
    let mut clusters: Vec<LevelCluster> = seed_lab
        .iter()
        .enumerate()
        .filter_map(|(s, &sl)| {
            if buckets[s].is_empty() {
                None
            } else {
                Some(LevelCluster {
                    center: [sl[0] as f64, sl[1] as f64, sl[2] as f64],
                    members: std::mem::take(&mut buckets[s]),
                    pinned: false,
                })
            }
        })
        .collect();
    if clusters.is_empty() && !seed_lab.is_empty() {
        let sl = seed_lab[0];
        clusters.push(LevelCluster {
            center: [sl[0] as f64, sl[1] as f64, sl[2] as f64],
            members: Vec::new(),
            pinned: false,
        });
    }

    let has_pinned = keep_extremes && n_target >= 2 && clusters.len() > n_target;
    if has_pinned {
        clusters.sort_by(|a, b| a.center[0].total_cmp(&b.center[0]));
        clusters[0].pinned = true;
        let last = clusters.len() - 1;
        clusters[last].pinned = true;
    }

    let min_target = n_target.max(1);
    while clusters.len() > min_target {
        clusters.sort_by(|a, b| a.center[0].total_cmp(&b.center[0]));
        let mut pairs: Vec<usize> = Vec::new();
        if has_pinned {
            for i in 0..(clusters.len() - 1) {
                if !clusters[i].pinned && !clusters[i + 1].pinned {
                    pairs.push(i);
                }
            }
            if pairs.is_empty() {
                for i in 0..(clusters.len() - 1) {
                    if !(clusters[i].pinned && clusters[i + 1].pinned) {
                        pairs.push(i);
                    }
                }
            }
        }
        if pairs.is_empty() {
            pairs.extend(0..(clusters.len() - 1));
        }

        let mut best_cost = f64::INFINITY;
        let mut bi = pairs[0];
        for &i in &pairs {
            let w1: f64 = clusters[i].members.iter().map(|&m| mem_w[m]).sum();
            let w2: f64 = clusters[i + 1].members.iter().map(|&m| mem_w[m]).sum();
            let d2 = lab_dist2_f64(clusters[i].center, clusters[i + 1].center);
            let cost = (w1 * w2 / (w1 + w2).max(1e-9)) * d2;
            if cost < best_cost {
                best_cost = cost;
                bi = i;
            }
        }
        let right = clusters.remove(bi + 1);
        let left = &mut clusters[bi];
        left.members.extend(right.members);
        if left.pinned {
            // keep left's extreme color
        } else if right.pinned {
            left.center = right.center;
            left.pinned = true;
        } else {
            left.center = cluster_mean(&left.members, mem_lab, mem_w).0;
        }
    }

    let mut guard = 0usize;
    while clusters.len() < n_target && guard < 64 {
        guard += 1;
        let mut best_sse = -1.0f64;
        let mut bi: Option<usize> = None;
        for (i, cl) in clusters.iter().enumerate() {
            if cl.members.len() < 2 {
                continue;
            }
            let sse: f64 = cl
                .members
                .iter()
                .map(|&m| mem_w[m] * lab_dist2_f64(mem_lab[m], cl.center))
                .sum();
            if sse > best_sse {
                best_sse = sse;
                bi = Some(i);
            }
        }
        let Some(split_i) = bi else { break };
        if best_sse <= 1e-6 {
            break;
        }
        let cl = clusters.remove(split_i);
        let mut order = cl.members;
        order.sort_by(|&a, &b| mem_lab[a][0].total_cmp(&mem_lab[b][0]));
        let total_w: f64 = order.iter().map(|&m| mem_w[m]).sum();
        let half = total_w * 0.5;
        let mut acc = 0.0f64;
        let mut cut = order.len() - 1;
        for (k, &m) in order.iter().enumerate() {
            acc += mem_w[m];
            if acc >= half {
                cut = k;
                break;
            }
        }
        cut = cut.clamp(1, order.len() - 1);
        let hi = order.split_off(cut);
        let lo = order;
        let c_lo = cluster_mean(&lo, mem_lab, mem_w).0;
        let c_hi = cluster_mean(&hi, mem_lab, mem_w).0;
        clusters.insert(
            split_i,
            LevelCluster {
                center: c_hi,
                members: hi,
                pinned: false,
            },
        );
        clusters.insert(
            split_i,
            LevelCluster {
                center: c_lo,
                members: lo,
                pinned: false,
            },
        );
    }

    clusters.sort_by(|a, b| a.center[0].total_cmp(&b.center[0]));
    clusters
        .into_iter()
        .map(|c| [c.center[0] as f32, c.center[1] as f32, c.center[2] as f32])
        .collect()
}

fn map_params(mem_lab: &[[f64; 3]], mem_w: &[f64], contrast: f64, brightness: f64) -> (f64, f64, f64) {
    let m = if !mem_lab.is_empty() {
        let mut w_sum = 0.0f64;
        let mut l_sum = 0.0f64;
        for (lab, &w_raw) in mem_lab.iter().zip(mem_w.iter()) {
            let w = w_raw.max(1e-9);
            w_sum += w;
            l_sum += lab[0] * w;
        }
        l_sum / w_sum
    } else {
        50.0
    };
    (m, 1.0 + CONTRAST_GAIN * contrast, BRIGHTNESS_GAIN * brightness)
}

#[inline]
fn map_lab_one(lab: [f32; 3], mp: (f64, f64, f64)) -> [f32; 3] {
    let (m, k, b) = mp;
    if (k - 1.0).abs() < 1e-9 && b.abs() < 1e-9 {
        return lab;
    }
    let l2 = m + (lab[0] as f64 - m) * k + b;
    [l2 as f32, lab[1], lab[2]]
}

fn nudge_levels(levels: &[[f32; 3]], hue_shift: f64) -> Vec<[f32; 3]> {
    let k = levels.len();
    let mut out: Vec<[f64; 3]> = levels
        .iter()
        .map(|&lv| [lv[0] as f64, lv[1] as f64, lv[2] as f64])
        .collect();
    if hue_shift.abs() > 1e-6 && k >= 2 {
        for (i, p) in out.iter_mut().enumerate() {
            let t = -1.0 + 2.0 * (i as f64) / ((k - 1) as f64);
            let (a, b) = (p[1], p[2]);
            let mut c = a.hypot(b);
            let h = b.atan2(a).to_degrees().rem_euclid(360.0);
            let target = if (t < 0.0) == (hue_shift > 0.0) {
                COOL_HUE
            } else {
                WARM_HUE
            };
            let amt = hue_shift.abs() * t.abs() * HUE_SHIFT_MAX;
            let d = ((target - h + 540.0).rem_euclid(360.0)) - 180.0;
            let mut h2 = h + d.abs().min(amt).copysign(d);
            if c < 4.0 {
                c += hue_shift.abs() * t.abs() * 6.0;
                h2 = target;
            }
            let rad = h2.to_radians();
            p[1] = c * rad.cos();
            p[2] = c * rad.sin();
        }
    }
    out.into_iter()
        .map(|p| [p[0].clamp(0.0, 100.0) as f32, p[1] as f32, p[2] as f32])
        .collect()
}

fn preset_hue_cost(levels_lab: &[[f32; 3]], dst_lab: &[[f32; 3]], akey: &Value) -> Vec<Vec<f64>> {
    let n = levels_lab.len();
    let m = dst_lab.len();
    let is_neutral = akey
        .get("neutral")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let mut out = vec![vec![0.0f64; m]; n];
    if is_neutral {
        for j in 0..m {
            let dvc = visible_chroma(dst_lab[j]) as f64;
            let v = PRESET_HUE_COST * 2.0 * (dvc - NEUTRAL_VC as f64).max(0.0);
            for row in &mut out {
                row[j] = v;
            }
        }
        return out;
    }
    let dst_lch: Vec<(f32, f32, f32)> = dst_lab.iter().map(|&x| lch(x)).collect();
    let dst_vc: Vec<f32> = dst_lab.iter().map(|&x| visible_chroma(x)).collect();
    for i in 0..n {
        let (_, lc, lh) = lch(levels_lab[i]);
        let w_lc = (lc as f64 / 20.0).min(1.0);
        for j in 0..m {
            let (_, dc, dh) = dst_lch[j];
            let hd = if dst_vc[j] < NEUTRAL_VC {
                75.0
            } else {
                hue_diff(lh as f64, dh as f64)
            };
            let wc = w_lc * ((dc as f64).max(8.0) / 20.0).min(1.0);
            out[i][j] = PRESET_HUE_COST * hd * wc;
        }
    }
    out
}

fn resolve_target(tgt: Option<&Value>, preset_keys: &[Value], n_ramps: usize) -> Option<usize> {
    let obj = tgt?.as_object()?;
    if let Some(k) = obj.get("key").filter(|v| v.is_object()) {
        let mut best_i = None;
        let mut best_d = 3.0f64;
        for (i, pk) in preset_keys.iter().enumerate() {
            let d = key_distance(k, pk);
            if d < best_d {
                best_d = d;
                best_i = Some(i);
            }
        }
        if best_i.is_some() {
            return best_i;
        }
    }
    let tid = obj.get("id").and_then(|v| v.as_str()).unwrap_or("");
    if let Some(rest) = tid.strip_prefix('p') {
        if let Ok(idx) = rest.parse::<usize>() {
            if idx < n_ramps {
                return Some(idx);
            }
        }
    }
    None
}

pub fn monotone_match(
    src_lab: &[[f32; 3]],
    src_w: &[f64],
    dst_lab: &[[f32; 3]],
    extra: Option<&[Vec<f64>]>,
) -> (Vec<usize>, f64) {
    let n = src_lab.len();
    let m = dst_lab.len();
    if n == 0 || m == 0 {
        return (Vec::new(), f64::INFINITY);
    }
    let sw: Vec<f64> = src_w.iter().map(|&w| w.max(1.0).sqrt()).collect();
    let mut cost = vec![vec![0.0f64; m]; n];
    for i in 0..n {
        let s = [src_lab[i][0] as f64, src_lab[i][1] as f64, src_lab[i][2] as f64];
        for j in 0..m {
            let d = [dst_lab[j][0] as f64, dst_lab[j][1] as f64, dst_lab[j][2] as f64];
            let mut c = lab_dist2_f64(s, d).sqrt();
            if let Some(ex) = extra {
                c += ex[i][j];
            }
            cost[i][j] = c * sw[i];
        }
    }

    let mut dp = vec![vec![f64::INFINITY; m]; n];
    let mut back = vec![vec![0usize; m]; n];
    dp[0] = cost[0].clone();

    for i in 1..n {
        let mut run_arg = vec![0usize; m];
        let mut cur = 0usize;
        for j in 0..m {
            if dp[i - 1][j] < dp[i - 1][cur] {
                cur = j;
            }
            run_arg[j] = cur;
        }
        let pen = COLLAPSE_COST * ((src_lab[i][0] - src_lab[i - 1][0]) as f64).max(0.0) * sw[i];
        for j in 0..m {
            let (mut cand, mut arg) = if j == 0 {
                (f64::INFINITY, 0usize)
            } else {
                let prev_best = run_arg[j - 1];
                (dp[i - 1][prev_best], prev_best)
            };
            let same = dp[i - 1][j] + pen;
            if same < cand {
                cand = same;
                arg = j;
            }
            dp[i][j] = cand + cost[i][j];
            back[i][j] = arg;
        }
    }

    let mut best_j = 0usize;
    let mut best_total = f64::INFINITY;
    for j in 0..m {
        if dp[n - 1][j] < best_total {
            best_total = dp[n - 1][j];
            best_j = j;
        }
    }
    let mut path = vec![0usize; n];
    let mut j = best_j;
    path[n - 1] = j;
    for i in (1..n).rev() {
        j = back[i][j];
        path[i - 1] = j;
    }
    let sw_sum: f64 = sw.iter().sum::<f64>().max(1.0);
    (path, best_total / sw_sum)
}

// ---------------------------------------------------------------------------
// Base analysis & LRU(6) cache
// ---------------------------------------------------------------------------

struct BaseAnalysis {
    key: String,
    h: usize,
    w: usize,
    inv: Vec<u32>,
    ucol: Vec<[u8; 3]>,
    ulab: Vec<[f32; 3]>,
    ucount: Vec<f64>,
    useed: Vec<usize>,
    seed_lab: Vec<[f32; 3]>,
    seed_count: Vec<f64>,
    adj: Vec<f64>,
}

const CACHE_MAX: usize = 6;

fn base_cache() -> &'static Mutex<Vec<(String, Arc<BaseAnalysis>)>> {
    static CELL: OnceLock<Mutex<Vec<(String, Arc<BaseAnalysis>)>>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(Vec::new()))
}

fn hash_inputs(w: usize, h: usize, atlas_raw: &[u8], seeds: &[[u8; 3]]) -> String {
    let mut hasher = Sha256::new();
    hasher.update((h as u64).to_le_bytes());
    hasher.update((w as u64).to_le_bytes());
    hasher.update(atlas_raw);
    hasher.update((seeds.len() as u64).to_le_bytes());
    for s in seeds {
        hasher.update(s);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for &b in &digest[..8] {
        hex.push_str(&format!("{:02x}", b));
    }
    hex
}

fn nearest_lab_idx(q: [f32; 3], pts: &[[f32; 3]]) -> usize {
    let mut best_i = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, &p) in pts.iter().enumerate() {
        let d = lab_dist2(q, p);
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    best_i
}

fn get_base(atlas: &RgbImage, seeds_u8: &[[u8; 3]]) -> Arc<BaseAnalysis> {
    let w = atlas.width() as usize;
    let h = atlas.height() as usize;
    let raw = atlas.as_raw();
    let key = hash_inputs(w, h, raw, seeds_u8);
    {
        let mut guard = base_cache().lock().unwrap();
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            let entry = guard.remove(pos);
            let arc = Arc::clone(&entry.1);
            guard.push(entry);
            return arc;
        }
    }

    // Collect unique RGBs sorted by packed key for deterministic output
    let n_pix = w * h;
    let mut key_to_cnt: HashMap<u32, u64> = HashMap::with_capacity(4096);
    for px in raw.chunks_exact(3) {
        let k = pack_rgb([px[0], px[1], px[2]]);
        *key_to_cnt.entry(k).or_insert(0) += 1;
    }
    let mut ukeys: Vec<u32> = key_to_cnt.keys().copied().collect();
    ukeys.sort_unstable();
    let mut key_to_idx: HashMap<u32, u32> = HashMap::with_capacity(ukeys.len());
    let mut ucol = Vec::with_capacity(ukeys.len());
    let mut ucount = Vec::with_capacity(ukeys.len());
    let mut ulab = Vec::with_capacity(ukeys.len());
    for (i, &k) in ukeys.iter().enumerate() {
        key_to_idx.insert(k, i as u32);
        let c = unpack_rgb(k);
        ucol.push(c);
        ucount.push(key_to_cnt[&k] as f64);
        ulab.push(srgb_u8_to_lab(c));
    }

    let seed_lab: Vec<[f32; 3]> = seeds_u8.iter().map(|&c| srgb_u8_to_lab(c)).collect();
    let useed: Vec<usize> = ulab
        .iter()
        .map(|&q| nearest_lab_idx(q, &seed_lab))
        .collect();

    let mut inv = Vec::with_capacity(n_pix);
    let mut pix_seed = Vec::with_capacity(n_pix);
    let n_seeds = seeds_u8.len();
    let mut seed_count = vec![0.0f64; n_seeds];
    for px in raw.chunks_exact(3) {
        let ui = key_to_idx[&pack_rgb([px[0], px[1], px[2]])];
        inv.push(ui);
        let s = useed[ui as usize];
        pix_seed.push(s);
        seed_count[s] += 1.0;
    }

    let mut adj = vec![0.0f64; n_seeds * n_seeds];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let a = pix_seed[row + x];
            if x + 1 < w {
                let b = pix_seed[row + x + 1];
                if a != b {
                    adj[a * n_seeds + b] += 1.0;
                    adj[b * n_seeds + a] += 1.0;
                }
            }
            if y + 1 < h {
                let b = pix_seed[row + w + x];
                if a != b {
                    adj[a * n_seeds + b] += 1.0;
                    adj[b * n_seeds + a] += 1.0;
                }
            }
        }
    }

    let base = Arc::new(BaseAnalysis {
        key: key.clone(),
        h,
        w,
        inv,
        ucol,
        ulab,
        ucount,
        useed,
        seed_lab,
        seed_count,
        adj,
    });
    let mut guard = base_cache().lock().unwrap();
    guard.push((key, Arc::clone(&base)));
    while guard.len() > CACHE_MAX {
        guard.remove(0);
    }
    base
}

fn valid_ramps(ramps: Option<&[Vec<usize>]>, n: usize) -> Option<Vec<Vec<usize>>> {
    let rs = ramps?;
    if rs.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for r in rs {
        let mut lst = Vec::new();
        for &i in r {
            if i < n && seen.insert(i) {
                lst.push(i);
            }
        }
        if !lst.is_empty() {
            out.push(lst);
        }
    }
    if seen.len() == n {
        Some(out)
    } else {
        None
    }
}

fn preset_split(preset_u8: &[[u8; 3]]) -> Vec<Vec<usize>> {
    let lab: Vec<[f32; 3]> = preset_u8.iter().map(|&c| srgb_u8_to_lab(c)).collect();
    detect_ramps(&lab, None, None, &[], PRESET_HUE_TOL)
}

// ---------------------------------------------------------------------------
// Plan building & ramp-aware atlas tuning
// ---------------------------------------------------------------------------

struct Plan {
    base: Arc<BaseAnalysis>,
    info: Value,
    level_lab: Vec<[f32; 3]>,
    level_rgb: Vec<[u8; 3]>,
    ramp_level_ranges: Vec<(usize, usize)>,
    u_ramp: Vec<i32>,
    map_params: Vec<(f64, f64, f64)>,
}

fn parse_recipe_groups(recipe: &Value) -> Vec<Vec<[f32; 3]>> {
    let mut out = Vec::new();
    if let Some(arr) = recipe.get("groups").and_then(|v| v.as_array()) {
        for grp in arr {
            if let Some(seeds) = grp.get("seeds").and_then(|v| v.as_array()) {
                let mut pts = Vec::new();
                for p in seeds {
                    if let Some(pa) = p.as_array() {
                        if pa.len() == 3 {
                            if let (Some(a), Some(b), Some(c)) =
                                (pa[0].as_f64(), pa[1].as_f64(), pa[2].as_f64())
                            {
                                pts.push([a as f32, b as f32, c as f32]);
                            }
                        }
                    }
                }
                if !pts.is_empty() {
                    out.push(pts);
                }
            }
        }
    }
    out
}

fn build_plan(
    atlas: &RgbImage,
    seeds_u8: &[[u8; 3]],
    raw_recipe: &Value,
    preset_u8: Option<&[[u8; 3]]>,
    preset_name: &str,
    preset_ramps: Option<&[Vec<usize>]>,
    preset_anchors: Option<&[[u8; 3]]>,
) -> Plan {
    let recipe = normalize_recipe(Some(raw_recipe));
    let base = get_base(atlas, seeds_u8);
    let n_seeds = seeds_u8.len();
    let used: Vec<usize> = (0..n_seeds).filter(|&i| base.seed_count[i] > 0.0).collect();

    let used_lab: Vec<[f32; 3]> = used.iter().map(|&i| base.seed_lab[i]).collect();
    let used_w: Vec<f64> = used.iter().map(|&i| base.seed_count[i]).collect();
    let nu = used.len();
    let mut used_adj = vec![0.0f64; nu * nu];
    for a in 0..nu {
        for b in 0..nu {
            used_adj[a * nu + b] = base.adj[used[a] * n_seeds + used[b]];
        }
    }
    let forced_groups = parse_recipe_groups(&recipe);
    let ramps_local = detect_ramps(
        &used_lab,
        Some(&used_w),
        Some(&used_adj),
        &forced_groups,
        HUE_TOL,
    );
    let ramps_idx: Vec<Vec<usize>> = ramps_local
        .into_iter()
        .map(|r| r.into_iter().map(|i| used[i]).collect())
        .collect();

    let total_px = base.seed_count.iter().sum::<f64>().max(1.0);
    let keys: Vec<Value> = ramps_idx
        .iter()
        .map(|r| {
            let labs: Vec<[f32; 3]> = r.iter().map(|&s| base.seed_lab[s]).collect();
            let ws: Vec<f64> = r.iter().map(|&s| base.seed_count[s]).collect();
            ramp_key(&labs, Some(&ws))
        })
        .collect();

    let rec_ramps = recipe
        .get("ramps")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let rec_keys: Vec<Value> = rec_ramps
        .iter()
        .map(|e| e.get("key").cloned().unwrap_or(Value::Null))
        .collect();
    let matched = match_keys(&keys, &rec_keys, KEY_MATCH_MAX);

    let g = recipe.get("global").and_then(|v| v.as_object());
    let g_levels = g
        .and_then(|m| m.get("levels"))
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    let g_nudges = [
        g.and_then(|m| m.get("contrast")).and_then(|v| v.as_f64()).unwrap_or(0.0),
        g.and_then(|m| m.get("hue_shift")).and_then(|v| v.as_f64()).unwrap_or(0.0),
        g.and_then(|m| m.get("brightness")).and_then(|v| v.as_f64()).unwrap_or(0.0),
    ];
    let keep_extremes = g
        .and_then(|m| m.get("keep_extremes"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    struct PresetData {
        u8s: Vec<[u8; 3]>,
        lab: Vec<[f32; 3]>,
        ramps: Vec<Vec<usize>>,
        keys: Vec<Value>,
        ramp_of: Vec<usize>,
        by_l: Vec<usize>,
    }

    let preset: Option<PresetData> = preset_u8.filter(|p| !p.is_empty()).map(|p| {
        let p_ramps = valid_ramps(preset_ramps, p.len()).unwrap_or_else(|| preset_split(p));
        let match_src = match preset_anchors {
            Some(anc) if anc.len() == p.len() => anc,
            _ => p,
        };
        let p_lab: Vec<[f32; 3]> = match_src.iter().map(|&c| srgb_u8_to_lab(c)).collect();
        let p_keys: Vec<Value> = p_ramps
            .iter()
            .map(|r| {
                let labs: Vec<[f32; 3]> = r.iter().map(|&j| p_lab[j]).collect();
                ramp_key(&labs, None)
            })
            .collect();
        let mut ramp_of = vec![0usize; p.len()];
        for (pi, pr) in p_ramps.iter().enumerate() {
            for &j in pr {
                ramp_of[j] = pi;
            }
        }
        let mut by_l: Vec<usize> = (0..p.len()).collect();
        by_l.sort_by(|&a, &b| p_lab[a][0].total_cmp(&p_lab[b][0]).then_with(|| a.cmp(&b)));
        PresetData {
            u8s: p.to_vec(),
            lab: p_lab,
            ramps: p_ramps,
            keys: p_keys,
            ramp_of,
            by_l,
        }
    });

    let mut seed_ramp = vec![-1i32; n_seeds];
    for (ri, r) in ramps_idx.iter().enumerate() {
        for &s in r {
            seed_ramp[s] = ri as i32;
        }
    }
    let u_ramp: Vec<i32> = base.useed.iter().map(|&s| seed_ramp[s]).collect();

    let mut out_ramps: Vec<Value> = Vec::with_capacity(ramps_idx.len());
    let mut map_params_vec: Vec<(f64, f64, f64)> = Vec::with_capacity(ramps_idx.len());
    let mut level_lab_all: Vec<[f32; 3]> = Vec::new();
    let mut level_rgb_all: Vec<[u8; 3]> = Vec::new();
    let mut ramp_level_ranges: Vec<(usize, usize)> = Vec::with_capacity(ramps_idx.len());
    let mut identity = preset.is_none();

    for (ri, r) in ramps_idx.iter().enumerate() {
        let st_src = matched.get(&ri).and_then(|&j| rec_ramps.get(j));
        let st_levels = st_src
            .and_then(|v| v.get("levels"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let st_target = st_src.and_then(|v| v.get("target")).filter(|v| !v.is_null());
        let st_nudges = [
            st_src.and_then(|v| v.get("contrast")).and_then(|v| v.as_f64()).unwrap_or(0.0),
            st_src.and_then(|v| v.get("hue_shift")).and_then(|v| v.as_f64()).unwrap_or(0.0),
            st_src.and_then(|v| v.get("brightness")).and_then(|v| v.as_f64()).unwrap_or(0.0),
        ];

        let mem: Vec<usize> = (0..u_ramp.len())
            .filter(|&u| u_ramp[u] == ri as i32)
            .collect();
        let mem_lab: Vec<[f64; 3]> = mem
            .iter()
            .map(|&u| {
                let l = base.ulab[u];
                [l[0] as f64, l[1] as f64, l[2] as f64]
            })
            .collect();
        let mem_w: Vec<f64> = mem.iter().map(|&u| base.ucount[u]).collect();
        let mut local = HashMap::with_capacity(r.len());
        for (k, &s) in r.iter().enumerate() {
            local.insert(s, k);
        }
        let mem_seed: Vec<usize> = mem.iter().map(|&u| local[&base.useed[u]]).collect();
        let r_seed_lab: Vec<[f32; 3]> = r.iter().map(|&s| base.seed_lab[s]).collect();
        let r_seed_rgb: Vec<[u8; 3]> = r.iter().map(|&s| seeds_u8[s]).collect();

        let n_default = r.len();
        let cap = mem.len().clamp(1, MAX_LEVELS);
        let mut n_target = match st_levels {
            Some(lv) => lv as i64,
            None => n_default as i64 + g_levels,
        };
        n_target = n_target.clamp(1, cap.max(n_default) as i64);
        if let Some(ref pre) = preset {
            let pi_pre = resolve_target(st_target, &pre.keys, pre.ramps.len());
            let p_lim = match pi_pre {
                Some(pi) => pre.ramps[pi].len(),
                None => pre.u8s.len(),
            };
            n_target = n_target.clamp(1, p_lim.max(1) as i64);
        }
        let n_target_u = n_target as usize;

        let (mut lv, mut src_rgb) = if n_target_u == n_default {
            (r_seed_lab.clone(), r_seed_rgb.clone())
        } else {
            let lvs = ramp_levels(
                &r_seed_lab,
                &mem_lab,
                &mem_w,
                &mem_seed,
                n_target_u,
                keep_extremes,
            );
            let rgbs: Vec<[u8; 3]> = lvs.iter().map(|&x| lab_to_srgb_u8(x)).collect();
            (lvs, rgbs)
        };

        let eff = [
            (st_nudges[0] + g_nudges[0]).clamp(-1.5, 1.5),
            (st_nudges[1] + g_nudges[1]).clamp(-1.5, 1.5),
            (st_nudges[2] + g_nudges[2]).clamp(-1.5, 1.5),
        ];
        let mp = map_params(&mem_lab, &mem_w, eff[0], eff[2]);
        let mapped = eff[0].abs() > 1e-6 || eff[2].abs() > 1e-6;
        if mapped {
            identity = false;
        }
        map_params_vec.push(mp);

        let compute_lw = |cur_lv: &[[f32; 3]]| -> Vec<f64> {
            if mem.is_empty() {
                return vec![1.0; cur_lv.len()];
            }
            let mut lw = vec![0.0f64; cur_lv.len()];
            for (&u, &w) in mem.iter().zip(mem_w.iter()) {
                let q = map_lab_one(base.ulab[u], mp);
                let ni = nearest_lab_idx(q, cur_lv);
                lw[ni] += w;
            }
            lw
        };

        let mut lw = compute_lw(&lv);
        let nudged = eff[1].abs() > 1e-6;
        let mut lv_out = if nudged {
            nudge_levels(&lv, eff[1])
        } else {
            lv.clone()
        };

        let mut target_id: Option<String> = None;
        let mut auto_id: Option<String> = None;
        let mut mapping_opt: Option<Vec<usize>> = None;
        let mut preset_cap: Option<usize> = None;

        let out_rgb: Vec<[u8; 3]> = if let Some(ref pre) = preset {
            let pi = resolve_target(st_target, &pre.keys, pre.ramps.len());
            let cand: Vec<usize> = match pi {
                None => pre.by_l.clone(),
                Some(pi_idx) => {
                    let mut c = pre.ramps[pi_idx].clone();
                    c.sort_by(|&a, &b| pre.lab[a][0].total_cmp(&pre.lab[b][0]).then_with(|| a.cmp(&b)));
                    c
                }
            };
            let cand_lab: Vec<[f32; 3]> = cand.iter().map(|&j| pre.lab[j]).collect();
            let extra = preset_hue_cost(&lv_out, &cand_lab, &keys[ri]);
            let (path, _) = monotone_match(&lv_out, &lw, &cand_lab, Some(&extra));
            let mut mapping: Vec<usize> = path.iter().map(|&j| cand[j]).collect();
            let mut distinct = mapping.iter().copied().collect::<HashSet<_>>().len();
            if distinct < lv.len() && distinct >= 1 {
                lv = ramp_levels(
                    &r_seed_lab,
                    &mem_lab,
                    &mem_w,
                    &mem_seed,
                    distinct,
                    keep_extremes,
                );
                src_rgb = lv.iter().map(|&x| lab_to_srgb_u8(x)).collect();
                lw = compute_lw(&lv);
                lv_out = if nudged {
                    nudge_levels(&lv, eff[1])
                } else {
                    lv.clone()
                };
                let extra2 = preset_hue_cost(&lv_out, &cand_lab, &keys[ri]);
                let (path2, _) = monotone_match(&lv_out, &lw, &cand_lab, Some(&extra2));
                mapping = path2.iter().map(|&j| cand[j]).collect();
                distinct = mapping.iter().copied().collect::<HashSet<_>>().len();
            }
            let mapped_rgb: Vec<[u8; 3]> = mapping.iter().map(|&j| pre.u8s[j]).collect();
            target_id = pi.map(|p| format!("p{}", p));

            let mut votes = vec![0.0f64; pre.ramps.len()];
            for (k, &j) in mapping.iter().enumerate() {
                votes[pre.ramp_of[j]] += lw[k] + 1e-6;
            }
            let auto_pi = votes
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            auto_id = Some(format!("p{}", auto_pi));

            let pcap_raw = if let Some(pi_idx) = pi {
                pre.ramps[pi_idx].len()
            } else {
                let base_distinct = if n_target_u == n_default {
                    distinct
                } else {
                    let s_w: Vec<f64> = r.iter().map(|&s| base.seed_count[s].max(1.0)).collect();
                    let ex_s = preset_hue_cost(&r_seed_lab, &cand_lab, &keys[ri]);
                    let (bp, _) = monotone_match(&r_seed_lab, &s_w, &cand_lab, Some(&ex_s));
                    bp.iter().map(|&j| cand[j]).collect::<HashSet<_>>().len()
                };
                pre.ramps[auto_pi].len().max(base_distinct).max(distinct)
            };
            preset_cap = Some(pcap_raw.clamp(1, pre.u8s.len().max(1)));
            mapping_opt = Some(mapping);
            mapped_rgb
        } else if nudged {
            identity = false;
            lv_out.iter().map(|&x| lab_to_srgb_u8(x)).collect()
        } else {
            src_rgb.clone()
        };

        if n_target_u != n_default {
            identity = false;
        }

        let start_idx = level_lab_all.len();
        for k in 0..lv.len() {
            level_lab_all.push(lv[k]);
            level_rgb_all.push(out_rgb[k]);
        }
        ramp_level_ranges.push((start_idx, level_lab_all.len()));

        let custom_name = st_src
            .and_then(|v| v.get("name"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| ramp_name(&keys[ri]));

        let r_cov: f64 = r.iter().map(|&s| base.seed_count[s]).sum();
        let seeds_hex: Vec<String> = r.iter().map(|&s| rgb_to_hex(seeds_u8[s])).collect();
        let seed_lab_json: Vec<Value> = r
            .iter()
            .map(|&s| {
                let l = base.seed_lab[s];
                json!([
                    round_dp(l[0] as f64, 1000.0),
                    round_dp(l[1] as f64, 1000.0),
                    round_dp(l[2] as f64, 1000.0),
                ])
            })
            .collect();
        let seed_weights: Vec<f64> = r.iter().map(|&s| base.seed_count[s]).collect();
        let src_hex: Vec<String> = src_rgb.iter().map(|&c| rgb_to_hex(c)).collect();
        let out_hex: Vec<String> = out_rgb.iter().map(|&c| rgb_to_hex(c)).collect();
        let lv_cov: Vec<f64> = lw
            .iter()
            .map(|&x| round_dp(100.0 * x / total_px, 100.0))
            .collect();

        out_ramps.push(json!({
            "id": format!("r{}", ri),
            "name": custom_name,
            "key": keys[ri],
            "neutral": keys[ri].get("neutral").and_then(|v| v.as_bool()).unwrap_or(false),
            "seeds": seeds_hex,
            "seed_lab": seed_lab_json,
            "seed_weights": seed_weights,
            "default_levels": n_default,
            "levels": lv.len(),
            "max_levels": cap.max(n_default),
            "preset_cap": preset_cap,
            "coverage": round_dp(100.0 * r_cov / total_px, 100.0),
            "source_colors": src_hex,
            "colors": out_hex,
            "level_coverage": lv_cov,
            "settings": {
                "levels": st_levels,
                "contrast": st_nudges[0],
                "hue_shift": st_nudges[1],
                "brightness": st_nudges[2],
            },
            "changed": ramp_settings_changed(st_levels, st_nudges) || st_target.is_some(),
            "target": target_id,
            "target_auto": auto_id,
            "preset_map": mapping_opt,
        }));
    }

    unique_names(&mut out_ramps);

    let total_colors = level_rgb_all
        .iter()
        .map(|&c| pack_rgb(c))
        .collect::<HashSet<_>>()
        .len();
    let palette_limited = base.ucol.len()
        <= (used.len() + PALETTE_LIMITED_SLACK).max(((used.len() as f64) * 1.25) as usize);

    let preset_json = match preset {
        None => Value::Null,
        Some(pre) => {
            let p_count = pre
                .u8s
                .iter()
                .map(|&c| pack_rgb(c))
                .collect::<HashSet<_>>()
                .len();
            let mut p_ramps_json: Vec<Value> = pre
                .ramps
                .iter()
                .enumerate()
                .map(|(i, pr)| {
                    let cols: Vec<String> = pr.iter().map(|&j| rgb_to_hex(pre.u8s[j])).collect();
                    json!({
                        "id": format!("p{}", i),
                        "name": ramp_name(&pre.keys[i]),
                        "key": pre.keys[i],
                        "colors": cols,
                    })
                })
                .collect();
            unique_names(&mut p_ramps_json);
            json!({
                "name": preset_name,
                "count": p_count,
                "ramps": p_ramps_json,
            })
        }
    };

    let info = json!({
        "enabled": recipe.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false),
        "mode": if preset_json.is_null() { "auto" } else { "preset" },
        "seed_count": used.len(),
        "total_colors": total_colors,
        "ramps": out_ramps,
        "sig": base.key,
        "identity": identity,
        "atlas_colors": base.ucol.len(),
        "palette_limited": palette_limited,
        "preset": preset_json,
    });

    Plan {
        base,
        info,
        level_lab: level_lab_all,
        level_rgb: level_rgb_all,
        ramp_level_ranges,
        u_ramp,
        map_params: map_params_vec,
    }
}

fn nearest_level_in_ramp(lab: [f32; 3], ri: i32, plan: &Plan) -> usize {
    if ri < 0 || (ri as usize) >= plan.ramp_level_ranges.len() {
        return 0;
    }
    let ri_u = ri as usize;
    let (start, end) = plan.ramp_level_ranges[ri_u];
    if start >= end {
        return 0;
    }
    if end - start == 1 {
        return start;
    }
    let q = map_lab_one(lab, plan.map_params[ri_u]);
    start + nearest_lab_idx(q, &plan.level_lab[start..end])
}

fn bayer_normalized(level: u32) -> (usize, Vec<f32>) {
    let mut m: Vec<u32> = vec![0];
    let mut sz = 1usize;
    for _ in 0..level {
        let nsz = sz * 2;
        let mut nm = vec![0u32; nsz * nsz];
        for y in 0..sz {
            for x in 0..sz {
                let v = 4 * m[y * sz + x];
                nm[y * nsz + x] = v;
                nm[y * nsz + (x + sz)] = v + 2;
                nm[(y + sz) * nsz + x] = v + 3;
                nm[(y + sz) * nsz + (x + sz)] = v + 1;
            }
        }
        m = nm;
        sz = nsz;
    }
    let denom = (sz * sz) as f32;
    let out = m
        .into_iter()
        .map(|v| (v as f32 + 0.5) / denom - 0.5)
        .collect();
    (sz, out)
}

fn parse_bayer_order(dither: &str) -> u32 {
    if let Some(rest) = dither.strip_prefix("bayer-") {
        rest.parse::<u32>().unwrap_or(0)
    } else {
        0
    }
}

pub struct TuneResult {
    pub image: RgbImage,
    pub info: Value,
    pub labels: Option<Vec<i16>>,
}

#[allow(clippy::too_many_arguments)]
pub fn tune_atlas(
    atlas: &RgbImage,
    seeds_u8: &[[u8; 3]],
    recipe: &Value,
    preset_u8: Option<&[[u8; 3]]>,
    dither: &str,
    dither_amount: f32,
    dither_band_width: usize,
    preset_name: &str,
    want_labels: bool,
    preset_ramps: Option<&[Vec<usize>]>,
    preset_anchors: Option<&[[u8; 3]]>,
) -> Result<TuneResult, String> {
    if seeds_u8.is_empty() {
        return Err("Seed palette cannot be empty".to_string());
    }
    let plan = build_plan(
        atlas,
        seeds_u8,
        recipe,
        preset_u8,
        preset_name,
        preset_ramps,
        preset_anchors,
    );
    let h = plan.base.h;
    let w = plan.base.w;
    let n_pix = h * w;
    let bayer_order = parse_bayer_order(dither);

    if plan
        .info
        .get("identity")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        let pal_flat: Vec<u8> = seeds_u8.iter().flat_map(|c| c.iter().copied()).collect();
        let mapped = remap_palette(
            h,
            w,
            atlas.as_raw(),
            &pal_flat,
            &pal_flat,
            true,
            bayer_order,
            dither_amount,
            dither_band_width,
        )?;
        let out_im = RgbImage::from_raw(w as u32, h as u32, mapped)
            .ok_or_else(|| "failed creating tuned image".to_string())?;
        let labels = if want_labels {
            Some(
                plan.base
                    .inv
                    .iter()
                    .map(|&ui| plan.u_ramp[ui as usize] as i16)
                    .collect(),
            )
        } else {
            None
        };
        return Ok(TuneResult {
            image: out_im,
            info: plan.info,
            labels,
        });
    }

    let u_level: Vec<usize> = (0..plan.base.ulab.len())
        .map(|u| nearest_level_in_ramp(plan.base.ulab[u], plan.u_ramp[u], &plan))
        .collect();

    let mut pix_ramp = Vec::with_capacity(n_pix);
    let mut pix_level = Vec::with_capacity(n_pix);
    for &ui in &plan.base.inv {
        let u = ui as usize;
        pix_ramp.push(plan.u_ramp[u]);
        pix_level.push(u_level[u]);
    }

    if bayer_order >= 2 && dither_amount > 0.0 {
        let level = (bayer_order as f32).log2().round().max(1.0) as u32;
        let (psz, pat) = bayer_normalized(level);
        let scale = 255.0 * dither_amount;
        let base_level = pix_level.clone();
        let r_band = dither_band_width as isize;
        let area = ((2 * dither_band_width + 1) * (2 * dither_band_width + 1)) as f32;
        let raw = atlas.as_raw();

        for y in 0..h {
            let py = y % psz;
            for x in 0..w {
                let p = y * w + x;
                let mut dm = scale * pat[py * psz + (x % psz)];
                if dither_band_width > 0 {
                    let center = base_level[p];
                    let mut same = 0u32;
                    for dy in -r_band..=r_band {
                        let ny = (y as isize + dy).clamp(0, (h - 1) as isize) as usize;
                        let row = ny * w;
                        for dx in -r_band..=r_band {
                            let nx = (x as isize + dx).clamp(0, (w - 1) as isize) as usize;
                            if base_level[row + nx] == center {
                                same += 1;
                            }
                        }
                    }
                    let band = (2.0 - 2.0 * (same as f32) / area).min(1.0);
                    dm *= band;
                }
                if dm.abs() > 1e-6 {
                    let o = p * 3;
                    let rgb = [
                        (raw[o] as f32 + dm).round().clamp(0.0, 255.0) as u8,
                        (raw[o + 1] as f32 + dm).round().clamp(0.0, 255.0) as u8,
                        (raw[o + 2] as f32 + dm).round().clamp(0.0, 255.0) as u8,
                    ];
                    let lab = srgb_u8_to_lab(rgb);
                    pix_level[p] = nearest_level_in_ramp(lab, pix_ramp[p], &plan);
                }
            }
        }
    }

    let mut out_buf = vec![0u8; n_pix * 3];
    for p in 0..n_pix {
        let c = plan.level_rgb[pix_level[p]];
        let o = p * 3;
        out_buf[o] = c[0];
        out_buf[o + 1] = c[1];
        out_buf[o + 2] = c[2];
    }
    let out_im = RgbImage::from_raw(w as u32, h as u32, out_buf)
        .ok_or_else(|| "failed building tuned atlas".to_string())?;
    let labels = if want_labels {
        Some(pix_ramp.into_iter().map(|r| r as i16).collect())
    } else {
        None
    };
    Ok(TuneResult {
        image: out_im,
        info: plan.info,
        labels,
    })
}

pub fn label_png_rgba(w: u32, h: u32, labels: &[i16]) -> RgbaImage {
    let mut img = RgbaImage::new(w, h);
    for (i, px) in img.pixels_mut().enumerate() {
        let r = labels.get(i).copied().unwrap_or(-1);
        let rv = (r as i32 + 1).clamp(0, 255) as u8;
        *px = Rgba([rv, 0, 0, 255]);
    }
    img
}

// ---------------------------------------------------------------------------
// Recipe edits: merge_ramps, split_ramp, set_ramp
// ---------------------------------------------------------------------------

fn parse_seed_labs_from_ramp(ramp: &Value) -> Vec<[f32; 3]> {
    ramp.get("seed_lab")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|p| {
                    let pa = p.as_array()?;
                    if pa.len() != 3 {
                        return None;
                    }
                    Some([
                        pa[0].as_f64()? as f32,
                        pa[1].as_f64()? as f32,
                        pa[2].as_f64()? as f32,
                    ])
                })
                .collect()
        })
        .unwrap_or_default()
}

fn parse_seed_weights_from_ramp(ramp: &Value, expected_len: usize) -> Option<Vec<f64>> {
    let arr = ramp.get("seed_weights")?.as_array()?;
    if arr.len() != expected_len {
        return None;
    }
    let ws: Option<Vec<f64>> = arr.iter().map(|v| v.as_f64()).collect();
    ws
}

fn replace_order_keys(recipe: &mut Value, src_ramps: &[&Value], new_keys: &[Value]) {
    let Some(ord_list) = recipe.get("order").and_then(|v| v.as_array()).cloned() else {
        return;
    };
    if ord_list.is_empty() {
        return;
    }
    let mut out = Vec::new();
    let mut inserted = false;
    for k in ord_list {
        let matches_src = src_ramps.iter().any(|s| {
            s.get("key")
                .map(|sk| key_distance(&k, sk) < 1e-3)
                .unwrap_or(false)
        });
        if matches_src {
            if !inserted {
                out.extend(new_keys.iter().cloned());
                inserted = true;
            }
        } else {
            out.push(k);
        }
    }
    if !inserted {
        out.extend(new_keys.iter().cloned());
    }
    recipe["order"] = Value::Array(out);
}

fn carry_settings(
    recipe: &mut Value,
    src_ramps: &[&Value],
    parts: &[(&[[f32; 3]], Option<&[f64]>)],
    keep_levels: bool,
    part_levels: Option<&[Option<usize>]>,
) -> Vec<Value> {
    let src_key = src_ramps[0].get("key").cloned().unwrap_or(Value::Null);
    let existing = recipe
        .get("ramps")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let entry = existing
        .iter()
        .find(|e| {
            e.get("key")
                .map(|ek| key_distance(ek, &src_key) < 1e-3)
                .unwrap_or(false)
        })
        .cloned();

    let mut kept: Vec<Value> = existing
        .into_iter()
        .filter(|e| {
            let ek = e.get("key").unwrap_or(&Value::Null);
            src_ramps.iter().all(|s| {
                s.get("key")
                    .map(|sk| key_distance(ek, sk) > 1e-3)
                    .unwrap_or(true)
            })
        })
        .collect();

    let new_keys: Vec<Value> = parts
        .iter()
        .map(|&(labs, ws)| ramp_key(labs, ws))
        .collect();

    let any_part_lv = part_levels
        .map(|pl| pl.iter().any(|x| x.is_some()))
        .unwrap_or(false);
    if entry.is_none() && !any_part_lv {
        recipe["ramps"] = Value::Array(kept);
        return new_keys;
    }

    for (idx_p, new_key) in new_keys.iter().enumerate() {
        let tgt = entry
            .as_ref()
            .and_then(|e| e.get("target"))
            .cloned()
            .unwrap_or(Value::Null);
        let nudges = [
            entry.as_ref().and_then(|e| e.get("contrast")).and_then(|v| v.as_f64()).unwrap_or(0.0),
            entry.as_ref().and_then(|e| e.get("hue_shift")).and_then(|v| v.as_f64()).unwrap_or(0.0),
            entry.as_ref().and_then(|e| e.get("brightness")).and_then(|v| v.as_f64()).unwrap_or(0.0),
        ];
        let mut lv: Option<usize> = None;
        if let Some(pl) = part_levels {
            if let Some(Some(n)) = pl.get(idx_p) {
                lv = Some(*n);
            }
        }
        if lv.is_none() && keep_levels {
            lv = entry
                .as_ref()
                .and_then(|e| e.get("levels"))
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);
        }
        if ramp_settings_changed(lv, nudges) || !tgt.is_null() {
            kept.push(json!({
                "key": new_key,
                "levels": lv,
                "contrast": nudges[0],
                "hue_shift": nudges[1],
                "brightness": nudges[2],
                "target": tgt,
            }));
        }
    }
    recipe["ramps"] = Value::Array(kept);
    new_keys
}

pub fn merge_ramps(raw_recipe: &Value, info: &Value, ids: &[String]) -> Result<Value, String> {
    let mut recipe = normalize_recipe(Some(raw_recipe));
    let info_ramps = info
        .get("ramps")
        .and_then(|v| v.as_array())
        .ok_or("Missing ramps in info.")?;
    let mut by_id: HashMap<&str, &Value> = HashMap::new();
    for r in info_ramps {
        if let Some(id) = r.get("id").and_then(|v| v.as_str()) {
            by_id.insert(id, r);
        }
    }
    let valid_ids: Vec<&str> = ids
        .iter()
        .map(|s| s.as_str())
        .filter(|id| by_id.contains_key(id))
        .collect();
    if valid_ids.len() < 2 {
        return Err("Pick at least two ramps to merge.".to_string());
    }
    let id_set: HashSet<&str> = valid_ids.iter().copied().collect();

    let have_w = valid_ids.iter().all(|id| {
        let r = by_id[id];
        let labs = parse_seed_labs_from_ramp(r);
        parse_seed_weights_from_ramp(r, labs.len()).is_some()
    });

    let mut groups: Vec<Value> = Vec::new();
    let mut merged_json: Vec<Value> = Vec::new();
    let mut merged_labs: Vec<[f32; 3]> = Vec::new();
    let mut merged_w: Vec<f64> = Vec::new();

    for r in info_ramps {
        let rid = r.get("id").and_then(|v| v.as_str()).unwrap_or("");
        if id_set.contains(rid) {
            if let Some(sl) = r.get("seed_lab").and_then(|v| v.as_array()) {
                merged_json.extend(sl.iter().cloned());
            }
            let labs = parse_seed_labs_from_ramp(r);
            if have_w {
                if let Some(ws) = parse_seed_weights_from_ramp(r, labs.len()) {
                    merged_w.extend(ws);
                }
            }
            merged_labs.extend(labs);
        } else if let Some(sl) = r.get("seed_lab") {
            groups.push(json!({"seeds": sl}));
        }
    }
    groups.push(json!({"seeds": merged_json}));
    recipe["groups"] = Value::Array(groups);

    let src_ramps: Vec<&Value> = valid_ids.iter().map(|id| by_id[id]).collect();
    let w_slice = if have_w {
        Some(merged_w.as_slice())
    } else {
        None
    };
    let new_keys = carry_settings(&mut recipe, &src_ramps, &[(&merged_labs, w_slice)], true, None);
    replace_order_keys(&mut recipe, &src_ramps, &new_keys);
    Ok(normalize_recipe(Some(&recipe)))
}

pub fn split_ramp(
    raw_recipe: &Value,
    info: &Value,
    rid: &str,
    by: &str,
) -> Result<Value, String> {
    let mut recipe = normalize_recipe(Some(raw_recipe));
    let info_ramps = info
        .get("ramps")
        .and_then(|v| v.as_array())
        .ok_or("Missing ramps in info.")?;
    let Some(ramp) = info_ramps
        .iter()
        .find(|r| r.get("id").and_then(|v| v.as_str()) == Some(rid))
    else {
        return Err(format!("No ramp '{}'.", rid));
    };

    let lab = parse_seed_labs_from_ramp(ramp);
    let src_n = lab.len();
    if src_n < 2 {
        return Err(
            "This ramp has one seed colour; raise its levels instead of splitting it.".to_string(),
        );
    }
    let src_levels = ramp
        .get("levels")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(src_n);
    let mut part_levels: Option<Vec<Option<usize>>> = None;

    let cut_k: Option<usize> = by
        .strip_prefix("cut:")
        .and_then(|rest| rest.parse::<usize>().ok());

    let (lo_idx, hi_idx): (Vec<usize>, Vec<usize>) = if let Some(raw_cut) = cut_k {
        let src_cols: Vec<String> = ramp
            .get("source_colors")
            .or_else(|| ramp.get("colors"))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let k_disp = src_cols.len();
        if k_disp < 2 {
            return Err("This ramp needs at least two tones to split at a swatch boundary.".to_string());
        }
        let ck = raw_cut.clamp(1, k_disp - 1);
        let lv_lab: Vec<[f32; 3]> = src_cols
            .iter()
            .map(|h| srgb_u8_to_lab(parse_hex_rgb(h).unwrap_or([0, 0, 0])))
            .collect();
        let mut lo = Vec::new();
        let mut hi = Vec::new();
        for i in 0..src_n {
            let ni = nearest_lab_idx(lab[i], &lv_lab);
            if ni < ck {
                lo.push(i);
            } else {
                hi.push(i);
            }
        }
        if lo.is_empty() || hi.is_empty() {
            let mut l_ord: Vec<usize> = (0..src_n).collect();
            l_ord.sort_by(|&a, &b| lab[a][0].total_cmp(&lab[b][0]));
            let m = (((src_n * ck) as f64 / k_disp as f64).round() as usize).clamp(1, src_n - 1);
            hi = l_ord.split_off(m);
            lo = l_ord;
        }
        let lo_lv = ck;
        let hi_lv = k_disp - ck;
        part_levels = Some(vec![
            if lo_lv != lo.len() { Some(lo_lv) } else { None },
            if hi_lv != hi.len() { Some(hi_lv) } else { None },
        ]);
        (lo, hi)
    } else {
        let mh = ramp
            .get("key")
            .and_then(|k| k.get("h"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let mut v_l = Vec::with_capacity(src_n);
        let mut v_c = Vec::with_capacity(src_n);
        let mut v_h = Vec::with_capacity(src_n);
        for &p in &lab {
            let (l, c, h) = lch(p);
            v_l.push(l as f64);
            v_c.push(c as f64);
            v_h.push(((h as f64 - mh + 540.0).rem_euclid(360.0)) - 180.0);
        }
        let best_cut = |vals: &[f64]| -> (Vec<usize>, usize, f64) {
            let mut order: Vec<usize> = (0..vals.len()).collect();
            order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
            let mut best_j = 0usize;
            let mut best_gap = f64::NEG_INFINITY;
            for j in 0..(order.len() - 1) {
                let g = vals[order[j + 1]] - vals[order[j]];
                if g > best_gap {
                    best_gap = g;
                    best_j = j;
                }
            }
            (order, best_j, best_gap)
        };
        let (order, cut_j) = match by {
            "lightness" => {
                let (o, j, _) = best_cut(&v_l);
                (o, j)
            }
            "chroma" => {
                let (o, j, _) = best_cut(&v_c);
                (o, j)
            }
            "hue" => {
                let (o, j, _) = best_cut(&v_h);
                (o, j)
            }
            _ => {
                let c_l = best_cut(&v_l);
                let c_c = best_cut(&v_c);
                let c_h = best_cut(&v_h);
                let sc_l = c_l.2 * 1.0;
                let sc_c = c_c.2 * 1.5;
                let sc_h = c_h.2 * 0.6;
                if sc_c >= sc_l && sc_c >= sc_h {
                    (c_c.0, c_c.1)
                } else if sc_h >= sc_l && sc_h >= sc_c {
                    (c_h.0, c_h.1)
                } else {
                    (c_l.0, c_l.1)
                }
            }
        };
        let lo = order[..=cut_j].to_vec();
        let hi = order[(cut_j + 1)..].to_vec();
        if src_levels < src_n {
            let mut lo_lv = (((src_levels * lo.len()) as f64 / src_n.max(1) as f64).round()
                as usize)
                .clamp(1, lo.len());
            let hi_lv = src_levels.saturating_sub(lo_lv).clamp(1, hi.len());
            if lo_lv + hi_lv > src_levels && lo_lv > 1 {
                lo_lv = src_levels.saturating_sub(hi_lv).max(1);
            }
            part_levels = Some(vec![
                if lo_lv < lo.len() { Some(lo_lv) } else { None },
                if hi_lv < hi.len() { Some(hi_lv) } else { None },
            ]);
        }
        (lo, hi)
    };

    let raw_seed_lab = ramp
        .get("seed_lab")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let lo_json: Vec<Value> = lo_idx.iter().map(|&i| raw_seed_lab[i].clone()).collect();
    let hi_json: Vec<Value> = hi_idx.iter().map(|&i| raw_seed_lab[i].clone()).collect();
    let lo_labs: Vec<[f32; 3]> = lo_idx.iter().map(|&i| lab[i]).collect();
    let hi_labs: Vec<[f32; 3]> = hi_idx.iter().map(|&i| lab[i]).collect();

    let sw = parse_seed_weights_from_ramp(ramp, src_n);
    let lo_w: Option<Vec<f64>> = sw
        .as_ref()
        .map(|w| lo_idx.iter().map(|&i| w[i]).collect());
    let hi_w: Option<Vec<f64>> = sw
        .as_ref()
        .map(|w| hi_idx.iter().map(|&i| w[i]).collect());

    let mut groups: Vec<Value> = info_ramps
        .iter()
        .filter(|r| r.get("id").and_then(|v| v.as_str()) != Some(rid))
        .filter_map(|r| r.get("seed_lab").map(|sl| json!({"seeds": sl})))
        .collect();
    groups.push(json!({"seeds": lo_json}));
    groups.push(json!({"seeds": hi_json}));
    recipe["groups"] = Value::Array(groups);

    let new_keys = carry_settings(
        &mut recipe,
        &[ramp],
        &[
            (&lo_labs, lo_w.as_deref()),
            (&hi_labs, hi_w.as_deref()),
        ],
        false,
        part_levels.as_deref(),
    );
    replace_order_keys(&mut recipe, &[ramp], &new_keys);
    Ok(normalize_recipe(Some(&recipe)))
}

pub fn set_ramp(
    raw_recipe: &Value,
    info: &Value,
    rid: &str,
    changes: &Value,
) -> Result<Value, String> {
    let mut recipe = normalize_recipe(Some(raw_recipe));
    let info_ramps = info
        .get("ramps")
        .and_then(|v| v.as_array())
        .ok_or("Missing ramps in info.")?;
    let Some(ramp) = info_ramps
        .iter()
        .find(|r| r.get("id").and_then(|v| v.as_str()) == Some(rid))
    else {
        return Err(format!("No ramp '{}'.", rid));
    };
    let rkey = ramp.get("key").cloned().unwrap_or(Value::Null);
    let mut ramps_arr = recipe
        .get("ramps")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let idx = if let Some(pos) = ramps_arr.iter().position(|e| {
        e.get("key")
            .map(|ek| key_distance(ek, &rkey) < 1e-3)
            .unwrap_or(false)
    }) {
        pos
    } else {
        ramps_arr.push(json!({
            "key": rkey,
            "levels": Value::Null,
            "target": Value::Null,
            "contrast": 0.0,
            "hue_shift": 0.0,
            "brightness": 0.0,
        }));
        ramps_arr.len() - 1
    };

    if let Some(ch) = changes.as_object() {
        let entry = &mut ramps_arr[idx];
        if let Some(lv) = ch.get("levels") {
            if lv.is_null() || lv.as_str() == Some("default") {
                entry["levels"] = Value::Null;
            } else if let Some(n) = parse_i64(Some(lv)) {
                entry["levels"] = json!(n);
            }
        }
        for n in NUDGES {
            if let Some(v) = ch.get(n).filter(|x| !x.is_null()) {
                entry[n] = json!(clamp_f64(Some(v), -1.0, 1.0, 0.0));
            }
        }
        if let Some(t) = ch.get("target") {
            let tid_opt = if let Some(to) = t.as_object() {
                to.get("id").and_then(|v| v.as_str())
            } else {
                t.as_str()
            };
            match tid_opt.filter(|s| !s.is_empty()) {
                None => entry["target"] = Value::Null,
                Some(tid) => {
                    let pk = info
                        .get("preset")
                        .and_then(|p| p.get("ramps"))
                        .and_then(|v| v.as_array())
                        .and_then(|arr| {
                            arr.iter().find(|p| p.get("id").and_then(|v| v.as_str()) == Some(tid))
                        })
                        .and_then(|p| p.get("key"))
                        .cloned()
                        .unwrap_or(Value::Null);
                    entry["target"] = json!({"id": tid, "key": pk});
                }
            }
        }
        if let Some(nm) = ch.get("name").and_then(|v| v.as_str()) {
            entry["name"] = json!(nm);
        }
    }

    recipe["ramps"] = Value::Array(ramps_arr);
    Ok(normalize_recipe(Some(&recipe)))
}

// ---------------------------------------------------------------------------
// Palette Editor: authored ramps & anchors PNG metadata helpers
// ---------------------------------------------------------------------------

pub fn ramps_from_meta(colors_u8: &[[u8; 3]], meta_value: &str) -> Option<Vec<(String, Vec<usize>)>> {
    let data: Value = serde_json::from_str(meta_value).ok()?;
    let arr = data.as_array()?;
    let mut index: HashMap<String, usize> = HashMap::with_capacity(colors_u8.len());
    for (i, &c) in colors_u8.iter().enumerate() {
        index.insert(rgb_to_hex(c), i);
    }
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for r in arr {
        let ro = r.as_object()?;
        let mut idx = Vec::new();
        if let Some(cols) = ro.get("colors").and_then(|v| v.as_array()) {
            for h in cols {
                let hs = h.as_str()?.to_ascii_lowercase();
                let &i = index.get(&hs)?;
                if seen.insert(i) {
                    idx.push(i);
                }
            }
        }
        if !idx.is_empty() {
            let name: String = ro
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .chars()
                .take(40)
                .collect();
            out.push((name, idx));
        }
    }
    if seen.len() == index.len() {
        Some(out)
    } else {
        None
    }
}

pub fn palette_ramps(
    colors_u8: &[[u8; 3]],
    meta_value: Option<&str>,
    anchors_u8: Option<&[[u8; 3]]>,
) -> (Vec<Value>, bool) {
    if colors_u8.is_empty() {
        return (Vec::new(), false);
    }
    let authored = meta_value.and_then(|mv| ramps_from_meta(colors_u8, mv));
    let is_authored = authored.is_some();
    let lab: Vec<[f32; 3]> = colors_u8.iter().map(|&c| srgb_u8_to_lab(c)).collect();

    let raw_ramps: Vec<(String, Vec<usize>)> = match authored {
        Some(a) => a,
        None => preset_split(colors_u8)
            .into_iter()
            .map(|mut r| {
                r.sort_by(|&a, &b| lab[a][0].total_cmp(&lab[b][0]).then_with(|| a.cmp(&b)));
                (String::new(), r)
            })
            .collect(),
    };

    let anc_slice = match anchors_u8 {
        Some(anc) if anc.len() == colors_u8.len() => anc,
        _ => colors_u8,
    };

    let mut ramps: Vec<Value> = raw_ramps
        .into_iter()
        .map(|(nm, idx)| {
            let rl: Vec<[f32; 3]> = idx.iter().map(|&i| lab[i]).collect();
            let rk = ramp_key(&rl, None);
            let final_name = if nm.is_empty() { ramp_name(&rk) } else { nm };
            let cols: Vec<String> = idx.iter().map(|&i| rgb_to_hex(colors_u8[i])).collect();
            let ancs: Vec<String> = idx.iter().map(|&i| rgb_to_hex(anc_slice[i])).collect();
            json!({
                "name": final_name,
                "idx": idx,
                "key": rk,
                "colors": cols,
                "anchors": ancs,
            })
        })
        .collect();

    if !is_authored {
        unique_names(&mut ramps);
    }
    (ramps, is_authored)
}

pub fn ramps_strip(ramps: &[Value]) -> (Vec<[u8; 3]>, Vec<Value>, HashMap<String, String>) {
    let mut seen: HashSet<String> = HashSet::new();
    let mut cols: Vec<[u8; 3]> = Vec::new();
    let mut meta: Vec<Value> = Vec::new();
    let mut anchors_out: HashMap<String, String> = HashMap::new();

    for r in ramps {
        let Some(ro) = r.as_object() else { continue };
        let anc = ro
            .get("anchors")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let mut keep: Vec<String> = Vec::new();
        if let Some(rc) = ro.get("colors").and_then(|v| v.as_array()) {
            for (j, hv) in rc.iter().enumerate() {
                let h = hv.as_str().unwrap_or("").trim().to_ascii_lowercase();
                if is_hex_lower_7(&h) && seen.insert(h.clone()) {
                    if let Some(rgb) = parse_hex_rgb(&h) {
                        keep.push(h.clone());
                        cols.push(rgb);
                        let a = anc
                            .get(j)
                            .and_then(|v| v.as_str())
                            .map(|s| s.trim().to_ascii_lowercase())
                            .unwrap_or_else(|| h.clone());
                        if is_hex_lower_7(&a) && a != h {
                            anchors_out.insert(h, a);
                        }
                    }
                }
            }
        }
        if !keep.is_empty() {
            let name: String = ro
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .chars()
                .take(40)
                .collect();
            meta.push(json!({"name": name, "colors": keep}));
        }
    }
    (cols, meta, anchors_out)
}

pub fn anchors_from_map(
    colors_u8: &[[u8; 3]],
    amap: &HashMap<String, String>,
) -> Option<Vec<[u8; 3]>> {
    if amap.is_empty() || colors_u8.is_empty() {
        return None;
    }
    let mut out = colors_u8.to_vec();
    let mut changed = false;
    for (i, &c) in colors_u8.iter().enumerate() {
        let key = rgb_to_hex(c);
        if let Some(a) = amap.get(&key) {
            if let Some(rgb) = parse_hex_rgb(a) {
                out[i] = rgb;
                changed = true;
            }
        }
    }
    if changed {
        Some(out)
    } else {
        None
    }
}

pub fn anchors_from_meta_str(colors_u8: &[[u8; 3]], raw_json: Option<&str>) -> Option<Vec<[u8; 3]>> {
    let raw = raw_json?;
    let amap: HashMap<String, String> = serde_json::from_str(raw).ok()?;
    anchors_from_map(colors_u8, &amap)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn test_srgb_lab_roundtrip() {
        let samples = [
            [0, 0, 0],
            [255, 255, 255],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [220, 175, 145],
            [40, 60, 140],
            [128, 128, 128],
        ];
        for c in samples {
            let back = lab_to_srgb_u8(srgb_u8_to_lab(c));
            for ch in 0..3 {
                assert!(
                    (back[ch] as i32 - c[ch] as i32).abs() <= 1,
                    "roundtrip mismatch for {:?}: got {:?}",
                    c,
                    back
                );
            }
        }
    }

    #[test]
    fn test_detect_ramps_and_levels_keep_extremes() {
        let seeds = [
            [20, 20, 22],
            [120, 120, 122],
            [235, 235, 238],
            [75, 22, 22],
            [120, 35, 35],
            [200, 60, 55],
            [245, 130, 115],
        ];
        let labs: Vec<[f32; 3]> = seeds.iter().map(|&c| srgb_u8_to_lab(c)).collect();
        let ramps = detect_ramps(&labs, None, None, &[], HUE_TOL);
        assert_eq!(ramps.len(), 2);
        // Neutrals first (sorted dark -> light), then chromatic family (sorted dark -> light)
        assert_eq!(ramps[0], vec![0, 1, 2]);
        assert_eq!(ramps[1], vec![3, 4, 5, 6]);

        // Near-black chromatic shadow ([40,20,20], vc ~ 4.0 < NEUTRAL_VC, c ~ 11.1 >= 8.0) stays
        // neutral without adjacency, and is adopted by the red ramp when adjacent to red.
        let mut dark_seeds = seeds;
        dark_seeds[3] = [40, 20, 20];
        let dark_labs: Vec<[f32; 3]> = dark_seeds.iter().map(|&c| srgb_u8_to_lab(c)).collect();
        let no_adj = detect_ramps(&dark_labs, None, None, &[], HUE_TOL);
        assert_eq!(no_adj.len(), 2);
        assert_eq!(no_adj[0], vec![0, 3, 1, 2]);
        assert_eq!(no_adj[1], vec![4, 5, 6]);

        let n = dark_seeds.len();
        let mut adj = vec![0.0f64; n * n];
        adj[3 * n + 4] = 50.0;
        adj[4 * n + 3] = 50.0;
        let with_adj = detect_ramps(&dark_labs, None, Some(&adj), &[], HUE_TOL);
        assert_eq!(with_adj.len(), 2);
        assert_eq!(with_adj[0], vec![0, 1, 2]);
        assert_eq!(with_adj[1], vec![3, 4, 5, 6]);

        let red_labs: Vec<[f32; 3]> = ramps[1].iter().map(|&i| labs[i]).collect();
        let mem_lab: Vec<[f64; 3]> = red_labs
            .iter()
            .map(|&l| [l[0] as f64, l[1] as f64, l[2] as f64])
            .collect();
        let mem_w = vec![10.0; 4];
        let mem_seed = vec![0, 1, 2, 3];
        let reduced = ramp_levels(&red_labs, &mem_lab, &mem_w, &mem_seed, 2, true);
        assert_eq!(reduced.len(), 2);
        // Extremes preserved exactly!
        assert!((reduced[0][0] - red_labs[0][0]).abs() < 1e-4);
        assert!((reduced[1][0] - red_labs[3][0]).abs() < 1e-4);
    }

    #[test]
    fn test_monotone_match_preserves_order() {
        let src = [
            srgb_u8_to_lab([30, 20, 20]),
            srgb_u8_to_lab([140, 40, 40]),
            srgb_u8_to_lab([240, 140, 130]),
        ];
        let dst = [
            srgb_u8_to_lab([25, 20, 25]),
            srgb_u8_to_lab([90, 30, 30]),
            srgb_u8_to_lab([160, 50, 50]),
            srgb_u8_to_lab([245, 160, 150]),
        ];
        let (path, cost) = monotone_match(&src, &[10.0, 10.0, 10.0], &dst, None);
        assert_eq!(path.len(), 3);
        assert!(path[0] <= path[1] && path[1] <= path[2]);
        assert!(cost.is_finite());
    }

    #[test]
    fn test_tune_atlas_identity_and_edits() {
        let mut atlas = RgbImage::new(16, 16);
        let seeds = [
            [20, 20, 24],
            [180, 40, 40],
            [240, 140, 130],
            [40, 90, 200],
            [130, 180, 245],
        ];
        for y in 0..16 {
            for x in 0..16 {
                let c = seeds[((x / 4) + (y / 4)) as usize % seeds.len()];
                atlas.put_pixel(x, y, Rgb(c));
            }
        }
        let rec = json!({"enabled": true});
        let res = tune_atlas(&atlas, &seeds, &rec, None, "none", 0.1, 1, "", true, None, None)
            .unwrap();
        assert_eq!(res.info["identity"], json!(true));
        assert!(res.labels.is_some());
        assert_eq!(res.image.as_raw(), atlas.as_raw());

        // Merge two ramps and verify ramp count drops
        let ramps_before = res.info["ramps"].as_array().unwrap().len();
        assert!(ramps_before >= 2);
        let r0 = res.info["ramps"][0]["id"].as_str().unwrap().to_string();
        let r1 = res.info["ramps"][1]["id"].as_str().unwrap().to_string();
        let merged = merge_ramps(&rec, &res.info, &[r0, r1]).unwrap();
        let res2 = tune_atlas(&atlas, &seeds, &merged, None, "none", 0.1, 1, "", false, None, None)
            .unwrap();
        assert_eq!(res2.info["ramps"].as_array().unwrap().len(), ramps_before - 1);

        // Split the merged ramp back
        let big_id = res2.info["ramps"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["seeds"].as_array().unwrap().len() >= 2)
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let split = split_ramp(&merged, &res2.info, &big_id, "auto").unwrap();
        let res3 = tune_atlas(&atlas, &seeds, &split, None, "none", 0.1, 1, "", false, None, None)
            .unwrap();
        assert_eq!(res3.info["ramps"].as_array().unwrap().len(), ramps_before);
    }

    #[test]
    fn test_ramps_strip_and_anchors_roundtrip() {
        let input_ramps = vec![
            json!({
                "name": "Skin",
                "colors": ["#442222", "#cc8877", "#ffddcc"],
                "anchors": ["#442222", "#bb7766", "#ffddcc"],
            }),
            json!({
                "name": "Hair",
                "colors": ["#112244", "#3355aa", "#cc8877"], // duplicate #cc8877 dropped
            }),
        ];
        let (cols, meta, amap) = ramps_strip(&input_ramps);
        assert_eq!(cols.len(), 5);
        assert_eq!(amap.get("#cc8877").map(|s| s.as_str()), Some("#bb7766"));
        let meta_str = serde_json::to_string(&meta).unwrap();
        let ancs = anchors_from_map(&cols, &amap);
        assert!(ancs.is_some());
        let (parsed, authored) = palette_ramps(&cols, Some(&meta_str), ancs.as_deref());
        assert!(authored);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0]["name"], json!("Skin"));
        assert_eq!(parsed[0]["anchors"][1], json!("#bb7766"));
    }

    #[test]
    fn test_normalize_recipe_enabled_truthy_number() {
        assert_eq!(normalize_recipe(Some(&json!({"enabled": 1})))["enabled"], json!(true));
        assert_eq!(normalize_recipe(Some(&json!({"enabled": 0})))["enabled"], json!(false));
        assert_eq!(normalize_recipe(Some(&json!({"enabled": true})))["enabled"], json!(true));
        assert_eq!(normalize_recipe(Some(&json!({"enabled": false})))["enabled"], json!(false));
        assert_eq!(normalize_recipe(Some(&json!({"enabled": "yes"})))["enabled"], json!(false));
    }
}
