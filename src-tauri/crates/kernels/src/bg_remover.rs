//! Pure-Rust CIELAB border flood-fill background remover
//! Modified by the Polysprite contributors in 2026. Rust port of the modified Hunyuan3D-2 background remover.
//! See LICENSES/Tencent-Hunyuan3D-2.0-Community-License.txt and LICENSES/hunyuan3d/NOTICE.
//!
//! - Estimates background color from 4 corner patches (largest agreeing cluster, top bias).
//! - Guards non-plain/photo backgrounds via border uniformity (< 35% -> opaque RGBA).
//! - Runs adaptive Delta-E 4-connected border flood-fill with white-cloth ring guard.
//! - Optionally punches contrast-gated enclosed background pockets (arm/hair/lantern loops).
//! - Runs background-aware 2px linear edge un-premultiplication and prunes tiny bg-colored specks.

use std::collections::VecDeque;

use image::{DynamicImage, RgbaImage};
use serde_json::{json, Value};

const RING_DE2: f32 = 40.0 * 40.0;
const RING_FRAC: f32 = 0.66;

/// Exact sRGB -> OpenCV uint8-equivalent CIE Lab (L in 0..255 representing 0..100,
/// a and b offset by +128) so all Delta-E thresholds match `cv2.cvtColor(RGB2LAB)`.
#[inline]
fn rgb_u8_to_lab_u8(r: u8, g: u8, b: u8) -> [f32; 3] {
    #[inline]
    fn lin(u: u8) -> f32 {
        let c = u as f32 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    }
    #[inline]
    fn f(t: f32) -> f32 {
        if t > 0.0088564516 {
            t.cbrt()
        } else {
            7.787037 * t + 16.0 / 116.0
        }
    }
    // 256-entry table built with `lin` itself, so values match a direct call bit for bit.
    static LIN: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    let lut = LIN.get_or_init(|| std::array::from_fn(|i| lin(i as u8)));
    let rl = lut[r as usize];
    let gl = lut[g as usize];
    let bl = lut[b as usize];
    // D65 reference white: Xn=0.950456, Yn=1.0, Zn=1.088754 (OpenCV RGB2LAB constants)
    let x = (0.412453 * rl + 0.357580 * gl + 0.180423 * bl) / 0.950456;
    let y = 0.212671 * rl + 0.715160 * gl + 0.072169 * bl;
    let z = (0.019334 * rl + 0.119193 * gl + 0.950227 * bl) / 1.088754;
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    let l = if y > 0.0088564516 {
        116.0 * fy - 16.0
    } else {
        903.3 * y
    };
    let a = 500.0 * (fx - fy);
    let b_ch = 200.0 * (fy - fz);
    [
        (l * 2.55).clamp(0.0, 255.0),
        (a + 128.0).clamp(0.0, 255.0),
        (b_ch + 128.0).clamp(0.0, 255.0),
    ]
}

#[inline]
fn lab_de2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dl = (a[0] - b[0]) * (100.0 / 255.0);
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn percentile_f32(vals: &mut [f32], p: f32) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 1 {
        return vals[0];
    }
    let idx = (p.clamp(0.0, 100.0) / 100.0) * (n - 1) as f32;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f32;
    vals[lo] * (1.0 - frac) + vals[hi] * frac
}

fn median_3ch(samples: &[[f32; 3]]) -> [f32; 3] {
    let mut c0: Vec<f32> = samples.iter().map(|p| p[0]).collect();
    let mut c1: Vec<f32> = samples.iter().map(|p| p[1]).collect();
    let mut c2: Vec<f32> = samples.iter().map(|p| p[2]).collect();
    [median_f32(&mut c0), median_f32(&mut c1), median_f32(&mut c2)]
}

struct CcResult {
    n_labels: usize,
    labels: Vec<u32>,
    // (x, y, w, h, area) per label 0..n_labels
    stats: Vec<(usize, usize, usize, usize, usize)>,
}

fn connected_components(mask: &[bool], w: usize, h: usize, eight_conn: bool) -> CcResult {
    let mut labels = vec![0u32; w * h];
    let mut stats = vec![(0, 0, 0, 0, 0)];
    let mut q = VecDeque::new();
    let dirs4: &[(isize, isize)] = &[(-1, 0), (1, 0), (0, -1), (0, 1)];
    let dirs8: &[(isize, isize)] = &[
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ];
    let dirs = if eight_conn { dirs8 } else { dirs4 };

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if !mask[idx] || labels[idx] != 0 {
                continue;
            }
            let cid = stats.len() as u32;
            labels[idx] = cid;
            q.clear();
            q.push_back((x, y));
            let (mut x0, mut y0, mut x1, mut y1) = (x, y, x, y);
            let mut area = 0usize;
            while let Some((cx, cy)) = q.pop_front() {
                area += 1;
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);
                for &(dx, dy) in dirs {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                        let nidx = ny as usize * w + nx as usize;
                        if mask[nidx] && labels[nidx] == 0 {
                            labels[nidx] = cid;
                            q.push_back((nx as usize, ny as usize));
                        }
                    }
                }
            }
            stats.push((x0, y0, x1 - x0 + 1, y1 - y0 + 1, area));
        }
    }
    let n_labels = stats.len();
    CcResult {
        n_labels,
        labels,
        stats,
    }
}

/// Box dilation of radius `r` (kernel `(2r+1)x(2r+1)`), separable 1D horizontal + vertical.
fn dilate_box(mask: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    let mut tmp = vec![false; w * h];
    for y in 0..h {
        let row = &mask[y * w..(y + 1) * w];
        let out = &mut tmp[y * w..(y + 1) * w];
        let mut cnt = 0usize;
        for x in 0..w.min(r + 1) {
            if row[x] {
                cnt += 1;
            }
        }
        for x in 0..w {
            out[x] = cnt > 0;
            if x >= r && row[x - r] {
                cnt -= 1;
            }
            if x + r + 1 < w && row[x + r + 1] {
                cnt += 1;
            }
        }
    }
    let mut out = vec![false; w * h];
    for x in 0..w {
        let mut cnt = 0usize;
        for y in 0..h.min(r + 1) {
            if tmp[y * w + x] {
                cnt += 1;
            }
        }
        for y in 0..h {
            out[y * w + x] = cnt > 0;
            if y >= r && tmp[(y - r) * w + x] {
                cnt -= 1;
            }
            if y + r + 1 < h && tmp[(y + r + 1) * w + x] {
                cnt += 1;
            }
        }
    }
    out
}

fn ring_is_subject(
    de2: &[f32],
    w: usize,
    x0: usize,
    y0: usize,
    sw: usize,
    sh: usize,
    sub: &[bool],
    exclude_global: Option<&[bool]>,
) -> bool {
    let d9 = dilate_box(sub, sw, sh, 4);
    let d5 = dilate_box(sub, sw, sh, 2);
    let mut total = 0usize;
    let mut strong = 0usize;
    for ly in 0..sh {
        let gy = y0 + ly;
        for lx in 0..sw {
            let lidx = ly * sw + lx;
            if !d9[lidx] || d5[lidx] {
                continue;
            }
            let gidx = gy * w + (x0 + lx);
            if let Some(ex) = exclude_global {
                if ex[gidx] {
                    continue;
                }
            }
            total += 1;
            if de2[gidx] > RING_DE2 {
                strong += 1;
            }
        }
    }
    total > 0 && (strong as f32 / total as f32) >= RING_FRAC
}

fn nearest_solid_rgb(
    rgb: &[[u8; 3]],
    w: usize,
    h: usize,
    solid_mask: &[bool],
    target_mask: &[bool],
    steps: usize,
) -> (Vec<[f32; 3]>, Vec<bool>) {
    let n = w * h;
    let mut known = solid_mask.to_vec();
    let mut filled = vec![[0.0f32; 3]; n];
    for i in 0..n {
        if known[i] {
            filled[i] = [rgb[i][0] as f32, rgb[i][1] as f32, rgb[i][2] as f32];
        }
    }
    let mut next_known = known.clone();
    let mut next_filled = filled.clone();
    for _ in 0..steps {
        let mut any_upd = false;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if !target_mask[idx] || known[idx] {
                    continue;
                }
                let mut cnt = 0.0f32;
                let mut sum = [0.0f32; 3];
                for dy in -1isize..=1 {
                    let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    for dx in -1isize..=1 {
                        let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                        let nidx = ny * w + nx;
                        if known[nidx] {
                            cnt += 1.0;
                            sum[0] += filled[nidx][0];
                            sum[1] += filled[nidx][1];
                            sum[2] += filled[nidx][2];
                        }
                    }
                }
                if cnt > 0.5 {
                    next_filled[idx] = [sum[0] / cnt, sum[1] / cnt, sum[2] / cnt];
                    next_known[idx] = true;
                    any_upd = true;
                }
            }
        }
        if !any_upd {
            break;
        }
        known.copy_from_slice(&next_known);
        filled.copy_from_slice(&next_filled);
    }
    (filled, known)
}

/// Pure-Rust CIELAB border flood-fill background remover matching `bg_remover.floodfill_remove_bg`.
pub fn floodfill_remove_bg(
    img: &DynamicImage,
    punch_pockets: bool,
    decontaminate_edges: bool,
) -> (RgbaImage, Value) {
    let rgb_img = img.to_rgb8();
    let (w_u, h_u) = rgb_img.dimensions();
    let (w, h) = (w_u as usize, h_u as usize);
    let raw = rgb_img.as_raw();
    let rgb: Vec<[u8; 3]> = raw.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();

    if h < 4 || w < 4 {
        let mut out = RgbaImage::new(w_u, h_u);
        for (i, p) in out.pixels_mut().enumerate() {
            *p = image::Rgba([rgb[i][0], rgb[i][1], rgb[i][2], 255]);
        }
        return (
            out,
            json!({
                "is_plain": false,
                "uniform_frac": 0.0,
                "bg_rgb": [0, 0, 0],
                "tol": 0.0,
                "pockets_punched": 0,
            }),
        );
    }

    let lab: Vec<[f32; 3]> = rgb
        .iter()
        .map(|p| rgb_u8_to_lab_u8(p[0], p[1], p[2]))
        .collect();

    // 1. Estimate background color from 4 corner patches
    let cs = 16usize.min(2usize.max(w.min(h) / 16));
    let corner_ranges = [
        (0..cs, 0..cs),
        (0..cs, (w - cs)..w),
        ((h - cs)..h, 0..cs),
        ((h - cs)..h, (w - cs)..w),
    ];
    let mut corners_lab: [Vec<[f32; 3]>; 4] = Default::default();
    let mut corners_rgb: [Vec<[f32; 3]>; 4] = Default::default();
    let mut c_meds = [[0.0f32; 3]; 4];
    for i in 0..4 {
        let (ref yr, ref xr) = corner_ranges[i];
        let mut ls = Vec::with_capacity(cs * cs);
        let mut rs = Vec::with_capacity(cs * cs);
        for y in yr.clone() {
            for x in xr.clone() {
                let idx = y * w + x;
                ls.push(lab[idx]);
                rs.push([rgb[idx][0] as f32, rgb[idx][1] as f32, rgb[idx][2] as f32]);
            }
        }
        c_meds[i] = median_3ch(&ls);
        corners_lab[i] = ls;
        corners_rgb[i] = rs;
    }

    let mut best_grp = vec![0usize];
    for i in 0..4 {
        let mut grp = Vec::new();
        for j in 0..4 {
            if lab_de2(c_meds[i], c_meds[j]) <= 14.0 * 14.0 {
                grp.push(j);
            }
        }
        let g_sum: usize = grp.iter().sum();
        let b_sum: usize = best_grp.iter().sum();
        if grp.len() > best_grp.len() || (grp.len() == best_grp.len() && g_sum < b_sum) {
            best_grp = grp;
        }
    }

    let mut agree_lab = Vec::new();
    let mut agree_rgb = Vec::new();
    for &i in &best_grp {
        agree_lab.extend_from_slice(&corners_lab[i]);
        agree_rgb.extend_from_slice(&corners_rgb[i]);
    }
    let bg_lab = median_3ch(&agree_lab);
    let bg_rgb = median_3ch(&agree_rgb);

    // Border uniformity check
    let mut border_de = Vec::with_capacity(2 * w + 2 * h);
    for x in 0..w {
        border_de.push(lab_de2(lab[x], bg_lab).sqrt());
        border_de.push(lab_de2(lab[(h - 1) * w + x], bg_lab).sqrt());
    }
    for y in 0..h {
        border_de.push(lab_de2(lab[y * w], bg_lab).sqrt());
        border_de.push(lab_de2(lab[y * w + (w - 1)], bg_lab).sqrt());
    }
    let uniform_frac =
        border_de.iter().filter(|&&d| d <= 18.0).count() as f32 / border_de.len() as f32;
    if uniform_frac < 0.35 {
        let mut out = RgbaImage::new(w_u, h_u);
        for (i, p) in out.pixels_mut().enumerate() {
            *p = image::Rgba([rgb[i][0], rgb[i][1], rgb[i][2], 255]);
        }
        return (
            out,
            json!({
                "is_plain": false,
                "uniform_frac": (uniform_frac * 1000.0).round() / 1000.0,
                "bg_rgb": [bg_rgb[0].round() as i32, bg_rgb[1].round() as i32, bg_rgb[2].round() as i32],
                "tol": 0.0,
                "pockets_punched": 0,
            }),
        );
    }

    let mut inliers: Vec<f32> = border_de.iter().copied().filter(|&d| d <= 22.0).collect();
    let mut bg_spread = if inliers.is_empty() {
        0.0
    } else {
        percentile_f32(&mut inliers, 95.0)
    };
    let mut corner_des: Vec<f32> = agree_lab
        .iter()
        .map(|&l| lab_de2(l, bg_lab).sqrt())
        .collect();
    let corner_spread = percentile_f32(&mut corner_des, 95.0);
    bg_spread = bg_spread.min(corner_spread * 2.0 + 2.0);
    let tol = (bg_spread * 1.5 + 7.5).clamp(9.0, 20.0);

    // 2. Border-seeded 4-connected flood-fill in perceptual CIELAB distance
    let de2: Vec<f32> = lab.iter().map(|&l| lab_de2(l, bg_lab)).collect();
    let tol2 = tol * tol;
    let close_mask: Vec<bool> = de2.iter().map(|&d| d <= tol2).collect();
    let cc = connected_components(&close_mask, w, h, false);

    let mut on_border = vec![false; cc.n_labels];
    for x in 0..w {
        let a = cc.labels[x] as usize;
        let b = cc.labels[(h - 1) * w + x] as usize;
        if a > 0 {
            on_border[a] = true;
        }
        if b > 0 {
            on_border[b] = true;
        }
    }
    for y in 0..h {
        let a = cc.labels[y * w] as usize;
        let b = cc.labels[y * w + (w - 1)] as usize;
        if a > 0 {
            on_border[a] = true;
        }
        if b > 0 {
            on_border[b] = true;
        }
    }

    let mut corner_ids = vec![false; cc.n_labels];
    let min_corner_cnt = (cs * cs) / 4;
    for &i in &best_grp {
        let (ref yr, ref xr) = corner_ranges[i];
        let mut counts = std::collections::HashMap::<usize, usize>::new();
        for y in yr.clone() {
            for x in xr.clone() {
                let k = cc.labels[y * w + x] as usize;
                if k > 0 {
                    *counts.entry(k).or_insert(0) += 1;
                }
            }
        }
        for (k, c) in counts {
            if c >= min_corner_cnt {
                corner_ids[k] = true;
            }
        }
    }

    let mut lut = vec![false; cc.n_labels];
    let mut deferred = Vec::new();
    let has_corner = corner_ids.iter().any(|&v| v);
    if has_corner {
        let main_area = (1..cc.n_labels)
            .filter(|&k| corner_ids[k])
            .map(|k| cc.stats[k].4)
            .max()
            .unwrap_or(0);
        for k in 1..cc.n_labels {
            if !on_border[k] {
                continue;
            }
            let area = cc.stats[k].4;
            if corner_ids[k] || area < 64 || area * 2 >= main_area {
                lut[k] = true;
            } else {
                deferred.push(k);
            }
        }
    } else {
        for k in 1..cc.n_labels {
            if on_border[k] {
                lut[k] = true;
            }
        }
    }

    let mut bg_mask: Vec<bool> = cc.labels.iter().map(|&l| lut[l as usize]).collect();
    for k in deferred {
        let (bx, by, bw, bh, _) = cc.stats[k];
        let y0 = by.saturating_sub(6);
        let y1 = (by + bh + 6).min(h);
        let x0 = bx.saturating_sub(6);
        let x1 = (bx + bw + 6).min(w);
        let (sw, sh) = (x1 - x0, y1 - y0);
        let mut sub = vec![false; sw * sh];
        for ly in 0..sh {
            for lx in 0..sw {
                if cc.labels[(y0 + ly) * w + (x0 + lx)] as usize == k {
                    sub[ly * sw + lx] = true;
                }
            }
        }
        if ring_is_subject(&de2, w, x0, y0, sw, sh, &sub, Some(&bg_mask)) {
            for ly in 0..sh {
                for lx in 0..sw {
                    if sub[ly * sw + lx] {
                        bg_mask[(y0 + ly) * w + (x0 + lx)] = true;
                    }
                }
            }
        }
    }

    // 3. Enclosed background-pocket punch
    let mut pockets_punched = 0usize;
    if punch_pockets {
        let pocket_tol = (tol * 0.75).min(7.5);
        let ptol2 = pocket_tol * pocket_tol;
        let gray: Vec<f32> = rgb
            .iter()
            .map(|p| 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32)
            .collect();
        let mut cand_in = vec![false; w * h];
        let mut any_cand = false;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if bg_mask[idx] || de2[idx] > ptol2 {
                    continue;
                }
                let mut sum = 0.0f32;
                let mut sum2 = 0.0f32;
                for dy in -1isize..=1 {
                    let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    for dx in -1isize..=1 {
                        let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                        let g = gray[ny * w + nx];
                        sum += g;
                        sum2 += g * g;
                    }
                }
                let m = sum / 9.0;
                let var = (sum2 / 9.0 - m * m).max(0.0);
                if var.sqrt() < 3.2 {
                    cand_in[idx] = true;
                    any_cand = true;
                }
            }
        }
        if any_cand {
            let pcc = connected_components(&cand_in, w, h, false);
            let max_area = ((h * w) as f32 * 0.15) as usize;
            let core_lim2 = (4.2f32.min(pocket_tol * 0.65)).powi(2);
            let p90_lim2 = (6.0f32.min(pocket_tol * 0.85)).powi(2);
            for cid in 1..pcc.n_labels {
                let (bx, by, bw, bh, area) = pcc.stats[cid];
                if area < 32 || area > max_area {
                    continue;
                }
                let y0 = by.saturating_sub(6);
                let y1 = (by + bh + 6).min(h);
                let x0 = bx.saturating_sub(6);
                let x1 = (bx + bw + 6).min(w);
                let (sw, sh) = (x1 - x0, y1 - y0);
                let mut sub = vec![false; sw * sh];
                let mut sub_de2 = Vec::with_capacity(area);
                for ly in 0..sh {
                    for lx in 0..sw {
                        let gidx = (y0 + ly) * w + (x0 + lx);
                        if pcc.labels[gidx] as usize == cid {
                            sub[ly * sw + lx] = true;
                            sub_de2.push(de2[gidx]);
                        }
                    }
                }
                let med = median_f32(&mut sub_de2);
                let p90 = percentile_f32(&mut sub_de2, 90.0);
                if med > core_lim2 || p90 > p90_lim2 {
                    continue;
                }
                if ring_is_subject(&de2, w, x0, y0, sw, sh, &sub, None) {
                    for ly in 0..sh {
                        for lx in 0..sw {
                            if sub[ly * sw + lx] {
                                bg_mask[(y0 + ly) * w + (x0 + lx)] = true;
                            }
                        }
                    }
                    pockets_punched += 1;
                }
            }
        }
    }

    // 4. Background-aware 2px edge un-premultiplication & speck pruning
    let mut alpha: Vec<u8> = bg_mask.iter().map(|&b| if b { 0 } else { 255 }).collect();
    let mut out_rgb = rgb.clone();
    if decontaminate_edges && bg_mask.iter().any(|&b| b) {
        let dil = dilate_box(&bg_mask, w, h, 2);
        let mut edge_band = vec![false; w * h];
        let mut solid_fg = vec![false; w * h];
        let (mut has_edge, mut has_solid) = (false, false);
        for i in 0..w * h {
            if dil[i] && !bg_mask[i] {
                edge_band[i] = true;
                has_edge = true;
            } else if !bg_mask[i] {
                solid_fg[i] = true;
                has_solid = true;
            }
        }
        if has_edge && has_solid {
            let (f_img, valid_f) = nearest_solid_rgb(&rgb, w, h, &solid_fg, &edge_band, 3);
            for i in 0..w * h {
                if !edge_band[i] || !valid_f[i] {
                    continue;
                }
                let p = [rgb[i][0] as f32, rgb[i][1] as f32, rgb[i][2] as f32];
                let f = f_img[i];
                let fb = [f[0] - bg_rgb[0], f[1] - bg_rgb[1], f[2] - bg_rgb[2]];
                let pb = [p[0] - bg_rgb[0], p[1] - bg_rgb[1], p[2] - bg_rgb[2]];
                let fb_n2 = fb[0] * fb[0] + fb[1] * fb[1] + fb[2] * fb[2];
                if fb_n2 < 25.0 * 25.0 {
                    continue;
                }
                let af = ((pb[0] * fb[0] + pb[1] * fb[1] + pb[2] * fb[2]) / fb_n2.max(1.0))
                    .clamp(0.0, 1.0);
                if af >= 0.94 {
                    continue;
                }
                let err = (0..3)
                    .map(|c| (p[c] - (af * f[c] + (1.0 - af) * bg_rgb[c])).abs())
                    .fold(0.0f32, f32::max);
                if err > 32.0 {
                    continue;
                }
                if af < 0.14 {
                    alpha[i] = 0;
                } else {
                    alpha[i] = (af * 255.0).round().clamp(1.0, 254.0) as u8;
                    out_rgb[i] = [
                        f[0].round().clamp(0.0, 255.0) as u8,
                        f[1].round().clamp(0.0, 255.0) as u8,
                        f[2].round().clamp(0.0, 255.0) as u8,
                    ];
                }
            }
        }

        // Prune tiny bg-colored specks (<= 10 px, mean de < 24)
        let fg_bin: Vec<bool> = alpha.iter().map(|&a| a > 0).collect();
        let sp = connected_components(&fg_bin, w, h, true);
        if sp.n_labels > 2 {
            for cid in 1..sp.n_labels {
                let (bx, by, bw, bh, area) = sp.stats[cid];
                if area > 10 {
                    continue;
                }
                let mut sum_de2 = 0.0f32;
                let mut cnt = 0usize;
                for y in by..by + bh {
                    for x in bx..bx + bw {
                        let idx = y * w + x;
                        if sp.labels[idx] as usize == cid {
                            sum_de2 += de2[idx];
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 && (sum_de2 / cnt as f32) < 24.0 * 24.0 {
                    for y in by..by + bh {
                        for x in bx..bx + bw {
                            let idx = y * w + x;
                            if sp.labels[idx] as usize == cid {
                                alpha[idx] = 0;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut out = RgbaImage::new(w_u, h_u);
    for (i, p) in out.pixels_mut().enumerate() {
        if alpha[i] == 0 {
            *p = image::Rgba([0, 0, 0, 0]);
        } else {
            *p = image::Rgba([out_rgb[i][0], out_rgb[i][1], out_rgb[i][2], alpha[i]]);
        }
    }
    (
        out,
        json!({
            "is_plain": true,
            "uniform_frac": (uniform_frac * 1000.0).round() / 1000.0,
            "bg_rgb": [bg_rgb[0].round() as i32, bg_rgb[1].round() as i32, bg_rgb[2].round() as i32],
            "bg_spread": (bg_spread * 100.0).round() / 100.0,
            "tol": (tol * 100.0).round() / 100.0,
            "pockets_punched": pockets_punched,
        }),
    )
}

/// Preserve already-transparent cutouts (>2% transparent pixels); otherwise remove plain bg.
pub fn remove_bg_if_opaque(img: &DynamicImage) -> RgbaImage {
    let rgba = img.to_rgba8();
    let total = (rgba.width() * rgba.height()) as usize;
    if total > 0 {
        let trans = rgba.pixels().filter(|p| p[3] < 16).count();
        if (trans as f32 / total as f32) > 0.02 {
            return rgba;
        }
    }
    floodfill_remove_bg(img, true, true).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn test_floodfill_removes_plain_white_bg() {
        let mut img = RgbImage::from_pixel(64, 64, Rgb([245, 245, 245]));
        for y in 16..48 {
            for x in 16..48 {
                img.put_pixel(x, y, Rgb([40, 80, 200]));
            }
        }
        let (out, info) = floodfill_remove_bg(&DynamicImage::ImageRgb8(img), true, true);
        assert_eq!(info["is_plain"], true);
        assert_eq!(out.get_pixel(0, 0)[3], 0);
        assert_eq!(out.get_pixel(32, 32)[3], 255);
    }
}
