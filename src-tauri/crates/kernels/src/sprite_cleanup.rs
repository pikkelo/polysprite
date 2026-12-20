//! Unified 4-pass native 1x pixel-sprite alpha cleanup (8-way D8 symmetric).
//!
//! Operates directly on raw 1x RGBA output (preserving hidden flat-backdrop RGB on
//! transparent pixels) plus optional continuous decoder alpha in `[0, 1]`:
//!   1. Trapped matte gaps, hair loops, detached matte islands, hairline slits & crevices
//!   2. Safe enclosed paint pinhole & double-outline sticker keyline repair
//!   3. Exterior matte-line fringe shaving with global connectivity protection
//!   4. Detached tiny matte / neutral-blend specks
//!
//! Works uniformly across white, grey, and colored flat backdrops and black, grey,
//! dark-colored, or chromatic outlines while leaving lacy un-outlined cutouts open.

use std::collections::VecDeque;

pub const DEFAULT_HOLE_AREA: usize = 12;

const LUMA: [f32; 3] = [0.299, 0.587, 0.114];
const DIRS4: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
const DIRS8: [(isize, isize); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];
const DIAGS: [(isize, isize); 4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)];

pub struct SpriteCleanupResult {
    pub removed: Vec<bool>,
    pub filled: Vec<bool>,
}

#[derive(Clone, Copy)]
struct BBox {
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
}

impl BBox {
    fn expanded(self, h: usize, w: usize, margin: usize) -> BBox {
        BBox {
            y0: self.y0.saturating_sub(margin),
            y1: (self.y1 + margin).min(h),
            x0: self.x0.saturating_sub(margin),
            x1: (self.x1 + margin).min(w),
        }
    }
    fn h(self) -> usize {
        self.y1 - self.y0
    }
    fn w(self) -> usize {
        self.x1 - self.x0
    }
}

#[inline]
fn rgb_at(rgba: &[u8], idx: usize) -> [f32; 3] {
    let o = idx * 4;
    [rgba[o] as f32, rgba[o + 1] as f32, rgba[o + 2] as f32]
}

#[inline]
fn max_abs_diff(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0])
        .abs()
        .max((a[1] - b[1]).abs())
        .max((a[2] - b[2]).abs())
}

#[inline]
fn l2_diff(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    (dr * dr + dg * dg + db * db).sqrt()
}

#[inline]
fn chroma_rgb(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

#[inline]
fn max_chan(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2])
}

#[inline]
fn luma_rgb(c: [f32; 3]) -> f32 {
    c[0] * LUMA[0] + c[1] * LUMA[1] + c[2] * LUMA[2]
}

fn percentile_linear(vals: &mut [f32], q: f64) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 1 {
        return vals[0];
    }
    let pos = (q / 100.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = (pos - lo as f64) as f32;
    vals[lo] * (1.0 - frac) + vals[hi] * frac
}

fn median_f32(vals: &mut [f32]) -> f32 {
    percentile_linear(vals, 50.0)
}

fn median_rgb(samples: &[[f32; 3]]) -> [f32; 3] {
    let mut r: Vec<f32> = samples.iter().map(|c| c[0]).collect();
    let mut g: Vec<f32> = samples.iter().map(|c| c[1]).collect();
    let mut b: Vec<f32> = samples.iter().map(|c| c[2]).collect();
    [median_f32(&mut r), median_f32(&mut g), median_f32(&mut b)]
}

fn is_border(y: usize, x: usize, h: usize, w: usize) -> bool {
    y == 0 || y + 1 == h || x == 0 || x + 1 == w
}

fn dilate(mask: &[bool], h: usize, w: usize, eight: bool) -> Vec<bool> {
    let mut out = mask.to_vec();
    let dirs: &[(isize, isize)] = if eight { &DIRS8 } else { &DIRS4 };
    for y in 0..h {
        for x in 0..w {
            if !mask[y * w + x] {
                continue;
            }
            for &(dy, dx) in dirs {
                let yy = y as isize + dy;
                let xx = x as isize + dx;
                if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                    out[yy as usize * w + xx as usize] = true;
                }
            }
        }
    }
    out
}

fn dilate_iters(mask: &[bool], h: usize, w: usize, eight: bool, iters: usize) -> Vec<bool> {
    let mut cur = mask.to_vec();
    for _ in 0..iters {
        cur = dilate(&cur, h, w, eight);
    }
    cur
}

fn erode4(mask: &[bool], h: usize, w: usize) -> Vec<bool> {
    let mut out = vec![false; h * w];
    for y in 0..h {
        for x in 0..w {
            if !mask[y * w + x] {
                continue;
            }
            // Match scipy.ndimage.binary_erosion default border_value=0:
            // border pixels have an implicit false neighbor outside the image.
            if y == 0 || y + 1 == h || x == 0 || x + 1 == w {
                continue;
            }
            if mask[(y - 1) * w + x]
                && mask[(y + 1) * w + x]
                && mask[y * w + (x - 1)]
                && mask[y * w + (x + 1)]
            {
                out[y * w + x] = true;
            }
        }
    }
    out
}

fn erode4_iters(mask: &[bool], h: usize, w: usize, iters: usize) -> Vec<bool> {
    let mut cur = mask.to_vec();
    for _ in 0..iters {
        cur = erode4(&cur, h, w);
    }
    cur
}

fn propagate4(seed: &[bool], mask: &[bool], h: usize, w: usize) -> Vec<bool> {
    let mut out = vec![false; h * w];
    let mut q = VecDeque::new();
    for i in 0..(h * w) {
        if seed[i] && mask[i] {
            out[i] = true;
            q.push_back(i);
        }
    }
    while let Some(i) = q.pop_front() {
        let y = (i / w) as isize;
        let x = (i % w) as isize;
        for &(dy, dx) in &DIRS4 {
            let yy = y + dy;
            let xx = x + dx;
            if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                let ni = yy as usize * w + xx as usize;
                if mask[ni] && !out[ni] {
                    out[ni] = true;
                    q.push_back(ni);
                }
            }
        }
    }
    out
}

fn label_components(mask: &[bool], h: usize, w: usize, eight: bool) -> (Vec<u32>, usize, Vec<usize>, Vec<BBox>) {
    let mut labels = vec![0u32; h * w];
    let mut areas = vec![0usize];
    let mut bboxes = vec![BBox { y0: 0, y1: 0, x0: 0, x1: 0 }];
    let mut q = VecDeque::new();
    let dirs: &[(isize, isize)] = if eight { &DIRS8 } else { &DIRS4 };
    let mut count = 0usize;

    for y in 0..h {
        for x in 0..w {
            let start = y * w + x;
            if !mask[start] || labels[start] != 0 {
                continue;
            }
            count += 1;
            let cid = count as u32;
            labels[start] = cid;
            q.push_back(start);
            let mut area = 0usize;
            let (mut y0, mut y1, mut x0, mut x1) = (y, y + 1, x, x + 1);

            while let Some(i) = q.pop_front() {
                area += 1;
                let cy = i / w;
                let cx = i % w;
                if cy < y0 { y0 = cy; }
                if cy + 1 > y1 { y1 = cy + 1; }
                if cx < x0 { x0 = cx; }
                if cx + 1 > x1 { x1 = cx + 1; }
                for &(dy, dx) in dirs {
                    let yy = cy as isize + dy;
                    let xx = cx as isize + dx;
                    if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                        let ni = yy as usize * w + xx as usize;
                        if mask[ni] && labels[ni] == 0 {
                            labels[ni] = cid;
                            q.push_back(ni);
                        }
                    }
                }
            }
            areas.push(area);
            bboxes.push(BBox { y0, y1, x0, x1 });
        }
    }
    (labels, count, areas, bboxes)
}

fn count_components8(mask: &[bool], h: usize, w: usize) -> usize {
    let mut vis = vec![false; h * w];
    let mut q = VecDeque::new();
    let mut count = 0usize;
    for start in 0..(h * w) {
        if !mask[start] || vis[start] {
            continue;
        }
        count += 1;
        vis[start] = true;
        q.push_back(start);
        while let Some(i) = q.pop_front() {
            let y = (i / w) as isize;
            let x = (i % w) as isize;
            for &(dy, dx) in &DIRS8 {
                let yy = y + dy;
                let xx = x + dx;
                if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                    let ni = yy as usize * w + xx as usize;
                    if mask[ni] && !vis[ni] {
                        vis[ni] = true;
                        q.push_back(ni);
                    }
                }
            }
        }
    }
    count
}

fn estimate_flat_matte(rgba: &[u8], fg: &[bool], h: usize, w: usize) -> Option<[f32; 3]> {
    let n = h * w;
    let mut clear = vec![false; n];
    let mut border_clear = vec![false; n];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if !fg[i] {
                clear[i] = true;
                if is_border(y, x, h, w) {
                    border_clear[i] = true;
                }
            }
        }
    }
    let ext_clear = propagate4(&border_clear, &clear, h, w);
    let mut samples: Vec<[f32; 3]> = Vec::new();
    for i in 0..n {
        if border_clear[i] && ext_clear[i] {
            samples.push(rgb_at(rgba, i));
        }
    }
    if samples.len() < 16 {
        let dil = dilate_iters(fg, h, w, true, 3);
        samples.clear();
        for i in 0..n {
            if ext_clear[i] && dil[i] {
                samples.push(rgb_at(rgba, i));
            }
        }
        if samples.len() < 16 {
            samples.clear();
            for i in 0..n {
                if ext_clear[i] {
                    samples.push(rgb_at(rgba, i));
                }
            }
        }
    }
    if samples.len() < 16 {
        return None;
    }
    let matte = median_rgb(&samples);
    let mut diffs: Vec<f32> = samples.iter().map(|&c| max_abs_diff(c, matte)).collect();
    if percentile_linear(&mut diffs, 90.0) > 12.0 {
        return None;
    }
    if max_chan(matte) < 45.0 {
        return None;
    }
    Some(matte)
}

fn has_opposing_walls(
    patch: &[bool],
    contrast: &[bool],
    clear: &[bool],
    bh: usize,
    bw: usize,
    open_gap: bool,
) -> bool {
    // Check rows, then columns (transpose)
    for transposed in [false, true] {
        let (rows_n, cols_n) = if transposed { (bw, bh) } else { (bh, bw) };
        let at = |arr: &[bool], r: usize, c: usize| -> bool {
            if transposed {
                arr[c * bw + r]
            } else {
                arr[r * bw + c]
            }
        };
        let mut active_rows = 0usize;
        let mut direct_cnt = 0usize;
        let mut paired_cnt = 0usize;
        for r in 0..rows_n {
            let mut left = None;
            let mut right = 0usize;
            for c in 0..cols_n {
                if at(patch, r, c) {
                    if left.is_none() {
                        left = Some(c);
                    }
                    right = c;
                }
            }
            let Some(l) = left else { continue };
            active_rows += 1;
            if l > 0 && right + 1 < cols_n {
                let lo = l - 1;
                let hi = right + 1;
                let lw = at(contrast, r, lo);
                let rw = at(contrast, r, hi);
                let direct = lw && rw;
                if direct {
                    direct_cnt += 1;
                    paired_cnt += 1;
                } else if open_gap {
                    let lg = lo > 0 && at(clear, r, lo) && at(contrast, r, lo - 1);
                    let rg = hi + 1 < cols_n && at(clear, r, hi) && at(contrast, r, hi + 1);
                    if (lg && rw) || (lw && rg) {
                        paired_cnt += 1;
                    }
                }
            }
        }
        if active_rows == 0 {
            continue;
        }
        if (direct_cnt as f64) >= 0.50 * (active_rows as f64) {
            return true;
        }
        if open_gap && (paired_cnt as f64) >= 0.75 * (active_rows as f64) {
            return true;
        }
    }
    false
}

/// Exact check: `min_dist_to_bg(y, x) <= 4.0` (matches `ndi.distance_transform_edt(fg) <= 4.0`).
fn within_dist4_of_bg(fg: &[bool], h: usize, w: usize, y: usize, x: usize) -> bool {
    let y0 = y.saturating_sub(4);
    let y1 = (y + 5).min(h);
    let x0 = x.saturating_sub(4);
    let x1 = (x + 5).min(w);
    for yy in y0..y1 {
        let dy = yy as isize - y as isize;
        let dy2 = dy * dy;
        for xx in x0..x1 {
            let dx = xx as isize - x as isize;
            if dy2 + dx * dx <= 16 && !fg[yy * w + xx] {
                return true;
            }
        }
    }
    false
}

fn opposes(hole_pts: &[(usize, usize)], donor_pts: &[(usize, usize)]) -> bool {
    if hole_pts.is_empty() || donor_pts.is_empty() {
        return false;
    }
    let (mut hy_min, mut hy_max) = (usize::MAX, 0usize);
    let (mut hx_min, mut hx_max) = (usize::MAX, 0usize);
    for &(y, x) in hole_pts {
        hy_min = hy_min.min(y);
        hy_max = hy_max.max(y);
        hx_min = hx_min.min(x);
        hx_max = hx_max.max(x);
    }
    let (mut dy_min, mut dy_max) = (usize::MAX, 0usize);
    let (mut dx_min, mut dx_max) = (usize::MAX, 0usize);
    for &(y, x) in donor_pts {
        dy_min = dy_min.min(y);
        dy_max = dy_max.max(y);
        dx_min = dx_min.min(x);
        dx_max = dx_max.max(x);
    }
    (dy_min < hy_min && dy_max > hy_max) || (dx_min < hx_min && dx_max > hx_max)
}

fn tied_nearest_supported(
    hole_pts: &[(usize, usize)],
    hole_rgb: &[[f32; 3]],
    donor_pts: &[(usize, usize)],
    donor_rgb: &[[f32; 3]],
    tol: f32,
) -> bool {
    for (hi, &(hy, hx)) in hole_pts.iter().enumerate() {
        let mut min_d2 = usize::MAX;
        for &(dy, dx) in donor_pts {
            let d2 = hy.abs_diff(dy).pow(2) + hx.abs_diff(dx).pow(2);
            if d2 < min_d2 {
                min_d2 = d2;
            }
        }
        let mut ok = false;
        for (di, &(dy, dx)) in donor_pts.iter().enumerate() {
            let d2 = hy.abs_diff(dy).pow(2) + hx.abs_diff(dx).pow(2);
            if d2 == min_d2 && max_abs_diff(hole_rgb[hi], donor_rgb[di]) <= tol {
                ok = true;
                break;
            }
        }
        if !ok {
            return false;
        }
    }
    true
}

/// Runs the unified 4-pass 1x native pixel-sprite cleanup in-place on `rgba`.
///
/// `rgba` must be `w * h * 4` bytes with binary `0 / 255` alpha and intact hidden RGB on
/// transparent pixels. `alpha`, if provided, must be `w * h` continuous floats in `[0, 1]`.
pub fn clean_sprite_rgba(
    rgba: &mut [u8],
    w: usize,
    h: usize,
    alpha: Option<&[f32]>,
    fill_small_holes: bool,
    max_hole_area: usize,
) -> SpriteCleanupResult {
    let n = w * h;
    if n == 0 || rgba.len() < n * 4 {
        return SpriteCleanupResult {
            removed: vec![false; n],
            filled: vec![false; n],
        };
    }

    let orig_fg: Vec<bool> = (0..n).map(|i| rgba[i * 4 + 3] > 0).collect();
    let mut fg = orig_fg.clone();
    let matte_opt = estimate_flat_matte(rgba, &fg, h, w);

    let mut dist_m = vec![0.0f32; n];
    let mut dist_m_l2 = vec![0.0f32; n];
    let mut chroma = vec![0.0f32; n];
    let mut sticker = vec![false; n];
    let mut outlined = vec![false; n];
    let mut double_outline = vec![false; n];

    if let Some(matte) = matte_opt {
        for i in 0..n {
            let c = rgb_at(rgba, i);
            dist_m[i] = max_abs_diff(c, matte);
            dist_m_l2[i] = l2_diff(c, matte);
            chroma[i] = chroma_rgb(c);
        }

        // Subject classification on the original silhouette
        let (subjects, count, subj_area, _) = label_components(&fg, h, w, true);
        let not_fg: Vec<bool> = fg.iter().map(|&v| !v).collect();
        let dil_bg = dilate(&not_fg, h, w, false);
        let edge0: Vec<bool> = (0..n).map(|i| fg[i] && dil_bg[i]).collect();
        let matte_keyline: Vec<bool> = (0..n).map(|i| fg[i] && dist_m[i] <= 35.0).collect();
        let dil_keyline = dilate_iters(&matte_keyline, h, w, false, 2);

        let mut perim = vec![0usize; count + 1];
        let mut keyline_counts = vec![0usize; count + 1];
        let mut dark_edge_counts = vec![0usize; count + 1];
        let mut dark_body_counts = vec![0usize; count + 1];
        for i in 0..n {
            let s = subjects[i] as usize;
            if s == 0 {
                continue;
            }
            let dark = max_chan(rgb_at(rgba, i)) <= 80.0;
            if dark {
                dark_body_counts[s] += 1;
            }
            if edge0[i] {
                perim[s] += 1;
                if dil_keyline[i] {
                    keyline_counts[s] += 1;
                }
                if dark {
                    dark_edge_counts[s] += 1;
                }
            }
        }
        let mut sticker_subj = vec![false; count + 1];
        let mut outlined_subj = vec![false; count + 1];
        let mut dbl_subj = vec![false; count + 1];
        for s in 1..=count {
            sticker_subj[s] = perim[s] >= 24 && keyline_counts[s] * 2 >= perim[s];
            outlined_subj[s] = perim[s] >= 24
                && (dark_edge_counts[s] * 10 >= perim[s] * 3
                    || dark_body_counts[s] * 10 >= subj_area[s]);
            dbl_subj[s] = sticker_subj[s] && dark_edge_counts[s] * 2 >= perim[s];
        }
        for i in 0..n {
            let s = subjects[i] as usize;
            sticker[i] = sticker_subj[s];
            outlined[i] = outlined_subj[s];
            double_outline[i] = dbl_subj[s];
        }

        // ── Pass 1: Trapped matte gaps, hair loops, detached matte islands & hairline crevices ──
        let is_white_matte = matte[0].min(matte[1]).min(matte[2]) >= 230.0;
        let mut similar = vec![false; n];
        let mut frame_similar = vec![false; n];
        let mut clear = vec![false; n];
        let mut frame_clear = vec![false; n];
        let mut contrast = vec![false; n];
        let mut dark_wall = vec![false; n];
        let mut soft_matte = vec![false; n];
        let mut fg_similar = vec![false; n];

        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let a_val = alpha.map(|al| al[i].clamp(0.0, 1.0));
                let sim = dist_m[i] <= 20.0
                    || (a_val.is_some_and(|a| a < 0.88) && dist_m[i] <= 30.0);
                similar[i] = sim;
                let bdr = is_border(y, x, h, w);
                if bdr && sim {
                    frame_similar[i] = true;
                }
                let cl = sim && !orig_fg[i];
                clear[i] = cl;
                if bdr && cl {
                    frame_clear[i] = true;
                }
                let c = rgb_at(rgba, i);
                contrast[i] = fg[i] && dist_m_l2[i] >= 100.0;
                dark_wall[i] = fg[i] && luma_rgb(c) <= 75.0 && dist_m_l2[i] >= 200.0;
                soft_matte[i] = cl || (fg[i] && dist_m[i] <= 110.0 && chroma[i] <= 40.0);
                fg_similar[i] = fg[i] && sim;
            }
        }
        let color_exterior = propagate4(&frame_similar, &similar, h, w);
        let alpha_exterior = propagate4(&frame_clear, &clear, h, w);

        let core = erode4_iters(&fg, h, w, 2);
        let mut core_cnt = 0usize;
        let mut core_matte_cnt = 0usize;
        for i in 0..n {
            if core[i] {
                core_cnt += 1;
                if dist_m[i] <= 20.0 {
                    core_matte_cnt += 1;
                }
            }
        }
        let core_matte_frac = (core_matte_cnt as f64) / (core_cnt.max(1) as f64);

        let mut gap_removed = vec![false; n];
        let mut companions: Vec<(BBox, Vec<bool>)> = Vec::new();
        let (labels, comp_count, _, bboxes) = label_components(&fg_similar, h, w, true);

        for idx in 1..=comp_count {
            let bb = bboxes[idx];
            let ph = bb.h();
            let pw = bb.w();
            let b = bb.expanded(h, w, 2);
            let bh = b.h();
            let bw = b.w();
            let bn = bh * bw;

            let mut patch = vec![false; bn];
            let mut area = 0usize;
            let mut p_dm: Vec<f32> = Vec::new();
            let mut a_vals: Vec<f32> = Vec::new();
            let mut touches_frame = false;
            let mut is_sticker = false;
            let mut all_color_ext = true;
            let mut any_dist_le4 = false;

            for by in 0..bh {
                let gy = b.y0 + by;
                for bx in 0..bw {
                    let gx = b.x0 + bx;
                    let gi = gy * w + gx;
                    if labels[gi] == idx as u32 {
                        patch[by * bw + bx] = true;
                        area += 1;
                        p_dm.push(dist_m[gi]);
                        if let Some(al) = alpha {
                            a_vals.push(al[gi].clamp(0.0, 1.0));
                        }
                        if is_border(gy, gx, h, w) {
                            touches_frame = true;
                        }
                        if sticker[gi] {
                            is_sticker = true;
                        }
                        if !color_exterior[gi] {
                            all_color_ext = false;
                        }
                        if is_white_matte && !any_dist_le4 && within_dist4_of_bg(&fg, h, w, gy, gx) {
                            any_dist_le4 = true;
                        }
                    }
                }
            }
            if area == 0 {
                continue;
            }
            let p_dm_min = p_dm.iter().copied().fold(f32::INFINITY, f32::min);
            let p_dm_med = median_f32(&mut p_dm.clone());
            let a_med = if a_vals.is_empty() {
                1.0
            } else {
                median_f32(&mut a_vals.clone())
            };

            let dil_p = dilate(&patch, bh, bw, false);
            let mut rim_cnt = 0usize;
            let mut wall_cnt = 0usize;
            let mut bg_rim_cnt = 0usize;
            let mut mouth_cnt = 0usize;
            let mut bg_rim_dm_max = 0.0f32;
            let mut wall_contrast_cnt = 0usize;
            let mut wall_dark_cnt = 0usize;
            let mut wall_dark_wall_cnt = 0usize;
            let mut wall_dm_ge55 = 0usize;
            let mut wall_dm_ge60 = 0usize;
            let mut wall_dm_ge65 = 0usize;
            let mut bg_rim_mask = vec![false; bn];

            for by in 0..bh {
                let gy = b.y0 + by;
                for bx in 0..bw {
                    let bi = by * bw + bx;
                    if !(dil_p[bi] && !patch[bi]) {
                        continue;
                    }
                    rim_cnt += 1;
                    let gi = gy * w + (b.x0 + bx);
                    if fg[gi] {
                        wall_cnt += 1;
                        let wdm = dist_m_l2[gi];
                        if contrast[gi] {
                            wall_contrast_cnt += 1;
                        }
                        if max_chan(rgb_at(rgba, gi)) <= 42.0 {
                            wall_dark_cnt += 1;
                        }
                        if dark_wall[gi] {
                            wall_dark_wall_cnt += 1;
                        }
                        if wdm >= 55.0 {
                            wall_dm_ge55 += 1;
                        }
                        if wdm >= 60.0 {
                            wall_dm_ge60 += 1;
                        }
                        if wdm >= 65.0 {
                            wall_dm_ge65 += 1;
                        }
                    } else {
                        bg_rim_cnt += 1;
                        bg_rim_mask[bi] = true;
                        if dist_m[gi] > bg_rim_dm_max {
                            bg_rim_dm_max = dist_m[gi];
                        }
                    }
                    if alpha_exterior[gi] {
                        mouth_cnt += 1;
                    }
                }
            }

            let mark_patch = |dst: &mut [bool]| {
                for by in 0..bh {
                    let gy = b.y0 + by;
                    for bx in 0..bw {
                        if patch[by * bw + bx] {
                            dst[gy * w + (b.x0 + bx)] = true;
                        }
                    }
                }
            };

            if wall_cnt == 0 {
                let ok = area <= 64
                    && ((alpha.is_some() && a_med < 0.92) || (alpha.is_none() && area <= 16));
                if ok {
                    mark_patch(&mut gap_removed);
                }
                continue;
            }
            if area < 3 {
                continue;
            }
            let contrast_ratio = (wall_contrast_cnt as f64) / (wall_cnt as f64);

            if touches_frame {
                if !is_sticker
                    && ph.min(pw) == 1
                    && area <= 24
                    && p_dm_med <= 10.0
                    && (wall_dm_ge65 as f64) / (wall_cnt as f64) >= 0.85
                    && !a_vals.is_empty()
                {
                    let lt92 = a_vals.iter().filter(|&&v| v < 0.92).count();
                    if (lt92 as f64) / (a_vals.len() as f64) >= 0.50 {
                        mark_patch(&mut gap_removed);
                    }
                }
                continue;
            }

            let sub_contrast: Vec<bool> = (0..bn)
                .map(|bi| contrast[(b.y0 + bi / bw) * w + (b.x0 + bi % bw)])
                .collect();
            let sub_clear: Vec<bool> = (0..bn)
                .map(|bi| clear[(b.y0 + bi / bw) * w + (b.x0 + bi % bw)])
                .collect();
            let patch_eroded_any = erode4(&patch, bh, bw).iter().any(|&v| v);

            if p_dm_med <= 6.0 && contrast_ratio >= 0.80 {
                let min_mouth = if ph.min(pw) == 1 {
                    1
                } else if area <= 45 {
                    2
                } else {
                    4
                };
                let open_gap = area >= 4
                    && (patch_eroded_any || (!is_sticker && ph.min(pw) == 1))
                    && all_color_ext
                    && (mouth_cnt as f64) >= (min_mouth as f64).max(0.06 * (rim_cnt as f64))
                    && has_opposing_walls(&patch, &sub_contrast, &sub_clear, bh, bw, true);
                let wide_mouth = !is_sticker
                    && (mouth_cnt as f64) >= 0.35 * (rim_cnt as f64)
                    && (bg_rim_cnt == 0 || bg_rim_dm_max <= 35.0);
                let uncertain_pocket = !is_sticker
                    && !a_vals.is_empty()
                    && area <= 64
                    && ph.max(pw) <= 16
                    && bg_rim_cnt > 0
                    && (a_med < 0.85
                        || (mouth_cnt > 0
                            && (a_vals.iter().filter(|&&v| v < 0.75).count() as f64)
                                / (a_vals.len() as f64)
                                >= 0.25));
                if open_gap || wide_mouth || uncertain_pocket {
                    mark_patch(&mut gap_removed);
                    continue;
                }
                if area > 45
                    && ph.max(pw) > 12
                    && ph.min(pw) >= 2
                    && bg_rim_cnt == 0
                    && ph.max(pw) >= 4 * ph.min(pw)
                    && has_opposing_walls(&patch, &sub_contrast, &sub_clear, bh, bw, false)
                {
                    companions.push((b, patch));
                    continue;
                }
            }

            // Small exterior-mouth matte wedge between contrasting strands
            if !is_sticker
                && area <= 16
                && mouth_cnt > 0
                && p_dm_min <= 4.0
                && p_dm_med <= 16.0
                && contrast_ratio >= 0.80
                && has_opposing_walls(&patch, &sub_contrast, &sub_clear, bh, bw, true)
            {
                mark_patch(&mut gap_removed);
                continue;
            }

            // Strict 1px-wide hairline matte slit trapped between opposing dark strands/limbs
            if !is_sticker
                && bg_rim_cnt == 0
                && core_matte_frac < 0.06
                && ph.min(pw) <= 2
                && ph.max(pw) >= 4
                && ph.max(pw) <= 16
                && p_dm_min <= 2.0
                && p_dm_med <= 10.0
                && !patch_eroded_any
            {
                let max_run = if ph >= pw {
                    (0..bh)
                        .map(|r| (0..bw).filter(|&c| patch[r * bw + c]).count())
                        .max()
                        .unwrap_or(0)
                } else {
                    (0..bw)
                        .map(|c| (0..bh).filter(|&r| patch[r * bw + c]).count())
                        .max()
                        .unwrap_or(0)
                };
                if max_run == 1 && (wall_dark_wall_cnt as f64) / (wall_cnt as f64) >= 0.60 {
                    let sub_dw: Vec<bool> = (0..bn)
                        .map(|bi| dark_wall[(b.y0 + bi / bw) * w + (b.x0 + bi % bw)])
                        .collect();
                    let sub_sm: Vec<bool> = (0..bn)
                        .map(|bi| soft_matte[(b.y0 + bi / bw) * w + (b.x0 + bi % bw)])
                        .collect();
                    if has_opposing_walls(&patch, &sub_dw, &sub_sm, bh, bw, true) {
                        mark_patch(&mut gap_removed);
                        continue;
                    }
                }
            }

            // Small enclosed matte crevices (3..36 px); never punch matte keylines inside stickers
            if !is_sticker && bg_rim_cnt == 0 && area <= 36 {
                let a_min = if a_vals.is_empty() {
                    1.0
                } else {
                    a_vals.iter().copied().fold(f32::INFINITY, f32::min)
                };
                let white_ok = !is_white_matte || a_min < 0.92 || any_dist_le4;
                if white_ok
                    && core_matte_frac < 0.005
                    && p_dm_min <= 10.0
                    && p_dm_med <= 20.0
                    && (wall_dm_ge55 as f64) / (wall_cnt as f64) >= 0.85
                {
                    mark_patch(&mut gap_removed);
                    continue;
                }
                if white_ok
                    && (4..=24).contains(&area)
                    && p_dm_med <= 7.0
                    && percentile_linear(&mut p_dm.clone(), 90.0) <= 12.0
                    && (wall_dark_cnt as f64) / (wall_cnt as f64) >= 0.88
                {
                    mark_patch(&mut gap_removed);
                    continue;
                }
                if !a_vals.is_empty()
                    && area <= 24
                    && p_dm_med <= 14.0
                    && (wall_dm_ge65 as f64) / (wall_cnt as f64) >= 0.85
                    && a_med < 0.85
                {
                    mark_patch(&mut gap_removed);
                    continue;
                }
            }

            // Open matte bridge between two transparent pockets sharing the flat backdrop
            if !is_sticker
                && bg_rim_cnt > 0
                && area <= 64
                && p_dm_med <= 10.0
                && (wall_dm_ge60 as f64) / (wall_cnt as f64) >= 0.80
                && (bg_rim_cnt as f64) / (rim_cnt as f64) >= 0.25
                && bg_rim_dm_max <= 35.0
            {
                let sub_bg: Vec<bool> = (0..bn)
                    .map(|bi| !fg[(b.y0 + bi / bw) * w + (b.x0 + bi % bw)])
                    .collect();
                let (bg_lbl, _, _, _) = label_components(&sub_bg, bh, bw, false);
                let mut first_lbl = 0u32;
                let mut distinct = 0usize;
                for bi in 0..bn {
                    if bg_rim_mask[bi] {
                        let l = bg_lbl[bi];
                        if l != 0 && l != first_lbl {
                            distinct += 1;
                            if first_lbl == 0 {
                                first_lbl = l;
                            } else {
                                break;
                            }
                        }
                    }
                }
                if distinct >= 2 {
                    mark_patch(&mut gap_removed);
                    continue;
                }
            }
        }

        if !companions.is_empty() && gap_removed.iter().any(|&v| v) {
            let mut across_strand = gap_removed.clone();
            for _ in 0..4 {
                let d = dilate(&across_strand, h, w, false);
                for i in 0..n {
                    if d[i] && contrast[i] {
                        across_strand[i] = true;
                    }
                }
            }
            for (b, patch) in companions {
                let bh = b.h();
                let bw = b.w();
                let dil_p = dilate(&patch, bh, bw, false);
                let mut rim_cnt = 0usize;
                let mut hit_cnt = 0usize;
                for by in 0..bh {
                    let gy = b.y0 + by;
                    for bx in 0..bw {
                        let bi = by * bw + bx;
                        if dil_p[bi] && !patch[bi] {
                            rim_cnt += 1;
                            if across_strand[gy * w + (b.x0 + bx)] {
                                hit_cnt += 1;
                            }
                        }
                    }
                }
                if (hit_cnt as f64) >= 0.20 * (rim_cnt as f64) {
                    for by in 0..bh {
                        let gy = b.y0 + by;
                        for bx in 0..bw {
                            if patch[by * bw + bx] {
                                gap_removed[gy * w + (b.x0 + bx)] = true;
                            }
                        }
                    }
                }
            }
        }

        for i in 0..n {
            if gap_removed[i] {
                fg[i] = false;
            }
        }
    }

    // ── Pass 2: Safe D8-symmetric pinhole & double-outline sticker keyline repair ──
    let mut filled = vec![false; n];
    if fill_small_holes && max_hole_area >= 1 {
        let clear0: Vec<bool> = orig_fg.iter().map(|&v| !v).collect();
        let (holes, hole_count, h_areas, h_bboxes) = label_components(&clear0, h, w, false);
        let mut allowed = vec![false; hole_count + 1];
        for idx in 1..=hole_count {
            allowed[idx] = h_areas[idx] >= 1 && h_areas[idx] <= max_hole_area;
        }
        for y in 0..h {
            for x in 0..w {
                if is_border(y, x, h, w) {
                    let l = holes[y * w + x] as usize;
                    if l > 0 {
                        allowed[l] = false;
                    }
                }
            }
        }

        for idx in 1..=hole_count {
            if !allowed[idx] {
                continue;
            }
            let b = h_bboxes[idx].expanded(h, w, 1);
            let bh = b.h();
            let bw = b.w();
            let bn = bh * bw;
            let mut hole = vec![false; bn];
            let mut hole_pts = Vec::new();
            let mut hole_rgb = Vec::new();
            let mut h_dm = Vec::new();
            for by in 0..bh {
                let gy = b.y0 + by;
                for bx in 0..bw {
                    let gi = gy * w + (b.x0 + bx);
                    if holes[gi] == idx as u32 {
                        hole[by * bw + bx] = true;
                        hole_pts.push((by, bx));
                        hole_rgb.push(rgb_at(rgba, gi));
                        if matte_opt.is_some() {
                            h_dm.push(dist_m[gi]);
                        }
                    }
                }
            }
            let area = hole_pts.len();
            let dil4 = dilate(&hole, bh, bw, false);
            let dil8 = dilate(&hole, bh, bw, true);
            let mut rim_ok = true;
            let mut rim_pts = Vec::new();
            let mut rim_rgb = Vec::new();
            let mut rim8_pts = Vec::new();
            let mut rim8_rgb = Vec::new();
            let mut is_outlined = false;
            let mut is_dbl = false;

            for by in 0..bh {
                let gy = b.y0 + by;
                for bx in 0..bw {
                    let bi = by * bw + bx;
                    let gi = gy * w + (b.x0 + bx);
                    if dil4[bi] && !hole[bi] {
                        if !fg[gi] {
                            rim_ok = false;
                            break;
                        }
                        rim_pts.push((by, bx));
                        rim_rgb.push(rgb_at(rgba, gi));
                        if outlined[gi] {
                            is_outlined = true;
                        }
                        if double_outline[gi] {
                            is_dbl = true;
                        }
                    }
                    if dil8[bi] && fg[gi] {
                        rim8_pts.push((by, bx));
                        rim8_rgb.push(rgb_at(rgba, gi));
                    }
                }
                if !rim_ok {
                    break;
                }
            }
            if !rim_ok {
                continue;
            }

            let h_dm_med = if matte_opt.is_some() {
                median_f32(&mut h_dm.clone())
            } else {
                999.0
            };
            let fill_hole = |dst: &mut [bool]| {
                for &(by, bx) in &hole_pts {
                    dst[(b.y0 + by) * w + (b.x0 + bx)] = true;
                }
            };

            // Case A: Painted non-matte pinhole
            let min_dm = if is_outlined { 20.0 } else { 35.0 };
            if matte_opt.is_none() || h_dm_med >= min_dm {
                if rim8_rgb.len() >= 2 {
                    let mut d_near_max = 0.0f32;
                    for &hc in &hole_rgb {
                        let d = rim8_rgb
                            .iter()
                            .map(|&rc| max_abs_diff(hc, rc))
                            .fold(f32::INFINITY, f32::min);
                        if d > d_near_max {
                            d_near_max = d;
                        }
                    }
                    let ref_rgb = median_rgb(&hole_rgb);
                    let n_match = rim8_rgb
                        .iter()
                        .filter(|&&rc| max_abs_diff(rc, ref_rgb) <= 35.0)
                        .count();
                    if d_near_max <= 32.0 && n_match >= 2 {
                        fill_hole(&mut filled);
                        continue;
                    }
                }
            }

            // Case B: Double-outlined sticker keyline gap
            if is_dbl && matte_opt.is_some() && h_dm_med <= 35.0 {
                if erode4_iters(&hole, bh, bw, 2).iter().any(|&v| v) {
                    continue;
                }
                let mut wall_pts = Vec::new();
                let mut wall_or_matte = 0usize;
                for &(by, bx) in &rim_pts {
                    let gi = (b.y0 + by) * w + (b.x0 + bx);
                    let is_wall = dist_m_l2[gi] >= 100.0 || max_chan(rgb_at(rgba, gi)) <= 80.0;
                    let is_m = dist_m[gi] <= 45.0;
                    if is_wall {
                        wall_pts.push((by, bx));
                    }
                    if is_wall || is_m {
                        wall_or_matte += 1;
                    }
                }
                if (wall_or_matte as f64) / (rim_pts.len().max(1) as f64) >= 0.75
                    && wall_pts.len() >= 2
                    && opposes(&hole_pts, &wall_pts)
                {
                    fill_hole(&mut filled);
                    continue;
                }
            }

            // Case C: Small fill pinhole inside an outlined non-sticker sprite
            if is_outlined && !is_dbl && matte_opt.is_some() && area <= 4 {
                let ref_rgb = median_rgb(&hole_rgb);
                let mut don_pts = Vec::new();
                let mut don_rgb = Vec::new();
                for (ri, &rc) in rim_rgb.iter().enumerate() {
                    if max_abs_diff(rc, ref_rgb) <= 32.0 {
                        don_pts.push(rim_pts[ri]);
                        don_rgb.push(rc);
                    }
                }
                if don_pts.len() * 2 >= rim_pts.len()
                    && opposes(&hole_pts, &don_pts)
                    && tied_nearest_supported(&hole_pts, &hole_rgb, &don_pts, &don_rgb, 35.0)
                {
                    fill_hole(&mut filled);
                    continue;
                }
                let h_dm_max = h_dm.iter().copied().fold(0.0f32, f32::max);
                if h_dm_max >= 18.0 && !erode4(&hole, bh, bw).iter().any(|&v| v) && !rim8_rgb.is_empty() {
                    let mut d_near_max = 0.0f32;
                    for &hc in &hole_rgb {
                        let d = rim8_rgb
                            .iter()
                            .map(|&rc| max_abs_diff(hc, rc))
                            .fold(f32::INFINITY, f32::min);
                        if d > d_near_max {
                            d_near_max = d;
                        }
                    }
                    let don8_pts: Vec<(usize, usize)> = rim8_rgb
                        .iter()
                        .enumerate()
                        .filter(|&(_, &rc)| max_abs_diff(rc, ref_rgb) <= 35.0)
                        .map(|(i, _)| rim8_pts[i])
                        .collect();
                    if don8_pts.len() >= 2 && d_near_max <= 25.0 && opposes(&hole_pts, &don8_pts) {
                        fill_hole(&mut filled);
                        continue;
                    }
                }
            }
        }
    }

    for i in 0..n {
        if filled[i] {
            fg[i] = true;
        }
    }

    if let Some(matte) = matte_opt {
        // ── Pass 3: Exterior matte-line fringe shaving (4 passes) ──
        for _ in 0..4 {
            let not_fg: Vec<bool> = fg.iter().map(|&v| !v).collect();
            let mut bdr_bg = vec![false; n];
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    if !fg[i] && is_border(y, x, h, w) {
                        bdr_bg[i] = true;
                    }
                }
            }
            let ext_bg = propagate4(&bdr_bg, &not_fg, h, w);
            let dil_ext_bg = dilate(&ext_bg, h, w, false);
            let dil_not_fg4 = dilate(&not_fg, h, w, false);
            let dil_not_fg8 = dilate(&not_fg, h, w, true);

            let edge: Vec<bool> = (0..n)
                .map(|i| fg[i] && if sticker[i] { dil_ext_bg[i] } else { dil_not_fg4[i] })
                .collect();
            let interior: Vec<bool> = (0..n).map(|i| fg[i] && !edge[i]).collect();
            let int_matte: Vec<bool> = (0..n).map(|i| interior[i] && dist_m[i] <= 28.0).collect();
            let (im_lbl, _, im_areas, _) = label_components(&int_matte, h, w, true);
            let real_int_matte: Vec<bool> = (0..n)
                .map(|i| int_matte[i] && im_areas[im_lbl[i] as usize] >= 4)
                .collect();
            let trapped_matte: Vec<bool> = (0..n)
                .map(|i| int_matte[i] && !real_int_matte[i])
                .collect();

            let mut raw_cand = vec![false; n];
            let pale_band: Vec<bool> = (0..n)
                .map(|i| edge[i] && dist_m[i] <= 80.0 && chroma[i] <= 35.0)
                .collect();

            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    if !edge[i] {
                        continue;
                    }
                    let p = rgb_at(rgba, i);
                    let dm = dist_m[i];

                    let mut guarded = false;
                    for &(dy, dx) in &DIRS4 {
                        let yy = y as isize + dy;
                        let xx = x as isize + dx;
                        if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                            let ni = yy as usize * w + xx as usize;
                            if real_int_matte[ni] {
                                guarded = true;
                                break;
                            }
                            if interior[ni] && !int_matte[ni] {
                                if max_abs_diff(rgb_at(rgba, ni), p) <= 38.0 {
                                    guarded = true;
                                    break;
                                }
                            }
                        }
                    }
                    if guarded {
                        continue;
                    }

                    let mut has_nbr = false;
                    let mut e = [0.0f32; 3];
                    let mut e_dm = -1.0f32;
                    for &(dy, dx) in &DIRS8 {
                        let yy = y as isize + dy;
                        let xx = x as isize + dx;
                        if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                            let ni = yy as usize * w + xx as usize;
                            if fg[ni] {
                                has_nbr = true;
                                if dist_m_l2[ni] > e_dm {
                                    e_dm = dist_m_l2[ni];
                                    e = rgb_at(rgba, ni);
                                }
                            }
                        }
                    }
                    if !has_nbr {
                        if let Some(al) = alpha {
                            if al[i].clamp(0.0, 1.0) <= 0.70 && dm <= 60.0 {
                                raw_cand[i] = true;
                            }
                        } else if dm <= 24.0 {
                            raw_cand[i] = true;
                        }
                        continue;
                    }
                    if e_dm < 60.0 {
                        continue;
                    }

                    let a_val = alpha.map_or(1.0, |al| al[i].clamp(0.0, 1.0));
                    if dm <= 18.0 {
                        raw_cand[i] = true;
                        continue;
                    }

                    let e_luma = luma_rgb(e);
                    let e_strong = max_chan(e) <= 55.0
                        || (e_luma <= 75.0 && e_dm >= 240.0)
                        || (e_dm >= 125.0 && chroma_rgb(e) >= 40.0);

                    let axis = [matte[0] - e[0], matte[1] - e[1], matte[2] - e[2]];
                    let denom = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).max(1.0);
                    let t = ((p[0] - e[0]) * axis[0]
                        + (p[1] - e[1]) * axis[1]
                        + (p[2] - e[2]) * axis[2])
                        / denom;
                    let proj = [e[0] + t * axis[0], e[1] + t * axis[1], e[2] + t * axis[2]];
                    let perp = l2_diff(p, proj);

                    if a_val >= 0.92 && !e_strong {
                        if e_dm >= 210.0
                            && (0.45..=1.15).contains(&t)
                            && perp <= 10.0
                            && dist_m_l2[i] < e_dm - 28.0
                        {
                            raw_cand[i] = true;
                        }
                        continue;
                    }

                    let t_min = if a_val < 0.90 { 0.20 } else { 0.34 };
                    let perp_max = if a_val < 0.90 || t >= 0.65 { 26.0 } else { 18.0 };
                    if t >= t_min && t <= 1.15 && perp <= perp_max && dist_m_l2[i] < e_dm - 28.0 {
                        raw_cand[i] = true;
                    }
                }
            }

            // Diagonal notch tips touching transparent background diagonally
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    if !(fg[i]
                        && !edge[i]
                        && !sticker[i]
                        && dil_not_fg8[i]
                        && dist_m[i] <= 80.0
                        && chroma[i] <= 42.0)
                    {
                        continue;
                    }
                    let mut has_real_int = false;
                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            let yy = y as isize + dy;
                            let xx = x as isize + dx;
                            if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                                if real_int_matte[yy as usize * w + xx as usize] {
                                    has_real_int = true;
                                }
                            }
                        }
                    }
                    if has_real_int {
                        continue;
                    }
                    let mut has_diag_matte = false;
                    for &(dy, dx) in &DIAGS {
                        let yy = y as isize + dy;
                        let xx = x as isize + dx;
                        if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                            let ni = yy as usize * w + xx as usize;
                            if fg[ni] && dist_m[ni] <= 28.0 {
                                has_diag_matte = true;
                                break;
                            }
                        }
                    }
                    if has_diag_matte {
                        continue;
                    }

                    let mut card = Vec::with_capacity(4);
                    let mut n_trapped = 0usize;
                    for &(dy, dx) in &DIRS4 {
                        let yy = y as isize + dy;
                        let xx = x as isize + dx;
                        if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                            let ni = yy as usize * w + xx as usize;
                            if fg[ni] {
                                if trapped_matte[ni] {
                                    n_trapped += 1;
                                } else {
                                    card.push((rgb_at(rgba, ni), dist_m_l2[ni]));
                                }
                            }
                        }
                    }
                    if card.len() + n_trapped < 4 || card.len() < 3 {
                        continue;
                    }
                    let card_dm_min = card.iter().map(|c| c.1).fold(f32::INFINITY, f32::min);
                    let n_strong = card.iter().filter(|c| c.1 >= 180.0).count();
                    let a_val = alpha.map_or(1.0, |al| al[i].clamp(0.0, 1.0));
                    if n_trapped == 0 && chroma[i] <= 28.0 && card_dm_min >= 100.0 && n_strong >= 2 {
                        if dist_m[i] <= 16.0 || (dist_m[i] <= 24.0 && a_val < 0.92) {
                            raw_cand[i] = true;
                            continue;
                        }
                    }
                    if card_dm_min < 180.0 {
                        continue;
                    }
                    let e = card
                        .iter()
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .unwrap()
                        .0;
                    let p = rgb_at(rgba, i);
                    let axis = [matte[0] - e[0], matte[1] - e[1], matte[2] - e[2]];
                    let denom = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).max(1.0);
                    let t = ((p[0] - e[0]) * axis[0]
                        + (p[1] - e[1]) * axis[1]
                        + (p[2] - e[2]) * axis[2])
                        / denom;
                    let proj = [e[0] + t * axis[0], e[1] + t * axis[1], e[2] + t * axis[2]];
                    let perp = l2_diff(p, proj);
                    if t >= 0.65 && perp <= 16.0 {
                        raw_cand[i] = true;
                    }
                }
            }

            if !raw_cand.iter().any(|&v| v) {
                break;
            }

            let band_union: Vec<bool> = (0..n).map(|i| raw_cand[i] || pale_band[i]).collect();
            let (blbl, _, b_areas, _) = label_components(&band_union, h, w, true);
            let shave: Vec<bool> = (0..n)
                .map(|i| raw_cand[i] && b_areas[blbl[i] as usize] <= 6)
                .collect();

            if !shave.iter().any(|&v| v) {
                break;
            }

            let (slbl, scount, sareas, sbboxes) = label_components(&shave, h, w, true);
            let mut keep_shave = vec![false; n];
            let mut bridge_patches: Vec<(BBox, Vec<bool>)> = Vec::new();
            let n_global_before = count_components8(&fg, h, w);

            for idx in 1..=scount {
                if sareas[idx] > 5 {
                    continue;
                }
                let b = sbboxes[idx].expanded(h, w, 1);
                let bh = b.h();
                let bw = b.w();
                let bn = bh * bw;
                let mut patch = vec![false; bn];
                let mut sub_fg = vec![false; bn];
                let mut rem_fg = vec![false; bn];
                for by in 0..bh {
                    let gy = b.y0 + by;
                    for bx in 0..bw {
                        let bi = by * bw + bx;
                        let gi = gy * w + (b.x0 + bx);
                        let p = slbl[gi] == idx as u32;
                        patch[bi] = p;
                        sub_fg[bi] = fg[gi];
                        rem_fg[bi] = fg[gi] && !p;
                    }
                }
                let dil4 = dilate(&patch, bh, bw, false);
                let dil8 = dilate(&patch, bh, bw, true);
                let mut has_rim4 = false;
                let mut has_rim8 = false;
                for bi in 0..bn {
                    if dil4[bi] && rem_fg[bi] {
                        has_rim4 = true;
                    }
                    if dil8[bi] && rem_fg[bi] {
                        has_rim8 = true;
                    }
                }
                let mark_keep = |dst: &mut [bool]| {
                    for by in 0..bh {
                        let gy = b.y0 + by;
                        for bx in 0..bw {
                            if patch[by * bw + bx] {
                                dst[gy * w + (b.x0 + bx)] = true;
                            }
                        }
                    }
                };
                if !has_rim8 {
                    mark_keep(&mut keep_shave);
                    continue;
                }
                let mut wall_any = false;
                let mut wall_min_dm = f32::INFINITY;
                for by in 0..bh {
                    let gy = b.y0 + by;
                    for bx in 0..bw {
                        let bi = by * bw + bx;
                        let in_rim = if has_rim4 { dil4[bi] } else { dil8[bi] } && rem_fg[bi];
                        if !in_rim {
                            continue;
                        }
                        let gi = gy * w + (b.x0 + bx);
                        if !trapped_matte[gi] {
                            wall_any = true;
                            if dist_m_l2[gi] < wall_min_dm {
                                wall_min_dm = dist_m_l2[gi];
                            }
                        }
                    }
                }
                if !(wall_any && wall_min_dm >= 58.0) {
                    continue;
                }
                let n_before = count_components8(&sub_fg, bh, bw);
                let n_after = count_components8(&rem_fg, bh, bw);
                if n_after <= n_before {
                    mark_keep(&mut keep_shave);
                } else {
                    let mut test_fg = fg.clone();
                    for by in 0..bh {
                        let gy = b.y0 + by;
                        for bx in 0..bw {
                            if patch[by * bw + bx] {
                                test_fg[gy * w + (b.x0 + bx)] = false;
                            }
                        }
                    }
                    if count_components8(&test_fg, h, w) <= n_global_before {
                        bridge_patches.push((b, patch));
                    }
                }
            }
            if !bridge_patches.is_empty() {
                let mut comb = keep_shave.clone();
                for (b, patch) in &bridge_patches {
                    let bw = b.w();
                    for by in 0..b.h() {
                        let gy = b.y0 + by;
                        for bx in 0..bw {
                            if patch[by * bw + bx] {
                                comb[gy * w + (b.x0 + bx)] = true;
                            }
                        }
                    }
                }
                let test_comb: Vec<bool> = (0..n).map(|i| fg[i] && !comb[i]).collect();
                if count_components8(&test_comb, h, w) <= n_global_before {
                    keep_shave = comb;
                }
            }

            if !keep_shave.iter().any(|&v| v) {
                break;
            }
            for i in 0..n {
                if keep_shave[i] {
                    fg[i] = false;
                }
            }
        }

        // ── Pass 4: Detached tiny matte / neutral-blend specks (1-4 px) ──
        let (comp_lbl, comp_cnt, comp_areas, comp_bboxes) = label_components(&fg, h, w, true);
        for cid in 1..=comp_cnt {
            if comp_areas[cid] > 4 {
                continue;
            }
            let b = comp_bboxes[cid];
            let mut max_dm = 0.0f32;
            let mut max_ch = 0.0f32;
            let mut a_vals = Vec::new();
            let mut idxs = Vec::new();
            for y in b.y0..b.y1 {
                for x in b.x0..b.x1 {
                    let i = y * w + x;
                    if comp_lbl[i] == cid as u32 {
                        idxs.push(i);
                        if dist_m[i] > max_dm {
                            max_dm = dist_m[i];
                        }
                        if chroma[i] > max_ch {
                            max_ch = chroma[i];
                        }
                        if let Some(al) = alpha {
                            a_vals.push(al[i].clamp(0.0, 1.0));
                        }
                    }
                }
            }
            let drop_it = if max_dm <= 20.0 {
                alpha.is_none() || median_f32(&mut a_vals) < 0.92
            } else {
                max_dm <= 70.0 && max_ch <= 25.0
            };
            if drop_it {
                for i in idxs {
                    fg[i] = false;
                }
            }
        }
    }

    let mut removed = vec![false; n];
    let mut final_filled = vec![false; n];
    for i in 0..n {
        if orig_fg[i] && !fg[i] {
            removed[i] = true;
            rgba[i * 4 + 3] = 0;
        } else if filled[i] && fg[i] {
            final_filled[i] = true;
            rgba[i * 4 + 3] = 255;
        }
    }

    SpriteCleanupResult {
        removed,
        filled: final_filled,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d8_transform_rgba(src: &[u8], w: usize, h: usize, k: usize) -> (Vec<u8>, usize, usize) {
        let rot = k % 4;
        let flip = k >= 4;
        let (nw, nh) = if rot % 2 == 1 { (h, w) } else { (w, h) };
        let mut dst = vec![0u8; nw * nh * 4];
        for y in 0..h {
            for x in 0..w {
                let fx = if flip { w - 1 - x } else { x };
                let (ny, nx) = match rot {
                    0 => (y, fx),
                    1 => (w - 1 - fx, y),
                    2 => (h - 1 - y, w - 1 - fx),
                    _ => (fx, h - 1 - y),
                };
                let si = (y * w + x) * 4;
                let di = (ny * nw + nx) * 4;
                dst[di..di + 4].copy_from_slice(&src[si..si + 4]);
            }
        }
        (dst, nw, nh)
    }

    fn d8_inv_rgba(src: &[u8], w: usize, h: usize, k: usize) -> Vec<u8> {
        // Apply inverse rotation, then inverse flip
        let rot = k % 4;
        let inv_rot = (4 - rot) % 4;
        let (rw, rh) = if inv_rot % 2 == 1 { (h, w) } else { (w, h) };
        let mut tmp = vec![0u8; rw * rh * 4];
        for y in 0..h {
            for x in 0..w {
                let (ny, nx) = match inv_rot {
                    0 => (y, x),
                    1 => (w - 1 - x, y),
                    2 => (h - 1 - y, w - 1 - x),
                    _ => (x, h - 1 - y),
                };
                let si = (y * w + x) * 4;
                let di = (ny * rw + nx) * 4;
                tmp[di..di + 4].copy_from_slice(&src[si..si + 4]);
            }
        }
        if k >= 4 {
            let mut out = vec![0u8; rw * rh * 4];
            for y in 0..rh {
                for x in 0..rw {
                    let si = (y * rw + (rw - 1 - x)) * 4;
                    let di = (y * rw + x) * 4;
                    out[di..di + 4].copy_from_slice(&tmp[si..si + 4]);
                }
            }
            out
        } else {
            tmp
        }
    }

    fn sprite_with_fringe(bg: [u8; 3], fg_col: [u8; 3]) -> (Vec<u8>, usize, usize, usize) {
        let (w, h) = (36, 36);
        let mut raw = vec![0u8; w * h * 4];
        for i in 0..(w * h) {
            raw[i * 4..i * 4 + 3].copy_from_slice(&bg);
        }
        // Inverted-U dark legs trapping a matte gap between them
        for y in 6..16 {
            for x in 8..28 {
                let o = (y * w + x) * 4;
                raw[o..o + 3].copy_from_slice(&fg_col);
                raw[o + 3] = 255;
            }
        }
        for y in 16..30 {
            for x in (8..15).chain(21..28) {
                let o = (y * w + x) * 4;
                raw[o..o + 3].copy_from_slice(&fg_col);
                raw[o + 3] = 255;
            }
        }
        // Trapped matte gap
        for y in 16..28 {
            for x in 15..21 {
                let o = (y * w + x) * 4;
                raw[o..o + 3].copy_from_slice(&bg);
                raw[o + 3] = 255;
            }
        }
        // Exterior blend fringe pixel on top wall
        let fi = (5 * w + 18) * 4;
        raw[fi] = ((fg_col[0] as u16 + bg[0] as u16 * 2) / 3) as u8;
        raw[fi + 1] = ((fg_col[1] as u16 + bg[1] as u16 * 2) / 3) as u8;
        raw[fi + 2] = ((fg_col[2] as u16 + bg[2] as u16 * 2) / 3) as u8;
        raw[fi + 3] = 255;
        (raw, w, h, fi)
    }

    #[test]
    fn removed_fringe_keeps_color_for_restore() {
        let (mut rgba, w, h, fi) = sprite_with_fringe([255, 255, 255], [15, 20, 35]);
        let color = rgba[fi..fi + 3].to_vec();
        clean_sprite_rgba(&mut rgba, w, h, None, true, DEFAULT_HOLE_AREA);
        assert_eq!(rgba[fi + 3], 0);
        assert_eq!(rgba[fi..fi + 3], color);
    }

    #[test]
    fn cleans_grey_and_white_fringe_and_trapped_gap_d8_symmetric() {
        for (bg, fg_col) in [([140u8, 140, 140], [20u8, 20, 20]), ([255, 255, 255], [15, 20, 35])] {
            let (raw, w, h, _) = sprite_with_fringe(bg, fg_col);
            let mut base = raw.clone();
            let res = clean_sprite_rgba(&mut base, w, h, None, true, DEFAULT_HOLE_AREA);
            assert!(res.removed[5 * w + 18], "fringe pixel must be removed");
            for y in 16..28 {
                for x in 15..21 {
                    assert!(res.removed[y * w + x], "trapped gap ({x},{y}) must be removed");
                }
            }
            // Check 8-way D8 symmetry
            for k in 1..8 {
                let (mut tr, nw, nh) = d8_transform_rgba(&raw, w, h, k);
                clean_sprite_rgba(&mut tr, nw, nh, None, true, DEFAULT_HOLE_AREA);
                let back = d8_inv_rgba(&tr, nw, nh, k);
                assert_eq!(back, base, "D8 mismatch at k={k}");
            }
        }
    }

    #[test]
    fn fills_painted_and_sticker_pinholes_but_keeps_lacy_white_cutouts_open() {
        // 1. Double-outlined sticker with a 1px pinhole in the white stripe
        let (w, h) = (32, 32);
        let mut stk = vec![0u8; w * h * 4];
        for i in 0..(w * h) {
            stk[i * 4..i * 4 + 3].copy_from_slice(&[255, 255, 255]);
        }
        for y in 4..28 {
            for x in 4..28 {
                let o = (y * w + x) * 4;
                let border = y == 4 || y == 27 || x == 4 || x == 27;
                let stripe = !border && (y == 5 || y == 26 || x == 5 || x == 26);
                let col = if stripe { [248, 248, 250] } else { [20, 20, 20] };
                stk[o..o + 3].copy_from_slice(&col);
                stk[o + 3] = 255;
            }
        }
        stk[(5 * w + 16) * 4 + 3] = 0; // Pinhole in sticker stripe
        let res = clean_sprite_rgba(&mut stk, w, h, None, true, DEFAULT_HOLE_AREA);
        assert!(res.filled[5 * w + 16]);
        assert_eq!(stk[(5 * w + 16) * 4 + 3], 255);

        // 2. Un-outlined white snowflake-like ring on white matte: lacy cutout stays open
        let mut lace = vec![0u8; w * h * 4];
        for i in 0..(w * h) {
            lace[i * 4..i * 4 + 3].copy_from_slice(&[255, 255, 255]);
        }
        for y in 8..24 {
            for x in 8..24 {
                let o = (y * w + x) * 4;
                lace[o..o + 3].copy_from_slice(&[248, 250, 255]);
                lace[o + 3] = 255;
            }
        }
        for y in 14..17 {
            for x in 14..17 {
                let o = (y * w + x) * 4;
                lace[o..o + 3].copy_from_slice(&[254, 254, 255]);
                lace[o + 3] = 0;
            }
        }
        let res_lace = clean_sprite_rgba(&mut lace, w, h, None, true, DEFAULT_HOLE_AREA);
        assert!(!res_lace.filled.iter().any(|&v| v));
        assert!(!res_lace.removed.iter().any(|&v| v));
    }

    #[test]
    fn preserves_connected_thin_strands_and_clears_hairline_dark_slits() {
        let (w, h) = (32, 32);
        let mut raw = vec![0u8; w * h * 4];
        for i in 0..(w * h) {
            raw[i * 4..i * 4 + 3].copy_from_slice(&[255, 255, 255]);
        }
        // Dark hair block with a 1x6 trapped pure-white vertical hairline slit inside
        for y in 6..24 {
            for x in 6..20 {
                let o = (y * w + x) * 4;
                raw[o..o + 3].copy_from_slice(&[35, 38, 95]);
                raw[o + 3] = 255;
            }
        }
        for y in 12..18 {
            let o = (y * w + 13) * 4;
            raw[o..o + 3].copy_from_slice(&[255, 255, 255]);
            raw[o + 3] = 255;
        }
        // Thin 1px pale hair curl sticking out to the right — must NOT be severed!
        for (x, col) in [(20, [140u8, 140, 145]), (21, [195, 195, 200]), (22, [80, 80, 90]), (23, [40, 40, 50])] {
            let o = (15 * w + x) * 4;
            raw[o..o + 3].copy_from_slice(&col);
            raw[o + 3] = 255;
        }
        let res = clean_sprite_rgba(&mut raw, w, h, None, true, DEFAULT_HOLE_AREA);
        for y in 12..18 {
            assert!(res.removed[y * w + 13], "hairline slit pixel (13,{y}) must be cut");
        }
        // Global component count of surviving foreground must remain 1 (strand never severed)
        let fg: Vec<bool> = (0..(w * h)).map(|i| raw[i * 4 + 3] > 0).collect();
        assert_eq!(count_components8(&fg, h, w), 1, "1px curl must not disconnect");
    }
}
