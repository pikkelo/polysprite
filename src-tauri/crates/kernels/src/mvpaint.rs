//! Anima MV-Paint V9: stateless CPU geometry crop, native-resolution signed overhang-cliff +
//! smooth-bevel/crease guide renderer, `2px`-subcell `47ch` feature extractor, reference prep,
//! and canvas uncrop.

use image::RgbaImage;

use crate::error::KernelError;

/// Crop of the layout frame the geometry (and so the painting) was zoomed to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CropMeta {
    pub h0: usize,
    pub crop_side: usize,
    pub c0: usize,
}

/// The six layout views (positions and normals, 8-bit RGB, square `h0`).
pub struct Layouts {
    pub h0: usize,
    pub pos: Vec<Vec<u8>>,
    pub nrm: Vec<Vec<u8>>,
}

/// Pure bytes-in variant of `load_layouts` accepting 6 encoded position images and 6 encoded normal images.
pub fn load_layouts_bytes(pos_imgs: &[&[u8]], nrm_imgs: &[&[u8]]) -> Result<Layouts, KernelError> {
    if pos_imgs.len() != 6 || nrm_imgs.len() != 6 {
        return Err(KernelError::invalid(
            "MV-Paint requires exactly 6 position and 6 normal maps",
        ));
    }
    let mut h0 = 0usize;
    let mut pos = Vec::with_capacity(6);
    let mut nrm = Vec::with_capacity(6);
    for v in 0..6 {
        for (idx, (bytes, out)) in [(pos_imgs[v], &mut pos), (nrm_imgs[v], &mut nrm)].into_iter().enumerate() {
            let kind = if idx == 0 { "pos" } else { "nrm" };
            let im = image::load_from_memory(bytes)
                .map_err(|e| KernelError::invalid(format!("decode {}[{}]: {}", kind, v, e)))?;
            if !matches!(im.color(), image::ColorType::Rgb8 | image::ColorType::Rgba8) {
                return Err(KernelError::invalid(format!(
                    "{}[{}]: expected an 8-bit RGB layout image, got {:?}",
                    kind,
                    v,
                    im.color()
                )));
            }
            let rgb = im.to_rgb8();
            let (w, h) = (rgb.width() as usize, rgb.height() as usize);
            if w != h || (h0 != 0 && h != h0) {
                return Err(KernelError::invalid(format!(
                    "{}[{}]: layout views must be square and the same size ({}x{})",
                    kind, v, w, h
                )));
            }
            h0 = h;
            out.push(rgb.into_raw());
        }
    }
    Ok(Layouts { h0, pos, nrm })
}

pub fn load_layouts(pos_paths: &[String], nrm_paths: &[String]) -> Result<Layouts, String> {
    if pos_paths.len() != 6 || nrm_paths.len() != 6 {
        return Err("MV-Paint requires exactly 6 position and 6 normal maps".into());
    }
    let mut h0 = 0usize;
    let mut pos = Vec::with_capacity(6);
    let mut nrm = Vec::with_capacity(6);
    for v in 0..6 {
        for (path, out) in [(&pos_paths[v], &mut pos), (&nrm_paths[v], &mut nrm)] {
            let im = image::open(path).map_err(|e| format!("open {}: {}", path, e))?;
            if !matches!(im.color(), image::ColorType::Rgb8 | image::ColorType::Rgba8) {
                return Err(format!("{}: expected an 8-bit RGB layout image, got {:?}", path, im.color()));
            }
            let rgb = im.to_rgb8();
            let (w, h) = (rgb.width() as usize, rgb.height() as usize);
            if w != h || (h0 != 0 && h != h0) {
                return Err(format!("{}: layout views must be square and the same size ({}x{})", path, w, h));
            }
            h0 = h;
            out.push(rgb.into_raw());
        }
    }
    Ok(Layouts { h0, pos, nrm })
}

/// Geometry at one resolution, planar like the torch tensors: pos/nrm `[6, 3, res, res]`, msk `[6, res, res]`.
pub struct Geom {
    pub res: usize,
    pub pos: Vec<f32>,
    pub nrm: Vec<f32>,
    pub msk: Vec<f32>,
}

/// Full-frame stage of the m25 loader (mask, renormalised positions, crop), shared by every resolution.
pub struct M25 {
    pub meta: CropMeta,
    masks: Vec<Vec<bool>>,
    pos: Vec<Vec<f32>>, // h0*h0*3 interleaved
    nrm: Vec<Vec<f32>>,
}

const ZOOM_FILL: f64 = 0.90;
const MASK_THRESH: f32 = 0.25;

pub fn m25_prepare(l: &Layouts) -> M25 {
    let h0 = l.h0;
    let n = h0 * h0;
    let mut masks = Vec::with_capacity(6);
    let mut pos = Vec::with_capacity(6);
    let mut nrm = Vec::with_capacity(6);
    let mut max_r: i64 = 0;
    for v in 0..6 {
        let pa = &l.pos[v];
        let na = &l.nrm[v];
        let m: Vec<bool> = (0..n).map(|i| !(pa[i * 3] >= 250 && pa[i * 3 + 1] >= 250 && pa[i * 3 + 2] >= 250)).collect();
        let mut p = vec![0f32; n * 3];
        let mut q = vec![0f32; n * 3];
        for i in 0..n {
            let mf = if m[i] { 1.0f32 } else { 0.0 };
            for c in 0..3 {
                p[i * 3 + c] = (pa[i * 3 + c] as f32 / 127.5f32 - 1.0f32) * mf;
                q[i * 3 + c] = (na[i * 3 + c] as f32 / 127.5f32 - 1.0f32) * mf;
            }
        }
        let (mut ymin, mut ymax, mut xmin, mut xmax) = (usize::MAX, 0usize, usize::MAX, 0usize);
        for y in 0..h0 {
            for x in 0..h0 {
                if m[y * h0 + x] {
                    ymin = ymin.min(y);
                    ymax = ymax.max(y);
                    xmin = xmin.min(x);
                    xmax = xmax.max(x);
                }
            }
        }
        if ymin != usize::MAX {
            let c = h0 as f64 * 0.5;
            let r = [(ymin as f64 - c).abs(), (ymax as f64 - c).abs(), (xmin as f64 - c).abs(), (xmax as f64 - c).abs()]
                .into_iter()
                .fold(f64::MIN, f64::max)
                .ceil() as i64;
            max_r = max_r.max(r);
        }
        masks.push(m);
        pos.push(p);
        nrm.push(q);
    }

    let mut pmin = [f32::INFINITY; 3];
    let mut pmax = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for v in 0..6 {
        for i in 0..n {
            if masks[v][i] {
                any = true;
                for c in 0..3 {
                    pmin[c] = pmin[c].min(pos[v][i * 3 + c]);
                    pmax[c] = pmax[c].max(pos[v][i * 3 + c]);
                }
            }
        }
    }
    if any {
        let pcenter: [f32; 3] = std::array::from_fn(|c| 0.5f32 * (pmin[c] + pmax[c]));
        let pspan = (0..3).map(|c| pmax[c] - pmin[c]).fold(f32::NEG_INFINITY, f32::max) as f64;
        if pspan > 1e-4 {
            let scale = (2.0 / pspan) as f32;
            for v in 0..6 {
                for i in 0..n {
                    let mf = if masks[v][i] { 1.0f32 } else { 0.0 };
                    for c in 0..3 {
                        let t = ((pos[v][i * 3 + c] - pcenter[c]) * scale).clamp(-1.0, 1.0);
                        pos[v][i * 3 + c] = t * mf;
                    }
                }
            }
        }
    }

    let mut crop_side = h0;
    let mut c0 = 0;
    if max_r > 0 {
        let want = ((2.0 * max_r as f64) / ZOOM_FILL).round_ties_even() as i64;
        let desired = (h0 as i64).min(want.max(128)) as usize;
        if desired < (h0 as f64 * 0.97) as usize {
            crop_side = desired;
            c0 = (h0 - crop_side) / 2;
        }
    }
    M25 { meta: CropMeta { h0, crop_side, c0 }, masks, pos, nrm }
}

fn cv_nearest_index(src: usize, dst: usize) -> Vec<usize> {
    let ifx = 1.0 / (dst as f64 / src as f64);
    (0..dst).map(|x| ((x as f64 * ifx).floor() as usize).min(src - 1)).collect()
}

fn fill_rim_nearest_fg(arr: &mut [f32], m_src: &[bool], m_dst: &[bool], res: usize) {
    let mut known = m_src.to_vec();
    let mut rem: Vec<bool> = (0..res * res).map(|i| m_dst[i] && !known[i]).collect();
    for _ in 0..3 {
        if !rem.iter().any(|&b| b) {
            break;
        }
        for (dy, dx) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)] {
            let todo: Vec<usize> = (0..res * res).filter(|&i| rem[i]).collect();
            if todo.is_empty() {
                break;
            }
            let mut hits = Vec::new();
            for &i in &todo {
                let (y, x) = ((i / res) as i64, (i % res) as i64);
                let ny = (y + dy).clamp(0, res as i64 - 1) as usize;
                let nx = (x + dx).clamp(0, res as i64 - 1) as usize;
                let j = ny * res + nx;
                if known[j] {
                    hits.push((i, j));
                }
            }
            let vals: Vec<[f32; 3]> = hits.iter().map(|&(_, j)| [arr[j * 3], arr[j * 3 + 1], arr[j * 3 + 2]]).collect();
            for (&(i, _), v) in hits.iter().zip(vals) {
                arr[i * 3..i * 3 + 3].copy_from_slice(&v);
                known[i] = true;
                rem[i] = false;
            }
        }
    }
    for i in 0..res * res {
        let mf = if m_dst[i] { 1.0f32 } else { 0.0 };
        for c in 0..3 {
            arr[i * 3 + c] *= mf;
        }
    }
}

/// Resample `m25` to `res` in the zoomed crop frame (`pos/nrm` masked by `msk`).
pub fn m25_resample(m: &M25, res: usize) -> Geom {
    let CropMeta { h0, crop_side: cs, c0 } = m.meta;
    let hw = res * res;
    let idx = cv_nearest_index(cs, res);
    let mut out = Geom { res, pos: vec![0f32; 6 * 3 * hw], nrm: vec![0f32; 6 * 3 * hw], msk: vec![0f32; 6 * hw] };
    for v in 0..6 {
        let mut mc = vec![0u8; cs * cs];
        for y in 0..cs {
            for x in 0..cs {
                mc[y * cs + x] = if m.masks[v][(c0 + y) * h0 + c0 + x] { 255 } else { 0 };
            }
        }
        let m_bilin = pil_resize(&mc, cs, cs, 1, res, res, PilFilter::Bilinear);
        let m_dst: Vec<bool> = m_bilin.iter().map(|&b| b as f32 / 255.0f32 > MASK_THRESH).collect();
        let mut m_nn = vec![false; hw];
        let mut p_nn = vec![0f32; hw * 3];
        let mut n_nn = vec![0f32; hw * 3];
        for y in 0..res {
            for x in 0..res {
                let s = (c0 + idx[y]) * h0 + c0 + idx[x];
                let d = y * res + x;
                m_nn[d] = m.masks[v][s];
                p_nn[d * 3..d * 3 + 3].copy_from_slice(&m.pos[v][s * 3..s * 3 + 3]);
                n_nn[d * 3..d * 3 + 3].copy_from_slice(&m.nrm[v][s * 3..s * 3 + 3]);
            }
        }
        fill_rim_nearest_fg(&mut p_nn, &m_nn, &m_dst, res);
        fill_rim_nearest_fg(&mut n_nn, &m_nn, &m_dst, res);
        for i in 0..hw {
            let mf = if m_dst[i] { 1.0f32 } else { 0.0 };
            for c in 0..3 {
                out.pos[(v * 3 + c) * hw + i] = p_nn[i * 3 + c] * mf;
                out.nrm[(v * 3 + c) * hw + i] = n_nn[i * 3 + c] * mf;
            }
            out.msk[v * hw + i] = mf;
        }
    }
    out
}

/// Exact match to `crop_pos256_from_geom512`: `F.interpolate(..., size=(res/2, res/2), mode="nearest")`.
pub fn downsample_2x_nearest(g: &Geom) -> Geom {
    assert_eq!(g.res % 2, 0);
    let r2 = g.res / 2;
    let hw = g.res * g.res;
    let hw2 = r2 * r2;
    let mut out = Geom { res: r2, pos: vec![0f32; 6 * 3 * hw2], nrm: vec![0f32; 6 * 3 * hw2], msk: vec![0f32; 6 * hw2] };
    for v in 0..6 {
        for y in 0..r2 {
            for x in 0..r2 {
                let s = (2 * y) * g.res + (2 * x);
                let d = y * r2 + x;
                for c in 0..3 {
                    out.pos[(v * 3 + c) * hw2 + d] = g.pos[(v * 3 + c) * hw + s];
                    out.nrm[(v * 3 + c) * hw2 + d] = g.nrm[(v * 3 + c) * hw + s];
                }
                out.msk[v * hw2 + d] = g.msk[v * hw + s];
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// V9 Native-Resolution Signed Overhang-Cliff + Bevel/Crease Guide & 2px-Subcell 47ch Features
// ---------------------------------------------------------------------------------------------

#[inline]
fn dot3(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn norm3(v: &[f32; 3]) -> f32 {
    ((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]).sqrt()
}

#[inline]
fn normalize3(v: [f32; 3], eps: f32) -> [f32; 3] {
    let len = norm3(&v).max(eps);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn erode_3x3_zero(a: &[bool], h: usize, w: usize) -> Vec<bool> {
    let mut out = vec![false; h * w];
    if h < 3 || w < 3 {
        return out;
    }
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let mut ok = true;
            'nb: for dy in -1..=1i64 {
                let yy = (y as i64 + dy) as usize;
                for dx in -1..=1i64 {
                    if !a[yy * w + (x as i64 + dx) as usize] {
                        ok = false;
                        break 'nb;
                    }
                }
            }
            out[y * w + x] = ok;
        }
    }
    out
}

fn dilate_3x3_zero(a: &[bool], h: usize, w: usize) -> Vec<bool> {
    let mut out = vec![false; h * w];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut hit = false;
            'nb: for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if a[yy * w + xx] {
                        hit = true;
                        break 'nb;
                    }
                }
            }
            out[y * w + x] = hit;
        }
    }
    out
}

fn dilate_2x2_zero(a: &[bool], h: usize, w: usize) -> Vec<bool> {
    let mut out = vec![false; h * w];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            out[y * w + x] = a[y0 * w + x0] || a[y0 * w + x] || a[y * w + x0] || a[y * w + x];
        }
    }
    out
}

fn avg_pool2d_3x3_pad1(a: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut s = 0.0f32;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    s += a[yy * w + xx];
                }
            }
            out[y * w + x] = s / 9.0f32;
        }
    }
    out
}

struct V9ScaleParams {
    dp_th: f32,
    dz_th: f32,
    pj_th: f32,
    pj_gain: f32,
    dp_smooth_max: f32,
    crease_th: f32,
    s1: usize,
    s2: usize,
    n_smooth: usize,
    sil_iters: usize,
}

fn v9_scale_params(res: usize) -> V9ScaleParams {
    let sc = 512.0f32 / res as f32;
    let sc_cliff = sc.sqrt();
    let s1 = ((2.0f64 * res as f64 / 512.0).round_ties_even() as usize).max(2);
    let s2 = ((3.0f64 * res as f64 / 512.0).round_ties_even() as usize).max(3);
    let n_smooth = if res <= 512 { 2 } else { 3 };
    let sil_iters = ((2.0f64 * res as f64 / 512.0).round_ties_even() as usize).max(2);
    V9ScaleParams {
        dp_th: 0.024f32 * sc_cliff,
        dz_th: 0.018f32 * sc_cliff,
        pj_th: 0.015f32 * sc_cliff,
        pj_gain: 18.0f32 / sc_cliff,
        dp_smooth_max: 0.026f32 * sc,
        crease_th: 0.16f32 * sc_cliff,
        s1,
        s2,
        n_smooth,
        sil_iters,
    }
}

struct ViewMapsV9 {
    sil: Vec<f32>,
    cliff_fg: Vec<f32>,
    cliff_bg: Vec<f32>,
    bev: Vec<f32>,
    crease: Vec<f32>,
    lap: Vec<f32>,
    n_sm: Vec<[f32; 3]>,
    cam_dir: [f32; 3],
    er2_b: Vec<bool>,
}

/// Shared per-view geometry decomposition matching `mv_guide_render_v9._extract_view_maps_np`.
fn extract_view_maps_v9(pos_3hw: &[f32], nrm_3hw: &[f32], m_bool: &[bool], res: usize) -> ViewMapsV9 {
    let hw = res * res;
    let prm = v9_scale_params(res);
    if !m_bool.iter().any(|&b| b) {
        return ViewMapsV9 {
            sil: vec![0f32; hw],
            cliff_fg: vec![0f32; hw],
            cliff_bg: vec![0f32; hw],
            bev: vec![0f32; hw],
            crease: vec![0f32; hw],
            lap: vec![0f32; hw],
            n_sm: vec![[0f32; 3]; hw],
            cam_dir: [0.0, 0.0, 1.0],
            er2_b: vec![false; hw],
        };
    }

    let msk: Vec<f32> = m_bool.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let p_vec: Vec<[f32; 3]> = (0..hw)
        .map(|i| [pos_3hw[i] * msk[i], pos_3hw[hw + i] * msk[i], pos_3hw[2 * hw + i] * msk[i]])
        .collect();
    let n_raw: Vec<[f32; 3]> = (0..hw)
        .map(|i| {
            let u = normalize3([nrm_3hw[i], nrm_3hw[hw + i], nrm_3hw[2 * hw + i]], 1e-6);
            [u[0] * msk[i], u[1] * msk[i], u[2] * msk[i]]
        })
        .collect();

    let mut s_cam = [0f32; 3];
    for i in 0..hw {
        for c in 0..3 {
            s_cam[c] += n_raw[i][c];
        }
    }
    let cam_dir = normalize3(s_cam, 1e-6);
    let z_cam: Vec<f32> = (0..hw).map(|i| dot3(&p_vec[i], &cam_dir) * msk[i]).collect();

    let er1_b = erode_3x3_zero(m_bool, res, res);
    let er2_b = erode_3x3_zero(&er1_b, res, res);
    let er2: Vec<f32> = er2_b.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let sil: Vec<f32> = (0..hw).map(|i| (msk[i] - if er1_b[i] { 1.0 } else { 0.0 }).clamp(0.0, 1.0)).collect();

    let mut dp = vec![0f32; hw];
    let mut cliff_fg = vec![0f32; hw];
    let mut cliff_bg = vec![0f32; hw];
    let mut dn_raw = vec![0f32; hw];

    for (dy, dx, upd_dp, upd_cr) in [(0i64, 1i64, true, true), (1, 0, true, true), (1, 1, true, false), (1, -1, false, false)] {
        let ya0 = (-dy).max(0) as usize;
        let ya1 = (res as i64 - dy).min(res as i64) as usize;
        let xa0 = (-dx).max(0) as usize;
        let xa1 = (res as i64 - dx).min(res as i64) as usize;
        for ya in ya0..ya1 {
            let yb = (ya as i64 + dy) as usize;
            for xa in xa0..xa1 {
                let xb = (xa as i64 + dx) as usize;
                let a = ya * res + xa;
                let b = yb * res + xb;
                let both = msk[a] * msk[b];
                let dvec = [p_vec[b][0] - p_vec[a][0], p_vec[b][1] - p_vec[a][1], p_vec[b][2] - p_vec[a][2]];
                let dpi = norm3(&dvec) * both;
                if upd_dp {
                    dp[a] = dp[a].max(dpi);
                    dp[b] = dp[b].max(dpi);
                }
                if upd_cr && dpi < prm.dp_th {
                    let nd = norm3(&[n_raw[b][0] - n_raw[a][0], n_raw[b][1] - n_raw[a][1], n_raw[b][2] - n_raw[a][2]]) * both;
                    dn_raw[a] = dn_raw[a].max(nd);
                    dn_raw[b] = dn_raw[b].max(nd);
                }

                let dz = (z_cam[b] - z_cam[a]) * both;
                let n_mid = normalize3([n_raw[a][0] + n_raw[b][0], n_raw[a][1] + n_raw[b][1], n_raw[a][2] + n_raw[b][2]], 1e-6);
                let pj = dot3(&dvec, &n_mid)
                    .abs()
                    .max(dot3(&dvec, &n_raw[a]).abs().min(dot3(&dvec, &n_raw[b]).abs()))
                    * both;
                if dpi >= prm.dp_th && dz.abs() >= prm.dz_th && pj >= prm.pj_th {
                    let mag = (pj * prm.pj_gain).clamp(0.0, 1.5);
                    if dz > 0.0 {
                        cliff_fg[b] = cliff_fg[b].max(mag);
                        cliff_bg[a] = cliff_bg[a].max(mag);
                    } else if dz < 0.0 {
                        cliff_fg[a] = cliff_fg[a].max(mag);
                        cliff_bg[b] = cliff_bg[b].max(mag);
                    }
                }
            }
        }
    }

    let any_c: Vec<f32> = (0..hw).map(|i| if cliff_fg[i] > 0.05 || cliff_bg[i] > 0.05 { 1.0 } else { 0.0 }).collect();
    let any_avg = avg_pool2d_3x3_pad1(&any_c, res, res);
    for i in 0..hw {
        let sup = if any_avg[i] * 9.0 >= 1.9 { 1.0 } else { 0.0 } * er2[i];
        cliff_fg[i] *= sup;
        cliff_bg[i] *= sup * if cliff_fg[i] <= 0.05 { 1.0 } else { 0.0 };
    }

    let no_cliff: Vec<f32> = (0..hw).map(|i| if cliff_fg[i] <= 0.05 && cliff_bg[i] <= 0.05 { 1.0 } else { 0.0 }).collect();
    let crease: Vec<f32> = (0..hw)
        .map(|i| if dn_raw[i] >= prm.crease_th { (dn_raw[i] * 1.5).clamp(0.0, 1.5) } else { 0.0 } * er2[i] * no_cliff[i])
        .collect();

    let vw: Vec<f32> = (0..hw)
        .map(|i| msk[i] * if dp[i] < prm.dp_smooth_max { 1.0 } else { 0.0 } * no_cliff[i])
        .collect();
    let mut w_sm = vw.clone();
    let mut n_sm_c: [Vec<f32>; 3] = std::array::from_fn(|c| (0..hw).map(|i| n_raw[i][c] * vw[i]).collect());
    for _ in 0..prm.n_smooth {
        w_sm = avg_pool2d_3x3_pad1(&w_sm, res, res);
        for c in 0..3 {
            n_sm_c[c] = avg_pool2d_3x3_pad1(&n_sm_c[c], res, res);
        }
    }
    let n_sm: Vec<[f32; 3]> = (0..hw)
        .map(|i| {
            let raw = if vw[i] > 0.5 {
                let d = w_sm[i].max(1e-4);
                [n_sm_c[0][i] / d, n_sm_c[1][i] / d, n_sm_c[2][i] / d]
            } else {
                n_raw[i]
            };
            let u = normalize3(raw, 1e-6);
            [u[0] * msk[i], u[1] * msk[i], u[2] * msk[i]]
        })
        .collect();

    let mut lap = vec![0f32; hw];
    for (s, sw) in [(prm.s1, 1.0f32), (prm.s2, 0.85f32)] {
        if res <= 2 * s {
            continue;
        }
        for y in 0..res {
            for x in s..(res - s) {
                let c = y * res + x;
                let ip = y * res + (x + s);
                let im = y * res + (x - s);
                let ok = msk[ip] * msk[c] * msk[im];
                if ok > 0.0 {
                    let dp_p = norm3(&[p_vec[ip][0] - p_vec[c][0], p_vec[ip][1] - p_vec[c][1], p_vec[ip][2] - p_vec[c][2]]);
                    let dp_m = norm3(&[p_vec[c][0] - p_vec[im][0], p_vec[c][1] - p_vec[im][1], p_vec[c][2] - p_vec[im][2]]);
                    if dp_p < 0.048 && dp_m < 0.048 {
                        let lx = norm3(&[
                            n_sm[ip][0] - 2.0 * n_sm[c][0] + n_sm[im][0],
                            n_sm[ip][1] - 2.0 * n_sm[c][1] + n_sm[im][1],
                            n_sm[ip][2] - 2.0 * n_sm[c][2] + n_sm[im][2],
                        ]) * ok
                            * sw;
                        lap[c] = lap[c].max(lx);
                    }
                }
            }
        }
        for y in s..(res - s) {
            for x in 0..res {
                let c = y * res + x;
                let ip = (y + s) * res + x;
                let im = (y - s) * res + x;
                let ok = msk[ip] * msk[c] * msk[im];
                if ok > 0.0 {
                    let dp_p = norm3(&[p_vec[ip][0] - p_vec[c][0], p_vec[ip][1] - p_vec[c][1], p_vec[ip][2] - p_vec[c][2]]);
                    let dp_m = norm3(&[p_vec[c][0] - p_vec[im][0], p_vec[c][1] - p_vec[im][1], p_vec[c][2] - p_vec[im][2]]);
                    if dp_p < 0.048 && dp_m < 0.048 {
                        let ly = norm3(&[
                            n_sm[ip][0] - 2.0 * n_sm[c][0] + n_sm[im][0],
                            n_sm[ip][1] - 2.0 * n_sm[c][1] + n_sm[im][1],
                            n_sm[ip][2] - 2.0 * n_sm[c][2] + n_sm[im][2],
                        ]) * ok
                            * sw;
                        lap[c] = lap[c].max(ly);
                    }
                }
            }
        }
    }

    let bev: Vec<f32> = (0..hw).map(|i| (lap[i] * er2[i] * no_cliff[i]).clamp(0.0, 1.5)).collect();
    ViewMapsV9 { sil, cliff_fg, cliff_bg, bev, crease, lap, n_sm, cam_dir, er2_b }
}

/// Render a single view's native-resolution V9 RGB guide (`[res, res, 3]` u8).
pub fn render_guide_v9(pos: &[f32], nrm: &[f32], mask: &[bool], res: usize) -> Vec<u8> {
    let hw = res * res;
    if !mask.iter().any(|&b| b) {
        return vec![128u8; hw * 3];
    }

    let prm = v9_scale_params(res);
    let maps = extract_view_maps_v9(pos, nrm, mask, res);
    let m_in2 = &maps.er2_b;

    let mut er_sil = mask.to_vec();
    for _ in 0..prm.sil_iters {
        er_sil = erode_3x3_zero(&er_sil, res, res);
    }
    let sil_band: Vec<bool> = (0..hw).map(|i| mask[i] && !er_sil[i]).collect();

    let c_fg_b: Vec<bool> = maps.cliff_fg.iter().map(|&v| v > 0.05).collect();
    let c_bg_b: Vec<bool> = maps.cliff_bg.iter().map(|&v| v > 0.05).collect();

    let fg_d = if res <= 512 { dilate_2x2_zero(&c_fg_b, res, res) } else { dilate_3x3_zero(&c_fg_b, res, res) };
    let fg_band: Vec<bool> = (0..hw).map(|i| fg_d[i] && m_in2[i]).collect();
    let mut occ_d = dilate_3x3_zero(&c_bg_b, res, res);
    if res > 512 {
        occ_d = dilate_2x2_zero(&occ_d, res, res);
    }
    let occ_band: Vec<bool> = (0..hw).map(|i| occ_d[i] && !fg_band[i] && m_in2[i]).collect();

    let mut out = vec![128u8; hw * 3];
    for i in 0..hw {
        if !mask[i] {
            continue;
        }
        let any_cliff = c_fg_b[i] || c_bg_b[i];
        let shade = 186.0f32 + 56.0f32 * dot3(&maps.n_sm[i], &maps.cam_dir).clamp(0.0, 1.0);
        let bev_raw = maps.lap[i].max(maps.crease[i] * 0.55);
        let bev_soft = if m_in2[i] && !any_cliff { ((bev_raw - 0.08f32) / 0.145f32).clamp(0.0, 1.0) } else { 0.0 };
        let b_a = 0.80f32 * bev_soft;
        let mut rgb = [
            shade * (1.0 - b_a) + 26.0 * b_a,
            shade * (1.0 - b_a) + 42.0 * b_a,
            shade * (1.0 - b_a) + 152.0 * b_a,
        ];
        if occ_band[i] {
            rgb = [36.0, 8.0, 22.0];
        }
        if fg_band[i] {
            rgb = [232.0, 82.0, 24.0];
        }
        if sil_band[i] {
            rgb = [16.0, 58.0, 62.0];
        }
        out[i * 3] = rgb[0].clamp(0.0, 255.0) as u8;
        out[i * 3 + 1] = rgb[1].clamp(0.0, 255.0) as u8;
        out[i * 3 + 2] = rgb[2].clamp(0.0, 255.0) as u8;
    }
    out
}

/// Render all 6 native-resolution V9 RGB guides directly at `g_res.res`.
pub fn render_guides_v9(g_res: &Geom) -> Vec<Vec<u8>> {
    let res = g_res.res;
    let hw = res * res;
    (0..6)
        .map(|v| {
            let m: Vec<bool> = g_res.msk[v * hw..(v + 1) * hw].iter().map(|&x| x > 0.5).collect();
            render_guide_v9(
                &g_res.pos[v * 3 * hw..(v + 1) * 3 * hw],
                &g_res.nrm[v * 3 * hw..(v + 1) * 3 * hw],
                &m,
                res,
            )
        })
        .collect()
}

/// V9 `2px`-subcell `47ch` geometry features `[6, 47, res/8, res/8]` NCHW.
/// Exact match to `mv_guide_render_v9.gpu_geom_r8_features_v9`.
pub fn geom_r8_features_v9(g: &Geom) -> Vec<f32> {
    assert_eq!(g.res % 8, 0);
    let res = g.res;
    let hw = res * res;
    let r8 = res / 8;
    let hw8 = r8 * r8;
    let r4 = res / 4;
    let r2 = res / 2;
    let mut out = vec![0f32; 6 * 47 * hw8];

    for v in 0..6 {
        let pos = &g.pos[v * 3 * hw..(v + 1) * 3 * hw];
        let nrm_in = &g.nrm[v * 3 * hw..(v + 1) * 3 * hw];
        let msk_in = &g.msk[v * hw..(v + 1) * hw];
        let m_bool: Vec<bool> = msk_in.iter().map(|&m| m > 0.5).collect();
        let msk: Vec<f32> = m_bool.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
        let maps = extract_view_maps_v9(pos, nrm_in, &m_bool, res);

        let v_base = v * 47 * hw8;

        // 0..15: 4px (2x2) max-pool of [sil, cliff_fg, cliff_bg, bev]
        let edge_chans = [&maps.sil, &maps.cliff_fg, &maps.cliff_bg, &maps.bev];
        for (ec, earr) in edge_chans.iter().enumerate() {
            let mut e4 = vec![0f32; r4 * r4];
            for y4 in 0..r4 {
                for x4 in 0..r4 {
                    let mut m = f32::NEG_INFINITY;
                    for dy in 0..4 {
                        for dx in 0..4 {
                            m = m.max(earr[(y4 * 4 + dy) * res + (x4 * 4 + dx)]);
                        }
                    }
                    e4[y4 * r4 + x4] = m;
                }
            }
            for y8 in 0..r8 {
                for x8 in 0..r8 {
                    for sy in 0..2 {
                        for sx in 0..2 {
                            let ch = ec * 4 + sy * 2 + sx;
                            out[v_base + ch * hw8 + (y8 * r8 + x8)] = e4[(y8 * 2 + sy) * r4 + (x8 * 2 + sx)];
                        }
                    }
                }
            }
        }

        // 16..22: 8px avg-pool of [pos(3), nrm(3), msk(1)]
        for y8 in 0..r8 {
            for x8 in 0..r8 {
                let d8 = y8 * r8 + x8;
                let mut g7 = [0f32; 7];
                for dy in 0..8 {
                    for dx in 0..8 {
                        let s = (y8 * 8 + dy) * res + (x8 * 8 + dx);
                        let mf = msk[s];
                        g7[0] += pos[s] * mf;
                        g7[1] += pos[hw + s] * mf;
                        g7[2] += pos[2 * hw + s] * mf;
                        g7[3] += nrm_in[s] * mf;
                        g7[4] += nrm_in[hw + s] * mf;
                        g7[5] += nrm_in[2 * hw + s] * mf;
                        g7[6] += mf;
                    }
                }
                for c in 0..7 {
                    out[v_base + (16 + c) * hw8 + d8] = g7[c] / 64.0f32;
                }
            }
        }

        // 23..38: 2px (4x4) max-pool of hard_edge = max(sil, cliff_fg)
        let mut h2 = vec![0f32; r2 * r2];
        for y2 in 0..r2 {
            for x2 in 0..r2 {
                let mut m = f32::NEG_INFINITY;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let idx = (y2 * 2 + dy) * res + (x2 * 2 + dx);
                        m = m.max(maps.sil[idx].max(maps.cliff_fg[idx]));
                    }
                }
                h2[y2 * r2 + x2] = m;
            }
        }
        for y8 in 0..r8 {
            for x8 in 0..r8 {
                let d8 = y8 * r8 + x8;
                for sy in 0..4 {
                    for sx in 0..4 {
                        let ch = 23 + sy * 4 + sx;
                        out[v_base + ch * hw8 + d8] = h2[(y8 * 4 + sy) * r2 + (x8 * 4 + sx)];
                    }
                }
            }
        }

        // 39..42: 4px (2x2) avg-pool of msk (fractional outline coverage) & 43..46: 4px (2x2) max-pool of crease
        let mut cov4 = vec![0f32; r4 * r4];
        let mut cr4 = vec![0f32; r4 * r4];
        for y4 in 0..r4 {
            for x4 in 0..r4 {
                let mut s_m = 0.0f32;
                let mut m_cr = f32::NEG_INFINITY;
                for dy in 0..4 {
                    for dx in 0..4 {
                        let idx = (y4 * 4 + dy) * res + (x4 * 4 + dx);
                        s_m += msk[idx];
                        m_cr = m_cr.max(maps.crease[idx]);
                    }
                }
                cov4[y4 * r4 + x4] = s_m / 16.0f32;
                cr4[y4 * r4 + x4] = m_cr;
            }
        }
        for y8 in 0..r8 {
            for x8 in 0..r8 {
                let d8 = y8 * r8 + x8;
                for sy in 0..2 {
                    for sx in 0..2 {
                        let i4 = (y8 * 2 + sy) * r4 + (x8 * 2 + sx);
                        out[v_base + (39 + sy * 2 + sx) * hw8 + d8] = cov4[i4];
                        out[v_base + (43 + sy * 2 + sx) * hw8 + d8] = cr4[i4];
                    }
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Pillow resampling (Resample.c, 8 bits per channel) & Reference / Uncrop Helpers
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub enum PilFilter {
    Box,
    Bilinear,
    Lanczos,
}

impl PilFilter {
    fn support(self) -> f64 {
        match self {
            PilFilter::Box => 0.5,
            PilFilter::Bilinear => 1.0,
            PilFilter::Lanczos => 3.0,
        }
    }
    fn eval(self, x: f64) -> f64 {
        fn sinc(x: f64) -> f64 {
            if x == 0.0 {
                1.0
            } else {
                let x = x * std::f64::consts::PI;
                x.sin() / x
            }
        }
        match self {
            PilFilter::Box => if x > -0.5 && x <= 0.5 { 1.0 } else { 0.0 },
            PilFilter::Bilinear => {
                let x = x.abs();
                if x < 1.0 { 1.0 - x } else { 0.0 }
            }
            PilFilter::Lanczos => {
                if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 }
            }
        }
    }
}

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn pil_coeffs(in_size: usize, out_size: usize, f: PilFilter) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = f.support() * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];
    let mut k = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
        let mut ww = 0.0;
        for x in 0..xmax {
            let w = f.eval(((x + xmin) as f64 - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for x in 0..ksize {
            let v = if x < xmax { if ww != 0.0 { k[x] / ww } else { k[x] } } else { 0.0 };
            kk[xx * ksize + x] =
                if v < 0.0 { (-0.5 + v * (1u32 << PRECISION_BITS) as f64) as i32 } else { (0.5 + v * (1u32 << PRECISION_BITS) as f64) as i32 };
        }
        bounds.push((xmin, xmax));
    }
    (ksize, bounds, kk)
}

#[inline]
fn clip8(v: i64) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

/// Pillow's nearest-neighbor coordinates start half a step in and accumulate each step.
pub fn pil_nearest(src: &[u8], w: usize, h: usize, ch: usize, dw: usize, dh: usize) -> Vec<u8> {
    let (step_x, step_y) = (w as f64 / dw as f64, h as f64 / dh as f64);
    let mut columns = Vec::with_capacity(dw);
    let mut source_x = step_x * 0.5;
    for _ in 0..dw {
        columns.push(source_x as usize);
        source_x += step_x;
    }

    let mut out = vec![0; dw * dh * ch];
    let mut source_y = step_y * 0.5;
    for y in 0..dh {
        let row = source_y as usize;
        source_y += step_y;
        if row >= h {
            continue;
        }
        for (x, &column) in columns.iter().enumerate() {
            if column < w {
                let from = (row * w + column) * ch;
                let to = (y * dw + x) * ch;
                out[to..to + ch].copy_from_slice(&src[from..from + ch]);
            }
        }
    }
    out
}

/// BOX follows Pillow's pass order when the height shrinks much more than the width.
pub fn pil_box_resize(src: &[u8], w: usize, h: usize, ch: usize, dw: usize, dh: usize) -> Vec<u8> {
    let shrink_y = h as i64 - dh as i64;
    let shrink_x = w as i64 - dw as i64;
    if shrink_y > 0 && shrink_y > 2 * shrink_x {
        let vertical = pil_resize(src, w, h, ch, w, dh, PilFilter::Box);
        if w == dw {
            return vertical;
        }
        return pil_resize(&vertical, w, dh, ch, dw, dh, PilFilter::Box);
    }
    pil_resize(src, w, h, ch, dw, dh, PilFilter::Box)
}

pub fn pil_resize(src: &[u8], w: usize, h: usize, ch: usize, dw: usize, dh: usize, f: PilFilter) -> Vec<u8> {
    let mut cur = src.to_vec();
    let mut cw = w;
    if dw != w {
        let (ks, bounds, kk) = pil_coeffs(w, dw, f);
        let mut out = vec![0u8; dw * h * ch];
        for y in 0..h {
            for (xx, &(xmin, n)) in bounds.iter().enumerate() {
                for c in 0..ch {
                    let mut ss: i64 = 1 << (PRECISION_BITS - 1);
                    for x in 0..n {
                        ss += cur[(y * w + xmin + x) * ch + c] as i64 * kk[xx * ks + x] as i64;
                    }
                    out[(y * dw + xx) * ch + c] = clip8(ss);
                }
            }
        }
        cur = out;
        cw = dw;
    }
    if dh != h {
        let (ks, bounds, kk) = pil_coeffs(h, dh, f);
        let mut out = vec![0u8; cw * dh * ch];
        for (yy, &(ymin, n)) in bounds.iter().enumerate() {
            for x in 0..cw {
                for c in 0..ch {
                    let mut ss: i64 = 1 << (PRECISION_BITS - 1);
                    for y in 0..n {
                        ss += cur[((ymin + y) * cw + x) * ch + c] as i64 * kk[yy * ks + y] as i64;
                    }
                    out[(yy * cw + x) * ch + c] = clip8(ss);
                }
            }
        }
        cur = out;
    }
    cur
}

/// Composites `rgba` onto pure white and resizes it to multiples of 16 via Pillow Lanczos: at most the area of a
/// view of `res` px, as the painter was trained, and never above its own size, which makes the painter copy it in place.
/// Returns `(width, height, rgb_u8)`.
pub fn prep_adapter_ref_white(rgba: &RgbaImage, res: usize) -> (usize, usize, Vec<u8>) {
    let (w, h) = (rgba.width() as usize, rgba.height() as usize);
    let px = rgba.as_raw();
    let mut rgb = vec![255u8; w * h * 3];
    for i in 0..w * h {
        let a = px[i * 4 + 3] as u32;
        for c in 0..3 {
            let t = px[i * 4 + c] as u32 * a + 255u32 * (255 - a) + 128;
            rgb[i * 3 + c] = (((t >> 8) + t) >> 8) as u8;
        }
    }
    let s = (res as f64 / ((w * h).max(1) as f64).sqrt()).min(1.0);
    let dw = (((w as f64 * s) / 16.0).round_ties_even() as usize * 16).max(16);
    let dh = (((h as f64 * s) / 16.0).round_ties_even() as usize * 16).max(16);
    let resized = pil_resize(&rgb, w, h, 3, dw, dh, PilFilter::Lanczos);
    (dw, dh, resized)
}

/// `08_test_infer_fixes.uncrop_to_canvas`: a painted view of the cropped frame (RGB u8 `[res, res, 3]`)
/// back into the full layout frame at `out_res`.
pub fn uncrop_to_canvas(rgb: &[u8], res: usize, meta: CropMeta, out_res: usize) -> Vec<u8> {
    let CropMeta { h0, crop_side, c0 } = meta;
    if crop_side == h0 {
        return if res == out_res { rgb.to_vec() } else { pil_resize(rgb, res, res, 3, out_res, out_res, PilFilter::Lanczos) };
    }
    let mut bg = [0u8; 3];
    for (c, b) in bg.iter_mut().enumerate() {
        let mut v: Vec<u8> = Vec::with_capacity(res * 24);
        let at = |y: usize, x: usize| rgb[(y * res + x) * 3 + c];
        for y in 0..6 {
            v.extend((0..res).map(|x| at(y, x)));
        }
        for y in res - 6..res {
            v.extend((0..res).map(|x| at(y, x)));
        }
        for y in 0..res {
            v.extend((0..6).map(|x| at(y, x)));
        }
        for y in 0..res {
            v.extend((res - 6..res).map(|x| at(y, x)));
        }
        v.sort_unstable();
        let n = v.len();
        let med = if n % 2 == 0 { (v[n / 2 - 1] as f64 + v[n / 2] as f64) / 2.0 } else { v[n / 2] as f64 };
        *b = med.round_ties_even() as u8;
    }
    let mut canvas: Vec<u8> = bg.repeat(h0 * h0);
    let scaled = pil_resize(rgb, res, res, 3, crop_side, crop_side, PilFilter::Lanczos);
    for y in 0..crop_side {
        let d = ((c0 + y) * h0 + c0) * 3;
        canvas[d..d + crop_side * 3].copy_from_slice(&scaled[y * crop_side * 3..(y + 1) * crop_side * 3]);
    }
    if out_res == h0 {
        canvas
    } else {
        pil_resize(&canvas, h0, h0, 3, out_res, out_res, PilFilter::Lanczos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn read_npy_f32(path: &Path) -> Vec<f32> {
        let bytes = std::fs::read(path).expect("read npy");
        assert_eq!(&bytes[0..6], b"\x93NUMPY");
        let (hlen, off) = if bytes[6] == 1 {
            (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
        } else {
            (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12)
        };
        let header = String::from_utf8_lossy(&bytes[off..off + hlen]);
        assert!(header.contains("'<f4'") && header.contains("'fortran_order': False"), "{}", header);
        bytes[off + hlen..].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }

    fn read_npy_u8(path: &Path) -> Vec<u8> {
        let bytes = std::fs::read(path).expect("read npy u8");
        assert_eq!(&bytes[0..6], b"\x93NUMPY");
        let (hlen, off) = if bytes[6] == 1 {
            (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
        } else {
            (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12)
        };
        bytes[off + hlen..].to_vec()
    }

    #[test]
    fn v9_guide_and_r8_synthetic_smoke_512_and_768() {
        for res in [512usize, 768usize] {
            let hw = res * res;
            let r8 = res / 8;
            let mut g = Geom { res, pos: vec![0f32; 6 * 3 * hw], nrm: vec![0f32; 6 * 3 * hw], msk: vec![0f32; 6 * hw] };
            let margin = res / 6;
            for v in 0..6 {
                for y in margin..(res - margin) {
                    for x in margin..(res - margin) {
                        let i = y * res + x;
                        g.msk[v * hw + i] = 1.0;
                        // Shallow 0.021 overhang cliff (fires at 768 only with V9 sqrt(512/res) scaling!)
                        let z = if y < res / 2 { 0.321 } else { 0.300 };
                        g.pos[(v * 3 + 0) * hw + i] = (x as f32 / (res as f32 * 0.5)) - 1.0;
                        g.pos[(v * 3 + 1) * hw + i] = (y as f32 / (res as f32 * 0.5)) - 1.0;
                        g.pos[(v * 3 + 2) * hw + i] = z;
                        // Sharp 1px hard-edge normal crease along x = res / 2
                        let nx = if x < res / 2 { -0.35 } else { 0.35 };
                        g.nrm[(v * 3 + 0) * hw + i] = nx;
                        g.nrm[(v * 3 + 2) * hw + i] = 0.90;
                    }
                }
            }
            let f47 = geom_r8_features_v9(&g);
            assert_eq!(f47.len(), 6 * 47 * r8 * r8);
            assert!(f47.iter().all(|x| x.is_finite()));

            let hw8 = r8 * r8;
            let max_hard2px = f47[23 * hw8..39 * hw8].iter().copied().fold(0.0f32, f32::max);
            let mean_cov = f47[39 * hw8..43 * hw8].iter().sum::<f32>() / (4 * hw8) as f32;
            let max_crease = f47[43 * hw8..47 * hw8].iter().copied().fold(0.0f32, f32::max);
            assert!(max_hard2px > 0.30, "res={} max_hard2px={}", res, max_hard2px);
            assert!(mean_cov > 0.20, "res={} mean_cov={}", res, mean_cov);
            assert!(max_crease > 0.20, "res={} max_crease={}", res, max_crease);

            let guides = render_guides_v9(&g);
            assert_eq!(guides.len(), 6);
            assert_eq!(guides[0].len(), hw * 3);

            let g2 = downsample_2x_nearest(&g);
            assert_eq!(g2.res, res / 2);
        }
    }

    #[test]
    fn v9_parity_against_python_fixtures() {
        let Ok(ref_root) = std::env::var("POLYSPRITE_V9_REF_DIR") else {
            return;
        };
        let Ok(inp_root) = std::env::var("POLYSPRITE_V9_INPUT_ROOT") else {
            return;
        };
        let rr = Path::new(&ref_root);
        let ir = Path::new(&inp_root);
        let mut cases = 0;
        for entry in std::fs::read_dir(rr).expect("read reference cases") {
            let rd = entry.unwrap().path();
            if !rd.join("f47.npy").is_file() {
                continue;
            }
            let pn = rd.file_name().unwrap().to_string_lossy();
            let inputs = ir.join(pn.as_ref());
            let ld = inputs.join("layouts");
            let guide = read_npy_u8(&rd.join("gs_np.npy"));
            // Each fixture holds six square RGB views at native resolution.
            let res = ((guide.len() / 18) as f64).sqrt() as usize;
            assert!(res > 0 && guide.len() == 18 * res * res, "invalid guide shape for {pn}");
            cases += 1;
            let pos_paths: Vec<String> = (0..6).map(|v| ld.join(format!("positions/view_{}.png", v)).to_string_lossy().into_owned()).collect();
            let nrm_paths: Vec<String> = (0..6).map(|v| ld.join(format!("normals/view_{}.png", v)).to_string_lossy().into_owned()).collect();
            let m25 = m25_prepare(&load_layouts(&pos_paths, &nrm_paths).unwrap());
            let g = m25_resample(&m25, res);

            // 1. 47ch 2px-subcell features against the reference fixtures
            let got_f47 = geom_r8_features_v9(&g);
            let want_f47 = read_npy_f32(&rd.join("f47.npy"));
            assert_eq!(got_f47.len(), want_f47.len());
            let max_f47 = got_f47.iter().zip(&want_f47).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_f47 < 1e-5, "{} f47 max diff {}", pn, max_f47);

            // 2. Native-res V9 RGB guide against the reference fixtures
            let got_guides = render_guides_v9(&g);
            let want_gs = guide;
            let flat_got: Vec<u8> = got_guides.into_iter().flatten().collect();
            assert_eq!(flat_got.len(), want_gs.len());
            let max_g = flat_got.iter().zip(&want_gs).map(|(&a, &b)| (a as i32 - b as i32).unsigned_abs()).max().unwrap_or(0);
            let diff_px = flat_got.iter().zip(&want_gs).filter(|(&a, &b)| (a as i32 - b as i32).unsigned_abs() > 1).count();
            assert!(diff_px == 0 && max_g <= 1, "{} guide diff_px(>1)={} max_g={}", pn, diff_px, max_g);

            // 3. White-background RefAdapterV2 prep against the reference fixtures
            let rgba = image::open(inputs.join("ref.png")).unwrap().to_rgba8();
            let (rw, rh, got_ref) = prep_adapter_ref_white(&rgba, res);
            let want_ref_im = image::open(rd.join("ref_white.png")).unwrap().to_rgb8();
            assert_eq!((rw, rh), (want_ref_im.width() as usize, want_ref_im.height() as usize));
            let diff_ref = got_ref.iter().zip(want_ref_im.as_raw()).filter(|(&a, &b)| (a as i32 - b as i32).unsigned_abs() > 1).count();
            assert_eq!(diff_ref, 0, "{} ref_white pixels differing >1: {}", pn, diff_ref);
        }
        assert!(cases > 0, "no reference cases found");
    }
}
