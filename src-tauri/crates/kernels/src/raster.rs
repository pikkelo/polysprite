//! Pure-Rust software z-buffer triangle rasterizer (1:1 replacement for CUDA `custom_rasterizer`).
//!
//! Matches `MeshRender::raster_rasterize` / `raster_interpolate` conventions:
//! - Clip-space positions `[V, 4]` (`x, y, z, w`) mapped to pixel centers `(ix + 0.5, iy + 0.5)`
//!   via `px = (ndc * 0.5 + 0.5) * dim`.
//! - `findices`: `0` = background, `1..=F` = 1-based face index.
//! - `barycentric`: perspective-corrected `(b0, b1, b2)` per pixel.

pub struct RasterResult {
    pub findices: Vec<i32>,    // H * W (0 = bg, 1..=F = face index)
    pub barycentric: Vec<f32>, // H * W * 3
}

/// Rasterize clip-space triangles `[F, 3]` over vertices `[V, 4]` into a `height x width` buffer.
pub fn rasterize(
    pos_clip: &[f32],
    tris: &[i32],
    height: usize,
    width: usize,
) -> Result<RasterResult, String> {
    if pos_clip.len() % 4 != 0 {
        return Err("pos_clip length must be a multiple of 4".into());
    }
    if tris.len() % 3 != 0 {
        return Err("tris length must be a multiple of 3".into());
    }
    let n_verts = pos_clip.len() / 4;
    let n_tris = tris.len() / 3;
    let n_pix = height * width;

    let mut findices = vec![0i32; n_pix];
    let mut barycentric = vec![0.0f32; n_pix * 3];
    let mut zbuf = vec![f32::INFINITY; n_pix];

    let wf = width as f32;
    let hf = height as f32;

    for f in 0..n_tris {
        let i0 = tris[f * 3] as usize;
        let i1 = tris[f * 3 + 1] as usize;
        let i2 = tris[f * 3 + 2] as usize;
        if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts {
            continue;
        }

        let (x0, y0, z0, w0) = (
            pos_clip[i0 * 4],
            pos_clip[i0 * 4 + 1],
            pos_clip[i0 * 4 + 2],
            pos_clip[i0 * 4 + 3],
        );
        let (x1, y1, z1, w1) = (
            pos_clip[i1 * 4],
            pos_clip[i1 * 4 + 1],
            pos_clip[i1 * 4 + 2],
            pos_clip[i1 * 4 + 3],
        );
        let (x2, y2, z2, w2) = (
            pos_clip[i2 * 4],
            pos_clip[i2 * 4 + 1],
            pos_clip[i2 * 4 + 2],
            pos_clip[i2 * 4 + 3],
        );

        // Skip degenerate or behind-camera vertices
        if w0 <= 1e-6 || w1 <= 1e-6 || w2 <= 1e-6 {
            continue;
        }
        let inv_w0 = 1.0 / w0;
        let inv_w1 = 1.0 / w1;
        let inv_w2 = 1.0 / w2;

        let sx0 = (x0 * inv_w0 * 0.5 + 0.5) * wf;
        let sy0 = (y0 * inv_w0 * 0.5 + 0.5) * hf;
        let sz0 = z0 * inv_w0;

        let sx1 = (x1 * inv_w1 * 0.5 + 0.5) * wf;
        let sy1 = (y1 * inv_w1 * 0.5 + 0.5) * hf;
        let sz1 = z1 * inv_w1;

        let sx2 = (x2 * inv_w2 * 0.5 + 0.5) * wf;
        let sy2 = (y2 * inv_w2 * 0.5 + 0.5) * hf;
        let sz2 = z2 * inv_w2;

        // Signed 2x screen-space triangle area
        let area = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
        if area.abs() < 1e-8 {
            continue;
        }
        let inv_area = 1.0 / area;

        let min_x = sx0.min(sx1).min(sx2).floor().max(0.0) as isize;
        let max_x = sx0.max(sx1).max(sx2).ceil().min(wf - 1.0) as isize;
        let min_y = sy0.min(sy1).min(sy2).floor().max(0.0) as isize;
        let max_y = sy0.max(sy1).max(sy2).ceil().min(hf - 1.0) as isize;
        if min_x > max_x || min_y > max_y {
            continue;
        }

        // Edge deltas
        let e0_dx = sy1 - sy2;
        let e0_dy = sx2 - sx1;
        let e1_dx = sy2 - sy0;
        let e1_dy = sx0 - sx2;
        let e2_dx = sy0 - sy1;
        let e2_dy = sx1 - sx0;

        for iy in min_y..=max_y {
            let py = iy as f32 + 0.5;
            let row_off = (iy as usize) * width;
            for ix in min_x..=max_x {
                let px = ix as f32 + 0.5;
                let a0 = ((px - sx1) * e0_dx + (py - sy1) * e0_dy) * inv_area;
                let a1 = ((px - sx2) * e1_dx + (py - sy2) * e1_dy) * inv_area;
                let a2 = ((px - sx0) * e2_dx + (py - sy0) * e2_dy) * inv_area;
                if a0 < -1e-6 || a1 < -1e-6 || a2 < -1e-6 {
                    continue;
                }
                let a0 = a0.max(0.0);
                let a1 = a1.max(0.0);
                let a2 = a2.max(0.0);

                let z = a0 * sz0 + a1 * sz1 + a2 * sz2;
                let pidx = row_off + ix as usize;
                if z < zbuf[pidx] {
                    // Perspective-correct barycentrics
                    let pw0 = a0 * inv_w0;
                    let pw1 = a1 * inv_w1;
                    let pw2 = a2 * inv_w2;
                    let pw_sum = pw0 + pw1 + pw2;
                    let inv_pw = if pw_sum > 1e-12 { 1.0 / pw_sum } else { 1.0 };

                    zbuf[pidx] = z;
                    findices[pidx] = (f + 1) as i32;
                    barycentric[pidx * 3] = pw0 * inv_pw;
                    barycentric[pidx * 3 + 1] = pw1 * inv_pw;
                    barycentric[pidx * 3 + 2] = pw2 * inv_pw;
                }
            }
        }
    }

    Ok(RasterResult {
        findices,
        barycentric,
    })
}
