//! Marching cubes for the HY3D SDF grid.
//!
//! Produces exactly the triangles, vertex order and vertex bits that `mcubes` 0.1.7 produced
//! for this pipeline (`MeshSide::InsideOnly`, iso level 0), without the per-vertex normals the
//! pipeline never used. Cells are walked along contiguous memory and slabs run in parallel.

use super::mc_tables::{CUBE_CORNER_OFFSETS, EDGE_TABLE, EDGE_VERTEX_PAIRS, TRI_TABLE};
use crate::par;

/// Triangle soup (three vertices per triangle, in order) of the zero level set of `grid`.
///
/// `grid` is a cube of `res³` values laid out `grid[(x * res + y) * res + z]` (`indexing="ij"`,
/// matching `hy3d.rs:hierarchical_extract` and `carve_sdf_grid`). Output axis 0 is `x`, axis 1
/// is `y`, and axis 2 is `z`, spanning `[-bounds, bounds]` (`+Y` up, `+Z` front in glTF).
pub fn marching_cubes_soup(grid: &[f32], res: usize, bounds: f32) -> Vec<[f32; 3]> {
    if res < 2 || grid.len() != res * res * res {
        return Vec::new();
    }
    let scale = (2.0 * bounds) / ((res - 1) as f32);

    let slabs: Vec<Vec<[f32; 3]>> = par::par_map(res - 1, par::threads(), |x| {
        let mut out: Vec<[f32; 3]> = Vec::new();
        let mut cube = [0.0f32; 8];
        let mut pos_list = [[0.0f32; 3]; 12];
        for y in 0..res - 1 {
            // Rows along z for the four (x, y) columns of this cell strip.
            let r00 = &grid[(x * res + y) * res..][..res];
            let r10 = &grid[((x + 1) * res + y) * res..][..res];
            let r11 = &grid[((x + 1) * res + y + 1) * res..][..res];
            let r01 = &grid[(x * res + y + 1) * res..][..res];
            for z in 0..res - 1 {
                cube[0] = r00[z];
                cube[1] = r10[z];
                cube[2] = r11[z];
                cube[3] = r01[z];
                cube[4] = r00[z + 1];
                cube[5] = r10[z + 1];
                cube[6] = r11[z + 1];
                cube[7] = r01[z + 1];
                let mut cube_index = 0usize;
                for (i, &v) in cube.iter().enumerate() {
                    if v < 0.0 {
                        cube_index |= 1 << i;
                    }
                }
                let edges = EDGE_TABLE[cube_index];
                if edges == 0 {
                    continue;
                }
                for i in 0..12 {
                    if edges & (1 << i) == 0 {
                        continue;
                    }
                    let (a, b) = EDGE_VERTEX_PAIRS[i];
                    let (adx, ady, adz) = CUBE_CORNER_OFFSETS[a];
                    let (bdx, bdy, bdz) = CUBE_CORNER_OFFSETS[b];
                    let pa = [
                        (x + adx) as f32 * scale,
                        (y + ady) as f32 * scale,
                        (z + adz) as f32 * scale,
                    ];
                    let pb = [
                        (x + bdx) as f32 * scale,
                        (y + bdy) as f32 * scale,
                        (z + bdz) as f32 * scale,
                    ];
                    let mu = (0.0 - cube[a]) / (cube[b] - cube[a]);
                    pos_list[i] = [
                        pa[0] + (pb[0] - pa[0]) * mu,
                        pa[1] + (pb[1] - pa[1]) * mu,
                        pa[2] + (pb[2] - pa[2]) * mu,
                    ];
                }
                for tri in TRI_TABLE[cube_index].chunks(3) {
                    if tri[0] == -1 {
                        break;
                    }
                    for &edge_id in tri {
                        let p = pos_list[edge_id as usize];
                        // `+ 0.0` turns -0.0 into +0.0.
                        out.push([
                            (p[0] + 0.0) - bounds,
                            (p[1] + 0.0) - bounds,
                            (p[2] + 0.0) - bounds,
                        ]);
                    }
                }
            }
        }
        out
    });

    let total: usize = slabs.iter().map(|s| s.len()).sum();
    let mut verts = Vec::with_capacity(total);
    for s in slabs {
        verts.extend_from_slice(&s);
    }
    verts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(grid: &[f32], res: usize, bounds: f32) -> Vec<[f32; 3]> {
        // `mcubes` indexes `values[(z * res + y) * res + x]`, whereas `grid` is `(x * res + y) * res + z`.
        let mut mc_grid = vec![0.0f32; grid.len()];
        for x in 0..res {
            for y in 0..res {
                for z in 0..res {
                    mc_grid[(z * res + y) * res + x] = grid[(x * res + y) * res + z];
                }
            }
        }
        let span = (res - 1) as f32;
        let mc = mcubes::MarchingCubes::new(
            (res, res, res),
            (2.0 * bounds, 2.0 * bounds, 2.0 * bounds),
            (span, span, span),
            Default::default(),
            mc_grid,
            0.0,
        )
        .unwrap();
        let mesh = mc.generate(mcubes::MeshSide::InsideOnly);
        assert!(mesh.indices.iter().enumerate().all(|(i, &j)| i == j));
        mesh.vertices
            .iter()
            .map(|v| [v.posit.x - bounds, v.posit.y - bounds, v.posit.z - bounds])
            .collect()
    }

    fn bits(v: &[[f32; 3]]) -> Vec<[u32; 3]> {
        v.iter().map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]).collect()
    }

    #[test]
    fn matches_mcubes_crate_bit_for_bit() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut rnd = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32) / ((1u64 << 24) as f32)
        };
        for &res in &[2usize, 3, 17, 40] {
            let c = (res as f32 - 1.0) * 0.5;
            let mut blob = vec![0.0f32; res * res * res];
            let mut noise = vec![0.0f32; res * res * res];
            let mut coarse = vec![0.0f32; res * res * res];
            for a in 0..res {
                for b in 0..res {
                    for cc in 0..res {
                        let i = a * res * res + b * res + cc;
                        let (da, db, dc) = (a as f32 - c, b as f32 * 0.8 - c * 0.7, cc as f32 * 1.3 - c);
                        // Positive inside, like the HY3D grid; lopsided so axis order matters.
                        blob[i] = 0.33 * res as f32 - (da * da + db * db + dc * dc).sqrt() + 0.4 * rnd();
                        noise[i] = rnd() - 0.5;
                        // The +-1 fill values of unrefined octree cells, with exact zeros mixed in.
                        coarse[i] = match (rnd() * 5.0) as u32 {
                            0 => 1.0,
                            1 => -1.0,
                            2 => 0.0,
                            _ => rnd() - 0.5,
                        };
                    }
                }
            }
            for (name, grid) in [("blob", &blob), ("noise", &noise), ("coarse", &coarse)] {
                let want = reference(grid, res, 1.01);
                let got = marching_cubes_soup(grid, res, 1.01);
                assert_eq!(got.len(), want.len(), "{name} res={res}");
                assert!(bits(&got) == bits(&want), "{name} res={res}: vertex bits differ");
                if res >= 17 {
                    assert!(!got.is_empty(), "{name} res={res} should have a surface");
                }
            }
        }
    }
}
