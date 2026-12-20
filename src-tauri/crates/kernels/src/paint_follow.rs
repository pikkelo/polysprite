//! Carry saved paint on an unchanged triangle topology through vertex edits.
use super::glb_patch::GlbSurface;
use super::paint_layer::{PaintLayer, MATCH_RADIUS, MIN_NORMAL_DOT};

type V = [f64; 3];
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|k| a[k] - b[k])
}
fn dot(a: V, b: V) -> f64 {
    (0..3).map(|k| a[k] * b[k]).sum()
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn wide(p: [f32; 3]) -> V {
    p.map(f64::from)
}

struct Triangle {
    vertices: [usize; 3],
    p: [V; 3],
    normal: V,
    area: f64,
}
impl Triangle {
    fn new(vertices: [usize; 3], positions: &[[f32; 3]]) -> Option<Self> {
        let p = vertices.map(|v| wide(positions[v]));
        let n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        let area = dot(n, n).sqrt();
        (area > 1e-20).then(|| Self {
            vertices,
            p,
            normal: n.map(|v| v / area),
            area,
        })
    }
    fn point(&self, weights: V) -> V {
        std::array::from_fn(|k| (0..3).map(|i| self.p[i][k] * weights[i]).sum())
    }
    fn closest(&self, q: V) -> (f64, V) {
        let ab = sub(self.p[1], self.p[0]);
        let ac = sub(self.p[2], self.p[0]);
        let aq = sub(q, self.p[0]);
        let aa = dot(ab, ab);
        let bb = dot(ac, ac);
        let bc = dot(ab, ac);
        // The squared cross-product avoids cancellation on thin triangles.
        let den = self.area * self.area;
        let u = (bb * dot(aq, ab) - bc * dot(aq, ac)) / den;
        let v = (aa * dot(aq, ac) - bc * dot(aq, ab)) / den;
        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
            let w = [1.0 - u - v, u, v];
            let d = sub(q, self.point(w));
            return (dot(d, d), w);
        }
        let mut best = (f64::INFINITY, [0.0; 3]);
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            let edge = sub(self.p[j], self.p[i]);
            let t = (dot(sub(q, self.p[i]), edge) / dot(edge, edge).max(1e-30)).clamp(0.0, 1.0);
            let mut w = [0.0; 3];
            w[i] = 1.0 - t;
            w[j] = t;
            let d = sub(q, self.point(w));
            let d2 = dot(d, d);
            if d2 < best.0 {
                best = (d2, w);
            }
        }
        best
    }
}

// A triangle BVH bounds the work per paint sample on large atlases.
struct Tree {
    lo: V,
    hi: V,
    faces: Vec<usize>,
    children: Option<Box<[Tree; 2]>>,
}
impl Tree {
    fn build(triangles: &[Triangle], mut faces: Vec<usize>) -> Self {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &f in &faces {
            for p in triangles[f].p {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        let mut children = None;
        if faces.len() > 8 {
            let axis = (0..3)
                .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
                .unwrap();
            let center = |f: usize| triangles[f].p.iter().map(|p| p[axis]).sum::<f64>();
            faces.sort_unstable_by(|&a, &b| center(a).total_cmp(&center(b)));
            let right = faces.split_off(faces.len() / 2);
            children = Some(Box::new([
                Self::build(triangles, std::mem::take(&mut faces)),
                Self::build(triangles, right),
            ]));
        }
        Self {
            lo,
            hi,
            faces,
            children,
        }
    }
    fn distance(&self, q: V) -> f64 {
        (0..3)
            .map(|k| (self.lo[k] - q[k]).max(0.0).max(q[k] - self.hi[k]).powi(2))
            .sum()
    }
    fn nearest(
        &self,
        triangles: &[Triangle],
        q: V,
        normal: V,
        best: &mut (f64, Option<(usize, V)>),
    ) {
        if self.distance(q) > best.0 {
            return;
        }
        if let Some(children) = &self.children {
            let first = usize::from(children[1].distance(q) < children[0].distance(q));
            children[first].nearest(triangles, q, normal, best);
            children[1 - first].nearest(triangles, q, normal, best);
        } else {
            for &f in &self.faces {
                let t = &triangles[f];
                let agreement = dot(t.normal, normal);
                if agreement < MIN_NORMAL_DOT as f64 {
                    continue;
                }
                let (d2, weights) = t.closest(q);
                // Separate pieces can share an edge. Equal distance must not let a less-aligned
                // stationary face take a sample from the moving face it was painted on.
                let better_normal = d2 == best.0
                    && best.1.map_or(true, |(previous, _)| {
                        agreement > dot(triangles[previous].normal, normal)
                    });
                if d2 < best.0 || better_normal {
                    *best = (d2, Some((f, weights)));
                }
            }
        }
    }
}

/// Attach to the old triangles before moving, then evaluate the same barycentric points on the
/// edited triangles. No search in the moved geometry: nearby parts cannot steal the paint.
/// Samples not on this mesh remain unchanged, including paint kept from an earlier cut.
pub fn follow_positions(
    layer: &PaintLayer,
    old: &GlbSurface,
    positions: &[[f32; 3]],
) -> Result<PaintLayer, String> {
    if positions.len() != old.positions.len() || positions.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("Paint needs one finite position for every mesh vertex.".into());
    }
    if old.positions.iter().flatten().any(|v| !v.is_finite())
        || old.faces.iter().flatten().any(|&v| v >= positions.len())
    {
        return Err("The painted mesh has invalid vertex positions or triangles.".into());
    }
    let triangles: Vec<_> = old
        .faces
        .iter()
        .filter_map(|&f| Triangle::new(f, &old.positions))
        .collect();
    if layer.pos.is_empty() || triangles.is_empty() {
        return Ok(layer.clone());
    }
    let tree = Tree::build(&triangles, (0..triangles.len()).collect());
    let mut out = layer.clone();
    for i in 0..layer.pos.len() {
        let radius = layer.size[i].max(1e-6) * MATCH_RADIUS;
        let mut best = ((radius as f64).powi(2), None);
        tree.nearest(
            &triangles,
            wide(layer.pos[i]),
            wide(layer.nrm[i]),
            &mut best,
        );
        let Some((f, weights)) = best.1 else {
            continue;
        };
        let old_triangle = &triangles[f];
        if old_triangle
            .vertices
            .iter()
            .all(|&v| old.positions[v] == positions[v])
        {
            continue;
        }
        let moved = old_triangle.vertices.map(|v| wide(positions[v]));
        out.pos[i] =
            std::array::from_fn(|k| (0..3).map(|j| moved[j][k] * weights[j]).sum::<f64>() as f32);
        let n = cross(sub(moved[1], moved[0]), sub(moved[2], moved[0]));
        let area = dot(n, n).sqrt();
        if area > 1e-20 {
            out.nrm[i] = n.map(|v| (v / area) as f32);
        }
        out.size[i] *= (area / old_triangle.area).max(1e-12).sqrt() as f32;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paint_follow_moves_samples_normals_and_footprints_without_drift() {
        let mut surface = GlbSurface::default();
        for i in 0..12 {
            let x = i as f32 * 2.0;
            let v = surface.positions.len();
            surface
                .positions
                .extend([[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]);
            surface.faces.push([v, v + 1, v + 2]);
        }
        let layer = PaintLayer {
            pos: vec![[0.25, 0.25, 0.], [2.25, 0.25, 0.002], [50., 50., 50.]],
            nrm: vec![[0., 0., 1.]; 3],
            size: vec![0.01; 3],
            rgb: vec![[220, 15, 25], [10, 210, 35], [1, 2, 3]],
            paint: vec![true; 3],
            alpha: vec![255, 0, 255],
        };
        let mut moved = surface.positions.clone();
        moved[..3].copy_from_slice(&[[4., 0., 0.], [4., 0., -2.], [4., 3., 0.]]);
        let followed = follow_positions(&layer, &surface, &moved).unwrap();
        for (a, b) in followed.pos[0].iter().zip([4., 0.75, -0.5]) {
            assert!((*a - b).abs() < 1e-6);
        }
        assert_eq!(followed.nrm[0], [1., 0., 0.]);
        assert!((followed.size[0] - 0.01 * 6f32.sqrt()).abs() < 1e-6);
        assert_eq!(&followed.pos[1..], &layer.pos[1..]);
        assert_eq!(followed.rgb, layer.rgb);
        assert_eq!(followed.alpha, layer.alpha);
        let mut edited = surface.clone();
        edited.positions = moved;
        let restored = follow_positions(&followed, &edited, &surface.positions).unwrap();
        for (a, b) in restored
            .pos
            .iter()
            .flatten()
            .zip(layer.pos.iter().flatten())
        {
            assert!((a - b).abs() < 1e-6);
        }
        assert!((restored.size[0] - 0.01).abs() < 1e-6);
        assert_eq!(restored.nrm, layer.nrm);
    }

    #[test]
    fn paint_follow_shared_edge_prefers_the_painted_surface_normal() {
        let mut surface = GlbSurface {
            positions: vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 1., 0.],
                [0., 0., 0.],
                [0., 1., 0.],
                [-4., 0., 3.],
            ],
            faces: vec![[0, 1, 2], [3, 4, 5]],
            ..Default::default()
        };
        let layer = PaintLayer {
            pos: vec![[0., 0.25, 0.]],
            nrm: vec![[0., 0., 1.]],
            size: vec![0.01],
            rgb: vec![[220, 15, 25]],
            paint: vec![true],
            alpha: vec![255],
        };
        let mut moved = surface.positions.clone();
        for p in &mut moved[..3] {
            p[0] += 4.;
        }
        for _ in 0..2 {
            let out = follow_positions(&layer, &surface, &moved).unwrap();
            assert_eq!(out.pos[0], [4., 0.25, 0.]);
            surface.faces.reverse();
        }
    }

    #[test]
    fn paint_follow_rejects_invalid_vertex_edits() {
        let surface = GlbSurface {
            positions: vec![[0., 0., 0.]],
            ..Default::default()
        };
        assert!(follow_positions(&PaintLayer::default(), &surface, &[]).is_err());
        assert!(follow_positions(&PaintLayer::default(), &surface, &[[f32::NAN, 0., 0.]]).is_err());
    }
}
