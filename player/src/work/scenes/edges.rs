//! Flash3D's depth edges made a step ([`snapped`]): its depth is blurred
//! where a thing stands in front of another, so the surface's Gaussians at
//! the edge float in between, a ramp of a few grid pixels from near to far.
//! Moved by the camera, each slides by its own depth's parallax: the ramp
//! comes apart into strands a grid pixel apart (a comb, or waves). Each
//! such Gaussian nearer the near side is put on it, and the edge moves as
//! one with what it belongs to; one nearer the far side is left out (its
//! colour is the edge's, an outline of the near side left behind on the
//! far one), but where it is all but the far side's own. What opens
//! behind is the fill's, as anywhere else.

use super::splats::Splats;

/// How far around a Gaussian its sides are looked for, in grid pixels.
const REACH: i32 = 3;

/// The least jump in disparity (1/depth) within [`REACH`] that is an edge,
/// as a share of the scene's middle disparity: a slope's (a floor, a
/// wall seen aslant) stays well under it, a thing in front of another is
/// far over it.
const JUMP: f32 = 0.15;

/// How far from the far side's disparity towards the near side's a
/// Gaussian on an edge may lie and still be the far side's own (a share
/// of the jump); past it, nearer the far side than the near, it is the
/// edge in between and left out.
const MIXED: f32 = 0.1;

/// The depth each of `s`'s surface Gaussians is drawn at (in their order):
/// its own, or where it lies on a depth edge, the near side's where its
/// disparity is nearer that, the far side's where it is the far side's
/// own; none (left out, the fill showing) where it is in between nearer
/// the far side.
pub fn snapped(s: &Splats) -> Vec<Option<f32>> {
    let surface = &s.means[..s.surface.min(s.means.len())];
    let mut depths: Vec<Option<f32>> = surface.iter().map(|m| Some(m[2])).collect();
    let disparity = |z: f32| if z > 0.0 { 1.0 / z } else { 0.0 };
    let mut middle: Vec<f32> = (surface.iter().map(|m| m[2]))
        .filter(|&z| z > 0.0)
        .map(disparity)
        .collect();
    if middle.is_empty() {
        return depths;
    }
    let half = middle.len() / 2;
    let middle = *middle.select_nth_unstable_by(half, f32::total_cmp).1;
    let jump = JUMP * middle;

    // Each Gaussian's grid pixel from its place on the picture (the ring
    // past its edge included); where two share one, the nearer's.
    let ring = super::splats::RING_KEPT as i32 + REACH;
    let (w, h) = (s.grid.0 as i32 + 2 * ring, s.grid.1 as i32 + 2 * ring);
    let cell = |m: &[f32; 3]| -> Option<usize> {
        if m[2].is_nan() || m[2] <= 0.0 {
            return None;
        }
        let u = (m[0] / m[2]) * s.focal_x + 0.5;
        let v = (m[1] / m[2]) * s.focal_y + 0.5;
        let x = (u * s.grid.0 as f32).floor() as i32 + ring;
        let y = (v * s.grid.1 as f32).floor() as i32 + ring;
        ((0..w).contains(&x) && (0..h).contains(&y)).then(|| (y * w + x) as usize)
    };
    let mut grid = vec![0.0f32; (w * h) as usize];
    for m in surface {
        if let Some(c) = cell(m) {
            grid[c] = grid[c].max(disparity(m[2]));
        }
    }

    for (m, depth) in surface.iter().zip(&mut depths) {
        let Some(c) = cell(m) else { continue };
        let (x, y) = ((c as i32) % w, (c as i32) / w);
        let (mut near, mut far) = (0.0f32, f32::INFINITY);
        for dy in -REACH..=REACH {
            for dx in -REACH..=REACH {
                let (nx, ny) = (x + dx, y + dy);
                if !(0..w).contains(&nx) || !(0..h).contains(&ny) {
                    continue;
                }
                let d = grid[(ny * w + nx) as usize];
                if d > 0.0 {
                    near = near.max(d);
                    far = far.min(d);
                }
            }
        }
        if near - far < jump {
            continue;
        }
        let own = disparity(m[2]);
        *depth = if near - own <= own - far {
            Some(1.0 / near)
        } else if own - far <= MIXED * (near - far) {
            Some(1.0 / far)
        } else {
            // Its colour is the edge's, part the near side's: left behind,
            // it would be the near side's outline on the far one.
            None
        };
    }
    depths
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gaussians a grid pixel apart on a `w` × 1 grid (focal lengths 1),
    /// at the depths `z`, one a pixel's centre.
    fn row(z: &[f32]) -> Splats {
        let w = z.len() as u32;
        let means = (z.iter().enumerate())
            .map(|(i, &z)| {
                let u = (i as f32 + 0.5) / w as f32;
                [(u - 0.5) * z, 0.0, z]
            })
            .collect::<Vec<_>>();
        let n = means.len();
        Splats {
            picture: "abc".into(),
            focal_x: 1.0,
            focal_y: 1.0,
            grid: (w, 1),
            surface: n,
            means,
            opacity: vec![0.5; n],
            scales: vec![[0.01; 3]; n],
            rotations: vec![[1.0, 0.0, 0.0, 0.0]; n],
            colours: vec![[0; 3]; n],
        }
    }

    /// A blurred edge (near at 1 m, far at 4 m, three in between) becomes
    /// a step: one in between nearer the near side's disparity is put on
    /// it; one nearer the far side's, the edge's colour, is left out; one
    /// all but the far side's is put on it; those away from the edge keep
    /// their own.
    #[test]
    fn a_blurred_edge_becomes_a_step() {
        let z = [1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 2.5, 3.9, 4.0, 4.0, 4.0, 4.0];
        let s = snapped(&row(&z));
        // 1.2 m (disparity 0.83) is nearer 1 m's 1.0; 2.5 m (0.4) is
        // nearer 4 m's 0.25 but a fifth of the jump from it; 3.9 m (0.256)
        // all but on it.
        assert_eq!(
            &s[4..9],
            &[Some(1.0), Some(1.0), None, Some(4.0), Some(4.0)]
        );
        assert_eq!(s[0], Some(1.0));
        assert_eq!(s[11], Some(4.0));
    }

    /// A slope (a floor going away, its disparity falling evenly) is left
    /// as it is: no step within reach is a jump.
    #[test]
    fn a_slope_is_left_as_it_is() {
        let z: Vec<f32> = (0..40).map(|i| 1.0 / (1.0 - i as f32 * 0.01)).collect();
        let kept: Vec<Option<f32>> = z.iter().copied().map(Some).collect();
        assert_eq!(snapped(&row(&z)), kept);
    }
}
