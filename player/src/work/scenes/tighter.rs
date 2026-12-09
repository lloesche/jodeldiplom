//! InfiniSplat's Gaussians drawn tighter than made ([`tighter`]): its
//! network makes them wide and half seen through (some 1.5 to 2.5 pixels
//! of spread at a 1344 × 768 picture, against SHARP's 0.75), so its
//! scenes look soft. They are many, about one and a half to each pixel of
//! the picture, so each can be narrower and a little more opaque and they
//! still cover the surface: at rest the scene comes out a quarter less
//! blurred (1.3 pixels of spread on a song's 11 scenes, 1.4 dB nearer the
//! picture), turned about it as the Story tab's preview turns it as few
//! holes as SHARP's leave there. Narrower still lets the picture through
//! at rest (and more holes as the camera turns); a cap on the widest leaves the
//! sky and plain walls, where its points are sparse, full of holes.
//! Nothing kept changes: the file stays the network's, tightened each
//! time it is read.

use super::splats::Splats;

/// The share of its spread each Gaussian keeps.
pub const SHRINK: f32 = 0.7;

/// How much more opaque each is (its opacity's complement raised to this):
/// what the narrower ones no longer overlap.
pub const COVER: f32 = 1.5;

/// `s` (InfiniSplat's) with each Gaussian [`SHRINK`]'s share as wide and
/// [`COVER`] more opaque; where they are, their turn and colour kept.
pub fn tighter(mut s: Splats) -> Splats {
    for scale in &mut s.scales {
        *scale = scale.map(|v| v * SHRINK);
    }
    for o in &mut s.opacity {
        *o = 1.0 - (1.0 - o.clamp(0.0, 1.0)).powf(COVER);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Narrower and more opaque, the rest as it was; none seen through
    /// stays so, none fully opaque stays so.
    #[test]
    fn each_is_narrower_and_more_opaque_where_it_was() {
        let s = Splats {
            picture: "h".into(),
            focal_x: 0.96,
            focal_y: 1.68,
            grid: (4, 4),
            surface: 0,
            means: vec![[0.1, -0.2, 3.0]; 3],
            opacity: vec![0.5, 0.0, 1.0],
            scales: vec![[0.01, 0.02, 0.001]; 3],
            rotations: vec![[0.6, 0.8, 0.0, 0.0]; 3],
            colours: vec![[10, 20, 30]; 3],
        };
        let t = tighter(s.clone());
        for (got, want) in t.scales[0].iter().zip([0.007, 0.014, 0.0007]) {
            assert!((got - want).abs() < 1e-7, "{got} {want}");
        }
        assert!((t.opacity[0] - (1.0 - 0.5f32.powf(1.5))).abs() < 1e-6);
        assert!(t.opacity[0] > s.opacity[0]);
        assert_eq!((t.opacity[1], t.opacity[2]), (0.0, 1.0));
        assert_eq!(t.means, s.means);
        assert_eq!(t.rotations, s.rotations);
        assert_eq!(t.colours, s.colours);
        assert_eq!(
            (t.grid, t.surface, t.picture),
            (s.grid, s.surface, s.picture)
        );
    }
}
