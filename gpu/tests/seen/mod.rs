//! What the tests of the networks that make a whole scene of Gaussians
//! (SHARP, InfiniSplat) hold them to on a picture: every value a finite
//! number, every Gaussian in front of the camera, their colours the
//! picture's, and on the generated scene their depths in its order.

use jodel_gpu::vision::check::Seen;
use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::vision::CameraGaussians;

/// The shares of `g`'s centres seen inside `image` and within 2 % of its
/// edge, after holding `g` to the rest (the depths' order where `scene`:
/// `image` is the generated scene).
pub fn camera_gaussians(g: &CameraGaussians, image: &Rgb, scene: bool) -> (f64, f64) {
    let (w, h) = (image.width, image.height);
    let n = g.means.len();
    let finite = |v: &[f32]| v.iter().all(|x| x.is_finite());
    assert!(g.means.iter().all(|m| finite(m) && m[2] > 0.0));
    assert!(g
        .scales
        .iter()
        .all(|s| finite(s) && s.iter().all(|&v| v > 0.0)));
    assert!(g.rotations.iter().all(|q| finite(q)));
    assert!(g.opacity.iter().all(|&o| o > 0.0 && o <= 1.0));
    assert!(g
        .colours
        .iter()
        .flatten()
        .all(|&c| (0.0..=1.0).contains(&c)));
    let seen_at = |[x, y, z]: &[f32; 3]| (g.fx * x / z + g.cx, g.fy * y / z + g.cy);
    let within = |margin: f32| {
        let (mx, my) = (margin * w as f32, margin * h as f32);
        let inside = |m: &&[f32; 3]| {
            let (u, v) = seen_at(m);
            (-mx..=w as f32 + mx).contains(&u) && (-my..=h as f32 + my).contains(&v)
        };
        g.means.iter().filter(inside).count() as f64 / n as f64
    };
    let (exactly, near) = (within(0.0), within(0.02));
    eprintln!(
        "{n} Gaussians: {:.2} % inside the picture, {:.2} % within 2 % of its edge",
        100.0 * exactly,
        100.0 * near
    );
    // Their mean colour the picture's (both linear light).
    let linear = |v: f32| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    for c in 0..3 {
        let picture = (image.data.iter().skip(c).step_by(3))
            .map(|&b| f64::from(linear(f32::from(b) / 255.0)))
            .sum::<f64>()
            / (w * h) as f64;
        let ours = g.colours.iter().map(|v| f64::from(v[c])).sum::<f64>() / n as f64;
        eprintln!("channel {c}: the picture's mean {picture:.4}, the Gaussians' {ours:.4}");
        // Within a fifth: the points crowd where the edges are strong.
        assert!(
            (picture - ours).abs() < 0.2 * picture + 0.01,
            "{picture} {ours}"
        );
    }
    if scene {
        let points = g.means.iter().map(|m| {
            let (u, v) = seen_at(m);
            (u / w as f32, v / h as f32, m[2])
        });
        let seen = Seen::of(points).expect("Gaussians in each place");
        eprintln!("{seen:?}");
        assert!(seen.ordered(), "{seen:?}");
    }
    (exactly, near)
}
