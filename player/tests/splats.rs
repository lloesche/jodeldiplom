//! A scene's Gaussians as kept, from the Gaussians Flash3D's authors' code
//! made of one picture (the fixture in the folder `JODEL_FLASH3D_FIXTURE`
//! names: `.npy` arrays, f32): how many are kept, how large their file is,
//! and that they read back within what the eye can tell. Skipped with a
//! note where the fixture is missing.

#![allow(
    clippy::disallowed_methods,
    reason = "tests: the fixture read as it is"
)]

use std::path::{Path, PathBuf};

use jodel_gpu::vision::camera::Camera;
use jodel_gpu::vision::flash3d::Gaussians;
use jodel_gpu::vision::splat::{Shot, PAD, SIZE};
use jodeldiplom::work::scenes::splats::{from_bytes, from_gaussians, to_bytes, VERSION};

/// An `.npy` array of f32 (little-endian, C order): its values.
fn npy(dir: &Path, name: &str) -> Vec<f32> {
    let path = dir.join(format!("{name}.npy"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let (len, start) = if bytes[6] == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        let len: [u8; 4] = bytes[8..12].try_into().unwrap();
        (u32::from_le_bytes(len) as usize, 12)
    };
    let header = std::str::from_utf8(&bytes[start..start + len]).unwrap();
    assert!(header.contains("'<f4'"), "{header}");
    (bytes[start + len..].as_chunks::<4>().0.iter())
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn chunks<const N: usize>(values: &[f32]) -> Vec<[f32; N]> {
    values.as_chunks::<N>().0.to_vec()
}

#[test]
fn the_fixture_s_gaussians_keep_small_and_read_back_within_a_pixel() {
    let Some(dir) = std::env::var_os("JODEL_FLASH3D_FIXTURE").map(PathBuf::from) else {
        eprintln!("no JODEL_FLASH3D_FIXTURE: skipped");
        return;
    };
    let (w, h) = (SIZE.0 + 2 * PAD, SIZE.1 + 2 * PAD);
    let k = npy(&dir, "01_K_src");
    let camera = Camera {
        fx: k[0],
        fy: k[5],
        cx: k[2],
        cy: k[6],
    };
    let g = Gaussians {
        width: w,
        height: h,
        depths: [Vec::new(), Vec::new()],
        means: chunks(&npy(&dir, "11_means")),
        opacity: npy(&dir, "11_opacity"),
        scales: chunks(&npy(&dir, "11_scales")),
        rotations: chunks(&npy(&dir, "11_rotation_wxyz")),
        colours: chunks(&npy(&dir, "11_sh_coeffs_rgb")),
    };
    assert_eq!(g.means.len(), 2 * w * h);
    let shot = Shot {
        width: w,
        height: h,
        pixels: Vec::new(),
        focal: (camera.fx / SIZE.0 as f32, camera.fy / SIZE.1 as f32),
        camera,
    };
    let s = from_gaussians("a hash".into(), &g, &shot);
    let bytes = to_bytes(VERSION, &s);
    let faint = g.opacity.iter().filter(|&&o| o < 1.0 / 255.0).count();
    let faint_fill = g.opacity[w * h..]
        .iter()
        .filter(|&&o| o < 1.0 / 255.0)
        .count();
    eprintln!(
        "{} of {} kept ({} surface, {} fill); {} too faint ({} of them fill); {:.2} MB",
        s.count(),
        g.means.len(),
        s.surface,
        s.count() - s.surface,
        faint,
        faint_fill,
        bytes.len() as f64 / 1e6
    );
    assert!(bytes.len() < 20_000_000, "{} bytes", bytes.len());
    // The surface is seen through: no fill Gaussian is hidden behind it.
    let mut surface = g.opacity[..w * h].to_vec();
    surface.sort_by(f32::total_cmp);
    let opaque = surface.iter().filter(|&&o| o >= 0.99).count();
    eprintln!(
        "surface opacity: median {:.2}, 90th {:.2}; {opaque} of {} at 0.99 or more",
        surface[w * h / 2],
        surface[w * h * 9 / 10],
        w * h
    );
    // The ring kept only 32 px wide: at most what is left inside it.
    let inside = (SIZE.0 + 64) * (SIZE.1 + 64);
    assert!(s.count() <= 2 * inside && s.surface <= inside);

    let (made, back) = from_bytes(&bytes).expect("read back");
    assert_eq!((made.as_str(), back.count()), (VERSION, s.count()));
    assert_eq!(back.colours, s.colours);
    // Each centre where it was, as drawn at the picture's own size: the
    // worst shift in pixels, and in depth as a part of the depth.
    let (dw, dh) = (1344.0, 768.0);
    let (fx, fy) = (dw * s.focal_x, dh * s.focal_y);
    let at = |m: [f32; 3]| (fx * m[0] / m[2], fy * m[1] / m[2]);
    let (mut pixels, mut depth) = (0f32, 0f32);
    for (a, b) in s.means.iter().zip(&back.means) {
        let ((ax, ay), (bx, by)) = (at(*a), at(*b));
        pixels = pixels.max((ax - bx).abs().max((ay - by).abs()));
        depth = depth.max((a[2] - b[2]).abs() / a[2]);
    }
    let mut scale = 0f32;
    for (a, b) in s.scales.iter().zip(&back.scales) {
        for (a, b) in a.iter().zip(b) {
            scale = scale.max((a - b).abs() / a);
        }
    }
    let mut turn = 0f32;
    for (a, b) in s.rotations.iter().zip(&back.rotations) {
        let dot: f32 = a.iter().zip(b).map(|(a, b)| a * b).sum();
        turn = turn.max(2.0 * dot.abs().min(1.0).acos().to_degrees());
    }
    let opacity = (s.opacity.iter().zip(&back.opacity))
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    eprintln!(
        "worst: centre {pixels:.3} px, depth {:.3} %, scale {:.3} %, turn {turn:.2}°, opacity {opacity:.4}",
        depth * 100.0,
        scale * 100.0
    );
    assert!(pixels < 0.5, "{pixels} px");
    assert!(depth < 1e-3 && scale < 5e-3 && opacity <= 0.5 / 255.0 + 1e-6);
    assert!(turn < 2.0, "{turn}°");
}
