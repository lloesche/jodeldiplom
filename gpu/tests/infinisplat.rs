//! InfiniSplat's checkpoint (setup's `infinisplat-rgb.ckpt`:
//! `JODEL_INFINISPLAT_MODEL`, else the player's data folder's): its
//! footprint read from the shapes alone, and a picture made into Gaussians
//! on the GPU and checked to be the picture seen in 3D (the generated scene,
//! `jodel_gpu::vision::check::scene`; a PNG `JODEL_INFINISPLAT_PICTURE`
//! names instead, a real story scene's, say). Skipped with a note where the
//! checkpoint or a usable GPU is not there (`jodel_testkit::needs`: no GPU
//! fails `make test`).
//!
//! The network was held stage by stage to its authors' PyTorch outputs on
//! one picture (f32, TF32 off) while it was written, each CPU stage on the
//! reference's own input; a check that needed their code's dumps and is
//! gone. On the fast path the stages ended closer to the f32 dumps than the
//! authors' own code does in its precision (Depth Pro in f16, DINOv3 in
//! bf16, the head's convolutions in TF32) at every stage: the head's
//! changes at 0.999 999 and 0.14 (correlation, the largest difference over
//! the range) against their 0.999 973 and 0.81; Depth Pro's encodings were
//! held to about what the authors' own reach (0.999 997 5 and 0.012 at the
//! first level, 0.999 999 8 and 0.0016 at the last).

use std::time::Instant;

use jodel_gpu::vision::infinisplat::{GpuInfiniSplat, POINTS};
use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::Precision;
use jodel_tensors::TorchFile;
use jodel_testkit::needs;

/// The generated scene's side, in pixels: about a story scene's height.
const SIDE: usize = 768;

/// The checkpoint, where it is (with a note, or a failure, where not).
fn checkpoint() -> Option<TorchFile> {
    let file = needs::model("JODEL_INFINISPLAT_MODEL", "infinisplat-rgb.ckpt")?;
    Some(TorchFile::open(&file).unwrap())
}

#[test]
fn the_footprint_is_read_from_the_shapes_alone() {
    let Some(t) = checkpoint() else {
        return;
    };
    let f = GpuInfiniSplat::footprint(&t, Precision::Full).unwrap();
    eprintln!("footprint: {f:?}");
    // About 3.8 GB of weights (the checkpoint's in f32, less Depth Pro's
    // field-of-view network), and working buffers of a few GB.
    assert!(
        (3_600_000_000..4_000_000_000).contains(&f.resident),
        "{f:?}"
    );
    assert!((1_000_000_000..5_000_000_000).contains(&f.working), "{f:?}");
    // On tensor cores the matrices in f16: about half (the rest, norms and
    // biases, stays f32); else the same.
    let fast = GpuInfiniSplat::footprint(&t, Precision::Fast).unwrap();
    eprintln!("on the fast path: {fast:?}");
    assert!(
        fast.resident == f.resident
            || (f.resident * 45 / 100..f.resident * 55 / 100).contains(&fast.resident),
        "{fast:?}"
    );
}

/// A real scene's picture: about every point asked for kept, every value
/// a finite number, every Gaussian in front of the camera and seen inside
/// the picture, and their colours the picture's.
#[test]
fn a_real_scene_is_seen_in_3d() {
    let Some(t) = checkpoint() else {
        return;
    };
    let image = match std::env::var_os("JODEL_INFINISPLAT_PICTURE") {
        Some(file) => {
            let png = image::open(&file).unwrap().to_rgb8();
            let (w, h) = (png.width() as usize, png.height() as usize);
            Rgb::new(w, h, png.into_raw())
        }
        None => jodel_gpu::vision::check::scene(SIDE),
    };
    let (w, h) = (image.width, image.height);
    let model = match GpuInfiniSplat::new(&t, jodel_gpu::vision::check::precision()) {
        Ok(model) => model,
        Err(e) => {
            needs::no_gpu(e);
            return;
        }
    };
    let started = Instant::now();
    let g = model.gaussians(&image, 55.0).unwrap();
    let n = g.means.len();
    eprintln!("{w} × {h}: {n} Gaussians in {:?}", started.elapsed());
    assert!(n > POINTS * 9 / 10 && n <= POINTS, "{n}");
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
    // Each centre seen about where its point was picked, moved by its
    // change: a few go past the picture's edge (of their authors' own on
    // the fixture's picture, 98.7 % are inside it, 99.6 % within 2 % of
    // its edge).
    let within = |margin: f32| {
        let (mx, my) = (margin * w as f32, margin * h as f32);
        let seen = |[x, y, z]: &&[f32; 3]| {
            let (u, v) = (g.fx * x / z + g.cx, g.fy * y / z + g.cy);
            (-mx..=w as f32 + mx).contains(&u) && (-my..=h as f32 + my).contains(&v)
        };
        g.means.iter().filter(seen).count()
    };
    let (exactly, near) = (within(0.0), within(0.02));
    eprintln!("inside the picture: {exactly} of {n}, within 2 % of its edge: {near}");
    assert!(exactly as f64 >= 0.97 * n as f64 && near as f64 >= 0.99 * n as f64); // Their mean colour the picture's (both linear light).
    let linear = |v: f32| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    for c in 0..3 {
        let picture = image
            .data
            .iter()
            .skip(c)
            .step_by(3)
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
}
