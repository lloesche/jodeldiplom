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

use crate::seen;

/// The generated scene's side, in pixels: about a story scene's height.
const SIDE: usize = 768;

/// The least shares of the Gaussians seen inside the picture, and within
/// 2 % of its edge. On the generated scene 97.95 % and 98.79 % on both
/// precisions, the same from the network's first commit (f32 alone) on;
/// the multiply's rework (2026-12-08) left its output the same to the bit
/// on either. The bars were 97 % and 99 % while the test ran on a story
/// scene's picture, the second from the authors' own share on the
/// fixture's picture (99.6 %): one picture's share, not the generated
/// scene's.
const INSIDE: f64 = 0.97;
const NEAR: f64 = 0.98;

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

/// A picture made into Gaussians (the generated scene, or a PNG
/// `JODEL_INFINISPLAT_PICTURE` names): about every point asked for kept,
/// held as `seen::camera_gaussians` holds them (on the generated scene
/// their depths in its order), and most of them seen inside the picture.
#[test]
#[ignore = "slow real-model test; run via make test-models"]
fn a_real_scene_is_seen_in_3d() {
    let Some(t) = checkpoint() else {
        return;
    };
    let named = std::env::var_os("JODEL_INFINISPLAT_PICTURE");
    let image = match &named {
        Some(file) => {
            let png = image::open(file).unwrap().to_rgb8();
            let (w, h) = (png.width() as usize, png.height() as usize);
            Rgb::new(w, h, png.into_raw())
        }
        None => jodel_gpu::vision::check::scene(SIDE),
    };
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
    eprintln!("{n} Gaussians in {:?}", started.elapsed());
    assert!(n > POINTS * 9 / 10 && n <= POINTS, "{n}");
    let (exactly, near) = seen::camera_gaussians(&g, &image, named.is_none());
    // Each centre seen about where its point was picked, moved by its
    // change: a few go past the picture's edge.
    assert!(exactly >= INSIDE && near >= NEAR, "{exactly} {near}");
}
