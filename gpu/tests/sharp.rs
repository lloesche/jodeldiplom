//! SHARP's checkpoint (setup's `sharp.pt`: `JODEL_SHARP_MODEL`, else the
//! player's data folder's): its footprint read from the shapes alone.
//! Skipped with a note where the checkpoint is not there (`make test`: a
//! failure, `jodel_testkit::needs`).
//!
//! The network was held stage by stage to its authors' PyTorch outputs on
//! one picture (f32, TF32 off) while it was written, a check that needed
//! their code's dumps and is gone. On the fast path the stages ended where
//! the authors' own code does in its default precision (its convolutions in
//! TF32) against the f32 dumps: the Gaussians' heads amplify any rounding
//! (their features moved by 0.72 and 0.82 of their range there, ours by
//! 0.80 and 0.81), and ours ended where theirs did (the means 0.999 999 2
//! and 0.019 against 0.999 999 2 and 0.019, the colours 0.999 995 and 0.079
//! against 0.999 996 and 0.077, the opacities 0.998 2 and 0.92 against
//! 0.998 3 and 0.92, the shapes 0.77 and 138 against 0.80 and 152). Its
//! encoder runs in f32 there; ours in f16 moved the encodings by up to
//! 0.014, which the heads' amplification swamps.

use jodel_gpu::vision::sharp::GpuSharp;
use jodel_gpu::Precision;
use jodel_tensors::TorchFile;

#[test]
fn the_footprint_is_read_from_the_shapes_alone() {
    let Some(file) = jodel_testkit::needs::model("JODEL_SHARP_MODEL", "sharp.pt") else {
        return;
    };
    let t = TorchFile::open(&file).unwrap();
    let f = GpuSharp::footprint(&t, Precision::Full).unwrap();
    eprintln!("footprint: {f:?}");
    // About 2.6 GB of weights (the checkpoint's less what is not run), and
    // working buffers of a few GB.
    assert!(
        (2_400_000_000..2_900_000_000).contains(&f.resident),
        "{f:?}"
    );
    assert!((2_000_000_000..8_000_000_000).contains(&f.working), "{f:?}");
    // On tensor cores the matrices in f16: about half (the rest, norms and
    // biases, stays f32); else the same.
    let fast = GpuSharp::footprint(&t, Precision::Fast).unwrap();
    eprintln!("on the fast path: {fast:?}");
    assert!(
        fast.resident == f.resident
            || (f.resident * 45 / 100..f.resident * 55 / 100).contains(&fast.resident),
        "{fast:?}"
    );
}
