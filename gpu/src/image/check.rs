//! The tensor-core attention checked on the device before the picture
//! models trust it: a driver can compute it wrongly while every other
//! kernel is right (NVIDIA's 610.88 on an RTX 4070 did: every picture was
//! noise; 621.47 fixed it). The first plan that would run it
//! ([`super::gpu::Loaded::plan`]) runs one small attention (150 tokens, two
//! heads) on the tensor cores and on f32 multiply-adds on the same device,
//! a few milliseconds, once a process, and holds the two to the kernel
//! tests' tolerance. Where they differ, or the check cannot run, the
//! attention runs on f32 multiply-adds for the rest of the process; the
//! matrix multiplies stay on the tensor cores. The vision network runs the
//! same attention kernels (`crate::attention`) and asks the same verdict
//! ([`tensor_core_attention_right`]).

use std::sync::{Arc, OnceLock};

use super::gpu::{Gpu, Loaded, Made, Tiles};
use super::plan::{At, Plan};
use crate::engine::{Input, Output};
use crate::Turned;

/// The tolerance of the tensor-core kernels, their inputs rounded to f16.
pub(super) const F16_TOLERANCE: f32 = 4e-3;

/// The attention's tolerance: the f16 inputs' three times over, as its
/// tests hold it.
pub(super) const ATTENTION_TOLERANCE: f32 = 3.0 * F16_TOLERANCE;

/// The check's tokens and heads: a partial tile of queries and of keys on
/// either kernel.
const TOKENS: usize = 150;
const HEADS: usize = 2;

/// The check's verdict, once a process: why the tensor-core attention is
/// not trusted, where it is not.
static CHECKED: OnceLock<Result<(), String>> = OnceLock::new();

/// Whether the tensor-core attention on `gpu`'s `tiles` is right: checked
/// the first time it is asked, once a process.
pub(super) fn attention_right(gpu: &Arc<Turned<Gpu>>, tiles: Tiles) -> bool {
    CHECKED
        .get_or_init(|| verdict(compare(gpu, tiles), &described(&gpu.name)))
        .is_ok()
}

/// Whether the tensor-core attention on `tiles` is right on this GPU: the
/// check above on the picture models' device (set up for it where it is
/// not yet), for the vision network, which runs the same kernels
/// (`crate::attention`) on the same tiles.
pub(crate) fn tensor_core_attention_right(tiles: Tiles) -> bool {
    Gpu::shared().is_ok_and(|gpu| gpu.coop == Some(tiles) && attention_right(&gpu, tiles))
}

/// Why the pictures' attention runs on f32 multiply-adds although the GPU
/// has tensor cores (its check found the tensor-core one wrong, naming the
/// GPU and its driver); `None` where it was right or not checked yet.
pub fn attention_fault() -> Option<&'static str> {
    CHECKED.get()?.as_ref().err().map(String::as_str)
}

/// The verdict on a comparison (`compared`: the largest difference, against
/// the largest value) on the GPU `gpu` names: right within
/// [`ATTENTION_TOLERANCE`], else why not.
pub(super) fn verdict(compared: Result<f32, String>, gpu: &str) -> Result<(), String> {
    match compared {
        Ok(e) if e < ATTENTION_TOLERANCE => Ok(()),
        Ok(e) => Err(format!(
            "the tensor-core attention is off by {e:.3} (at most {ATTENTION_TOLERANCE} allowed) on {gpu}"
        )),
        Err(why) => Err(format!(
            "the tensor-core attention could not be checked on {gpu}: {why}"
        )),
    }
}

/// The GPU called `name`, with its driver as the adapter tells it.
fn described(name: &str) -> String {
    match &crate::chosen().adapter {
        Ok(adapter) => {
            let info = adapter.get_info();
            format!("{name}, driver {} {}", info.driver, info.driver_info)
        }
        Err(_) => name.to_owned(),
    }
}

/// The largest difference of `got` from `want`, against `want`'s largest
/// magnitude.
pub(super) fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    got.iter()
        .zip(want)
        .fold(0f32, |m, (g, w)| m.max((g - w).abs()))
        / scale
}

/// The attention on `tiles` against the one on f32 multiply-adds, on
/// `gpu`: [`worst`] of their outputs.
pub(super) fn compare(gpu: &Arc<Turned<Gpu>>, tiles: Tiles) -> Result<f32, String> {
    let loaded = Loaded {
        gpu: Arc::clone(gpu),
        matrices: Vec::new(),
        small: gpu.program.storage("jodel-gpu attention check", 4)?,
    };
    let values = inputs();
    let fast = attention(&loaded, Some(tiles), &values)?;
    let full = attention(&loaded, None, &values)?;
    if fast.iter().any(|v| !v.is_finite()) {
        return Ok(f32::INFINITY);
    }
    Ok(worst(&fast, &full))
}

/// The queries, keys and values: spread like the tests' (the scores wide),
/// the same every time.
fn inputs() -> Vec<f32> {
    let mut state = 0x9E37_79B9u32;
    (0..3 * HEADS * TOKENS * 128)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let v = (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
            // The queries and keys four times the values.
            if i < 2 * HEADS * TOKENS * 128 {
                4.0 * v
            } else {
                v
            }
        })
        .collect()
}

/// One attention over all keys of [`TOKENS`] tokens and [`HEADS`] heads
/// (`qkv` laid out `[q|k|v][head][token][128]`), its kernel on `coop`'s
/// tiles (on f32 multiply-adds without), on `loaded`'s device.
fn attention(loaded: &Loaded, coop: Option<Tiles>, qkv: &[f32]) -> Result<Vec<f32>, String> {
    let (n, per) = (TOKENS, HEADS * TOKENS * 128);
    let mut p = Plan::new(coop);
    let (input, output) = (p.slot(qkv.len()), p.slot(per));
    p.attention(
        (n, n, n),
        (HEADS, HEADS),
        (
            At::new(input, 0),
            At::new(input, per),
            At::new(input, 2 * per),
        ),
        (At::new(output, 0), HEADS * 128),
        false,
    );
    let mut made = Made::new(loaded, &p, per)?;
    let written = Input {
        buf: input,
        at: 0,
        values: qkv,
    };
    let read = Output {
        buf: output,
        first: 0,
        count: per,
    };
    made.run(loaded, &[written], read)
}

#[cfg(test)]
mod tests {
    use super::{attention_right, compare, verdict, ATTENTION_TOLERANCE};
    use crate::image::gpu::{Gpu, Loaded};
    use crate::image::plan::{At, Plan};
    use crate::image::Kernel;
    use crate::Precision;

    /// The kernels of an attention added to `p`.
    fn attention_kernels(mut p: Plan) -> Vec<Kernel> {
        let (s, out) = (p.slot(3 * 128 * 64), p.slot(128 * 64));
        p.attention(
            (64, 64, 64),
            (1, 1),
            (
                At::new(s, 0),
                At::new(s, 64 * 128),
                At::new(s, 2 * 64 * 128),
            ),
            (At::new(out, 0), 128),
            false,
        );
        p.ops.iter().map(|o| o.kernel).collect()
    }

    /// The check passes on this GPU, so its plans keep the tensor-core
    /// attention (where it has tensor cores; no GPU: passes).
    #[test]
    fn the_attention_check_passes_here() {
        if let Err(e) = &crate::chosen().adapter {
            eprintln!("no GPU for the picture kernels: {e}");
            return;
        }
        let gpu = Gpu::shared().expect("the picture kernels set up on the GPU");
        let Some(tiles) = gpu.coop else {
            eprintln!("no tensor cores: nothing to check");
            return;
        };
        let started = std::time::Instant::now();
        let e = compare(&gpu, tiles).expect("the check runs");
        eprintln!("the attention check: off by {e}, {:?}", started.elapsed());
        assert!(e < ATTENTION_TOLERANCE, "off by {e}");
        assert!(attention_right(&gpu, tiles));
        assert_eq!(super::attention_fault(), None);
        let loaded = Loaded {
            gpu: gpu.clone(),
            matrices: Vec::new(),
            small: gpu.program.storage("test", 4).unwrap(),
        };
        let kernels = attention_kernels(loaded.plan(Precision::Fast));
        assert!(
            kernels.iter().all(|&k| k == tiles.attention()),
            "{kernels:?}"
        );
    }

    /// A failed comparison (an injected one: noise, or no run) is a fault
    /// naming the GPU, and a plan checked so runs its attention on f32
    /// multiply-adds.
    #[test]
    fn a_failed_check_takes_the_f32_attention() {
        use crate::image::gpu::Tiles;
        let noise = verdict(Ok(0.9), "a GPU, driver 1");
        assert!(noise.as_ref().unwrap_err().contains("a GPU, driver 1"));
        assert!(verdict(Err("lost".into()), "a GPU").is_err());
        assert_eq!(verdict(Ok(1e-3), "a GPU"), Ok(()));
        for tiles in [Tiles::Sixteen, Tiles::Eight] {
            let kernels = attention_kernels(Plan::checked(Some(tiles), noise.is_ok()));
            assert!(
                kernels.iter().all(|&k| k == Kernel::Attention),
                "{kernels:?}"
            );
            let kernels = attention_kernels(Plan::checked(Some(tiles), true));
            assert!(
                kernels.iter().all(|&k| k == tiles.attention()),
                "{kernels:?}"
            );
        }
    }
}
