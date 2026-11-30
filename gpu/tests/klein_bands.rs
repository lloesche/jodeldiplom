//! FLUX.2 [klein] 4B's picture in its least memory against its picture
//! whole, on the model itself: a drawer given a tight room
//! (`Drawer::within`: the transformer's queries, keys and values a chunk
//! of rows at a time, the decoder's last two stages in bands) makes the
//! same values, bit for bit, as one given none, at 1344 × 768.

use std::path::PathBuf;
use std::time::Instant;

use jodel_gpu::image::{noise, Drawer, Part, TextEncoder};
use jodel_gpu::Precision;

const SIZE: (usize, usize) = (1344, 768);
const GIB: f64 = (1u64 << 30) as f64;

/// `JODEL_KLEIN` names the folder of the three repositories
/// (`Qwen__Qwen3-4B-FP8`, `black-forest-labs__FLUX.2-klein-4b-fp8`,
/// `black-forest-labs__FLUX.2-klein-4B`, as `examples/klein.rs` takes
/// them); skipped where it is not set. Unverified on Apple's GPUs: a
/// Mac's room holds the whole plan, so it never bands there.
#[test]
#[ignore = "runs the picture model: JODEL_KLEIN"]
fn a_picture_in_bands_is_the_picture_whole_bit_for_bit() {
    let Some(models) = std::env::var_os("JODEL_KLEIN").map(PathBuf::from) else {
        eprintln!("skipped: JODEL_KLEIN names the picture model's folder");
        return;
    };
    let embeds = {
        let mut encoder =
            TextEncoder::load(&models.join("Qwen__Qwen3-4B-FP8"), Precision::Fast).unwrap();
        let prompt = "A lighthouse on a rocky coast at dusk, felt and clay";
        encoder.encode(prompt).unwrap().0
    };
    let transformer = models.join("black-forest-labs__FLUX.2-klein-4b-fp8");
    let vae = models.join("black-forest-labs__FLUX.2-klein-4B");
    let mut drawer = Drawer::load(&transformer, &vae, None, Precision::Fast).unwrap();
    let start = noise(7, 128 * (SIZE.0 / 16) * (SIZE.1 / 16));
    let picture = |drawer: &mut Drawer| {
        let t = Instant::now();
        let values = drawer.run(Part::Picture, &embeds, &start, SIZE).unwrap();
        let took = t.elapsed().as_secs_f64();
        let held = drawer.held();
        let peak = drawer.reserved().unwrap_or(0) as f64 / GIB;
        (values, took, held, peak)
    };
    // Each once to make its plan, then timed.
    picture(&mut drawer);
    let (whole, whole_took, whole_held, whole_peak) = picture(&mut drawer);
    let tight = (4.5 * GIB) as u64;
    let mut drawer = drawer.within(Some(tight));
    picture(&mut drawer);
    let (banded, banded_took, banded_held, banded_peak) = picture(&mut drawer);
    eprintln!(
        "whole: {whole_took:.2} s, {:.3} GiB working, the allocator {whole_peak:.2} GiB; \
         in bands: {banded_took:.2} s, {:.3} GiB working, the allocator {banded_peak:.2} GiB",
        whole_held.working as f64 / GIB,
        banded_held.working as f64 / GIB
    );
    assert!(banded_held.working < whole_held.working / 3);
    let differ = (whole.iter().zip(&banded))
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(differ, 0, "{differ} of {} values differ", whole.len());
}
