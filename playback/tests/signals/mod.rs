//! The signals of the fixtures in `tests/fixtures`, one formula each for
//! the example that writes them (`examples/fixtures.rs`) and the tests
//! that recompute them (`tests/formats.rs`).

#![allow(dead_code, reason = "each test or example uses its own share")]

/// The format fixtures' rate.
pub const RATE: u32 = 44_100;
/// The lossless signal's length in frames.
pub const LOSSLESS_FRAMES: usize = 3_000;
/// The lossy signal's length in frames (not a multiple of any codec's
/// frame).
pub const LOSSY_FRAMES: usize = 20_000;
/// The PCM fixtures' length in frames (odd, so the last block is short).
pub const PCM_FRAMES: usize = 8_193;

/// The lossless signal, 24-bit integers: a triangle wave plus a small
/// hashed noise, the right channel a quarter period on, halved and
/// inverted.
pub fn lossless(i: usize, c: usize) -> i32 {
    let t = (i + 100 * c) % 400;
    let tri = if t < 200 { t } else { 400 - t } as i64 - 100;
    let hash = ((i * 7919 + c * 104_729) as u64).wrapping_mul(2_654_435_761) & 0xffff_ffff;
    let value = tri * 40_000 + (hash >> 24) as i64 - 128;
    (if c == 0 { value } else { -value.div_euclid(2) }) as i32
}

/// The lossy signal, in [-0.5, 0.5]: a chirp from 100 Hz to 2 kHz at half
/// scale (left), and the same chirp a quarter period later at quarter
/// scale (right).
pub fn lossy(i: usize, c: usize) -> f64 {
    let t = i as f64 / f64::from(RATE);
    let length = LOSSY_FRAMES as f64 / f64::from(RATE);
    let phase = 2.0 * std::f64::consts::PI * (100.0 * t + 1_900.0 * t * t / (2.0 * length));
    if c == 1 {
        0.25 * (phase + std::f64::consts::FRAC_PI_2).sin()
    } else {
        0.5 * phase.sin()
    }
}

/// The lossy signal as the 16-bit samples it is encoded from (rounded to
/// the nearest, ties to even).
pub fn lossy16(i: usize, c: usize) -> i16 {
    (32_767.0 * lossy(i, c)).round_ties_even() as i16
}

/// A PCM fixture's sample of `bits` bits (16 or 24): a sawtooth at half
/// scale, the right channel a third of a period on.
pub fn ramp(i: usize, c: usize, bits: u32) -> i32 {
    let span = 1i64 << (bits - 1);
    let step = if bits == 16 { 97 } else { 24_593 };
    (((i as i64 * step + c as i64 * span / 3) % span) - span / 2) as i32
}
