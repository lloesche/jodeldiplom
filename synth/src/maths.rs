//! The maths of what the synth renders and of the commands the player's
//! conductor sends it: exponentials, logarithms, powers and the circle's
//! functions, and the idioms built from them (a level in dB as a gain, a
//! fall of 60 dB as a pole, semitones as a ratio).
//!
//! Every one comes from the `libm` crate (Rust, the same on every
//! platform), not from the system's maths library, whose last bits differ
//! between Windows, Linux and macOS: the same notes become the same
//! commands, and the same commands the same samples, to the bit,
//! everywhere (the player's moments test pins both). This is the only
//! place that names `libm`; the primitives' own methods (`f32::exp` and
//! the like) are refused by clippy in this crate (`clippy.toml`) and by
//! `scripts/check-rules.sh` in the conductor.

/// e^`x`.
#[inline]
pub fn exp(x: f32) -> f32 {
    libm::expf(x)
}

/// 2^`x`.
#[inline]
pub fn exp2(x: f32) -> f32 {
    libm::exp2f(x)
}

/// 2^`x`, in f64.
#[inline]
pub fn exp2_f64(x: f64) -> f64 {
    libm::exp2(x)
}

/// `x`^`y`.
#[inline]
pub fn pow(x: f32, y: f32) -> f32 {
    libm::powf(x, y)
}

/// `x`^`y`, in f64.
#[inline]
pub fn pow_f64(x: f64, y: f64) -> f64 {
    libm::pow(x, y)
}

/// log2 of `x`, in f64.
#[inline]
pub fn log2_f64(x: f64) -> f64 {
    libm::log2(x)
}

/// log10 of `x`.
#[inline]
pub fn log10(x: f32) -> f32 {
    libm::log10f(x)
}

/// The sine of `x` (radians).
#[inline]
pub fn sin(x: f32) -> f32 {
    libm::sinf(x)
}

/// The sine of `x` (radians), in f64.
#[inline]
pub fn sin_f64(x: f64) -> f64 {
    libm::sin(x)
}

/// The cosine of `x` (radians).
#[inline]
pub fn cos(x: f32) -> f32 {
    libm::cosf(x)
}

/// The sine and the cosine of `x` (radians).
#[inline]
pub fn sin_cos(x: f32) -> (f32, f32) {
    libm::sincosf(x)
}

/// The tangent of `x` (radians).
#[inline]
pub fn tan(x: f32) -> f32 {
    libm::tanf(x)
}

/// The angle of (`x`, `y`) (radians, -pi to pi), as `y.atan2(x)`.
#[inline]
pub fn atan2(y: f32, x: f32) -> f32 {
    libm::atan2f(y, x)
}

/// The gain of a level of `db` dB: 10^(db / 20).
#[inline]
pub fn db_gain(db: f32) -> f32 {
    pow(10.0, db / 20.0)
}

/// The pole of a fall of 60 dB over `seconds` at `rate` samples a second:
/// what a level is multiplied by each sample to fall that far that fast
/// (ln 1000 = 6.907755).
#[inline]
pub fn fall_60db(seconds: f32, rate: f32) -> f32 {
    exp(-6.907_755 / (seconds * rate))
}

/// The frequency ratio of `st` semitones: 2^(st / 12).
#[inline]
pub fn semitones(st: f32) -> f32 {
    exp2(st / 12.0)
}
