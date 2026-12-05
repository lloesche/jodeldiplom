//! The shine's numbers on the processor and the shared shader helpers:
//! where along the meter each tier's mark is ([`MARKS`]) and where a
//! shine shows ([`position`]), how the meter's fill springs
//! ([`meter_fill`]: the stage works it out each frame for the clay it
//! presses into the meter's groove, `crate::gui::stage::meter`), how a
//! shout pops and fades ([`label_pop`], the text's pop in the stage's
//! shader), and the value noise the effects share ([`lattice`],
//! [`vnoise`]). The shader's halves ([`wgsl`]) are held to these on the
//! GPU (`crate::gui::shader_check`).

use crate::core::shine::Tier;
use crate::gui::sparks::noise;
use jodel_looks::math::sat;

/// Where along the meter each tier's mark is, Good first: evenly,
/// whatever the shine each takes, the top's at its end and the stretch
/// below the first two steps long.
pub const MARKS: [f32; Tier::COUNT] = {
    let mut marks = [0.0; Tier::COUNT];
    let mut i = 0;
    while i < Tier::COUNT {
        marks[i] = (i + 2) as f32 / (Tier::COUNT + 1) as f32;
        i += 1;
    }
    marks
};

/// Each tier's bar as a share of the top's ([`Tier::bar`]), Good first.
fn bars() -> [f32; Tier::COUNT] {
    Tier::ALL.map(|t| (t.bar() / Tier::TOP.bar()) as f32)
}

/// Where along the meter a shine of `of_top` (its share of its bar for
/// the top tier) shows: through the tiers' marks ([`MARKS`]) at their bars
/// (a share of the top's, [`bars`]), linear between, full at the top.
pub fn position(of_top: f32) -> f32 {
    let mut from = (0.0, 0.0);
    for (b, m) in bars().into_iter().zip(MARKS) {
        if of_top <= b {
            return from.1 + (m - from.1) * sat((of_top - from.0) / (b - from.0));
        }
        from = (b, m);
    }
    1.0
}

/// The meter's fill at `time`, springing from `from` to `to` since
/// `since`: over it a little, back, settled.
pub fn meter_fill(from: f32, to: f32, since: f32, time: f32) -> f32 {
    let t = (time - since).max(0.0);
    to + (from - to) * (-5.0 * t).exp() * (11.0 * t).cos()
}

/// A tier's shout (any text popping) `age` seconds after its
/// phrase was decided, showing `life` seconds: how much larger it is
/// (popping out and back) and how much of it shows (fading out over its
/// last [`LABEL_FADE`]); none before or after.
pub fn label_pop(age: f32, life: f32) -> (f32, f32) {
    if age < 0.0 || age >= life {
        return (1.0, 0.0);
    }
    (
        1.0 + 0.6 * (-age * 9.0).exp() * (age * 18.0).cos(),
        1.0 - sat((age - (life - LABEL_FADE)) / LABEL_FADE),
    )
}

/// How long a tier's name fades out, in seconds.
const LABEL_FADE: f32 = 0.4;

/// A number that looks random for the lattice point `i`, `j` (whole
/// numbers), 0 to 1: the shaders' `lattice`, which the effects share.
pub(crate) fn lattice(i: f32, j: f32) -> f32 {
    let (i, j) = (i as i32 as u32, j as i32 as u32);
    noise(i.wrapping_mul(73_856_093) ^ j.wrapping_mul(19_349_663))
}

/// A smooth number that looks random over the plane, 0 to 1: value noise
/// on a lattice of [`noise`] (the shaders' `vnoise`, which the flames and
/// the paper share).
pub(crate) fn vnoise(x: f32, y: f32) -> f32 {
    let (ix, iy) = (x.floor(), y.floor());
    let (fx, fy) = (x - ix, y - iy);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let at = lattice;
    let top = at(ix, iy) + (at(ix + 1.0, iy) - at(ix, iy)) * sx;
    let bottom = at(ix, iy + 1.0) + (at(ix + 1.0, iy + 1.0) - at(ix, iy + 1.0)) * sx;
    top + (bottom - top) * sy
}

/// [`label_pop`], [`lattice`] and [`vnoise`] in WGSL, for the stage's
/// shader.
pub fn wgsl() -> String {
    format!("const LABEL_FADE: f32 = {LABEL_FADE:?};\n{SHADER}")
}

const SHADER: &str = r"
fn label_pop(age: f32, life: f32) -> vec2<f32> {
    if age < 0.0 || age >= life {
        return vec2<f32>(1.0, 0.0);
    }
    return vec2<f32>(
        1.0 + 0.6 * exp(-age * 9.0) * cos(age * 18.0),
        1.0 - clamp((age - (life - LABEL_FADE)) / LABEL_FADE, 0.0, 1.0),
    );
}

fn lattice(i: f32, j: f32) -> f32 {
    let a = bitcast<u32>(i32(i)) * 73856093u;
    let b = bitcast<u32>(i32(j)) * 19349663u;
    var x = ((a ^ b) * 0x9E3779B9u) ^ 0x85EBCA6Bu;
    x = x ^ (x >> 15u);
    x = x * 0x2C1B3C6Du;
    x = x ^ (x >> 12u);
    x = x * 0x297A2D39u;
    x = x ^ (x >> 15u);
    return f32(x >> 8u) / 16777216.0;
}

fn vnoise(x: f32, y: f32) -> f32 {
    let ix = floor(x);
    let iy = floor(y);
    let fx = x - ix;
    let fy = y - iy;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let top = lattice(ix, iy) + (lattice(ix + 1.0, iy) - lattice(ix, iy)) * sx;
    let bottom = lattice(ix, iy + 1.0) + (lattice(ix + 1.0, iy + 1.0) - lattice(ix, iy + 1.0)) * sx;
    return top + (bottom - top) * sy;
}
";
