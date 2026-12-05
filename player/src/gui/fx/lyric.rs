//! What the lyric treatments' references share (the lyrics on fire,
//! frosted: [`super::lyric_fire`], [`super::lyric_frost`]): the quad of a
//! line they are drawn over, a sample's layout and the samples, and a
//! treatment's colour premultiplied; for tests, where the letters stand in
//! the quad and one pixel run through any treatment's reference.

/// The quad of the line the treatments' references are drawn over.
pub(crate) const QUAD: [f32; 4] = [800.0, 1300.0, 2200.0, 1440.0];

/// One sample of a treatment's reference, as its reference reads it: its
/// letter's colour and coverage, where (a pixel of [`QUAD`]), when and how
/// strong, and its look; a treatment that reads the theme's fire takes
/// the fire's colours after it.
fn sample(
    col: [f32; 4],
    (x, y): (f32, f32),
    (time, strength): (f32, f32),
    look: [f32; 4],
) -> [[f32; 4]; 3] {
    [col, [x, y, time, strength], look]
}

/// Pixels over a line's quad (and just past its ends), its letters'
/// colours and coverage, strengths, times and looks: a treatment's
/// reference's samples ([`sample`]).
pub(super) fn samples() -> Vec<[f32; 4]> {
    let bx = QUAD;
    (0..3000)
        .flat_map(|k| {
            let f = k as f32;
            let fr = |m: f32| jodel_looks::math::fract(f * m);
            let x = bx[0] - 10.0 + fr(0.613) * (bx[2] - bx[0] + 20.0);
            let y = bx[1] + fr(0.377) * (bx[3] - bx[1]);
            let strength = [0.0, 0.3, 0.6, 1.0][k % 4];
            sample(
                [fr(0.11), fr(0.23), fr(0.31), [0.0, 0.4, 1.0][k % 3]],
                (x, y),
                (fr(0.291) * 30.0, strength),
                [fr(0.733), fr(0.417) * 2.0, 0.0, 0.0],
            )
        })
        .collect()
}

/// A treatment's colour and coverage, premultiplied: a colour where
/// nothing covers (as little as a GPU flushes to none) is no colour.
pub(super) fn premultiplied(c: [f32; 4]) -> [f32; 4] {
    [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]]
}

/// Where the letters stand in [`QUAD`]: their capitals' tops and their
/// feet (pixels down), as the stage lays a line out in its quad.
#[cfg(test)]
pub(crate) fn letters_in_quad() -> (f32, f32) {
    use super::helpers::{CAPS, FEET};
    let high = QUAD[3] - QUAD[1];
    (QUAD[1] + high * CAPS, QUAD[1] + high * FEET)
}

/// What the lyric treatment `fx` makes of a letter of colour `col`
/// (straight sRGB) fully covering pixel `px` of [`QUAD`] at `time`, as
/// strong as `strength`, in `theme`: through its reference
/// ([`super::Spec::reference`]), one [`sample`] (with the theme's fire,
/// for those that read it). Its colour (straight) and coverage.
#[cfg(test)]
pub(crate) fn treated(
    fx: super::Fx,
    col: [f32; 3],
    px: (f32, f32),
    when: (f32, f32),
    theme: &crate::theme::Theme,
) -> [f32; 4] {
    let r = fx.spec().reference.expect("a treatment's reference");
    let mut ins = sample([col[0], col[1], col[2], 1.0], px, when, fx.spec().params).to_vec();
    ins.extend(theme.fire.uniform());
    ins.truncate(r.ins);
    let o = (r.cpu)(&ins)[0];
    let k = o[3].max(1e-6);
    [o[0] / k, o[1] / k, o[2] / k, o[3]]
}
