//! Figures of a burst fading out ([`Fade`]), as the burst's record carries
//! it to the GPU ([`super::Packed`]): a figure taken away while it shows
//! never pops out, it fades from where it is over [`FADE_OUT`].

/// How long a figure takes to fade out, seconds.
pub const FADE_OUT: f32 = 0.3;

/// When (seconds into its burst) each of at most [`Fade::SLOTS`] figures
/// of a burst starts fading out; every other figure never fades. Held in
/// one whole number, a half each: the figure's number past one in its top
/// five bits, the moment in its low eleven in steps of [`Fade::TICK`]
/// (rounded down: never later than asked), so the GPU and the processor
/// read the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fade(pub(super) u32);

impl Fade {
    /// How many figures of a burst can fade at once.
    pub const SLOTS: usize = 2;

    /// No figure fading.
    pub const NONE: Fade = Fade(0);

    /// The steps the moment is held in, seconds (eleven bits: up to
    /// [`Fade::LATEST`]).
    pub const TICK: f32 = 0.004;

    /// The latest moment a fade can start, seconds into its burst.
    pub const LATEST: f32 = 2047.0 * Fade::TICK;

    /// Figure `figure` fading from `from` seconds into its burst, besides
    /// those already: one already fading keeps its moment, and with every
    /// slot taken none gives way (one fading never shows again: the new
    /// one is left without, [`Fade::from`] none; a flight never has more
    /// that can fade, `crate::gui::fx::disco::FRONT_BALLS`).
    pub fn with(self, figure: u32, from: f32) -> Fade {
        debug_assert!(figure + 1 < 32, "figure {figure}");
        if self.from(figure).is_some() {
            return self;
        }
        let ticks = ((from.max(0.0) / Fade::TICK).floor() as u32).min(2047);
        let slot = (figure + 1) << 11 | ticks;
        match [self.0 & 0xFFFF, self.0 >> 16] {
            [0, high] => Fade(slot | high << 16),
            [low, 0] => Fade(low | slot << 16),
            _ => self,
        }
    }

    /// Two figures fading, each by its number and its moment in ticks.
    pub const fn ticks(of: [(u32, u16); Fade::SLOTS]) -> Fade {
        let a = (of[0].0 + 1) << 11 | (of[0].1 as u32 & 0x7FF);
        let b = (of[1].0 + 1) << 11 | (of[1].1 as u32 & 0x7FF);
        Fade(a | b << 16)
    }

    /// When figure `figure` starts fading out, if it does.
    pub fn from(self, figure: u32) -> Option<f32> {
        [self.0 & 0xFFFF, self.0 >> 16]
            .into_iter()
            .find(|h| h >> 11 == figure + 1)
            .map(|h| (h & 0x7FF) as f32 * Fade::TICK)
    }

    /// How much of figure `figure` shows `age` seconds into its burst: all
    /// of it but fading, from its moment on, to nothing over [`FADE_OUT`].
    pub fn of_figure(self, figure: u32, age: f32) -> f32 {
        self.from(figure)
            .map_or(1.0, |from| (1.0 - (age - from) / FADE_OUT).clamp(0.0, 1.0))
    }
}

/// [`Fade::of_figure`] in WGSL, for the particles' shader.
pub fn wgsl() -> String {
    format!(
        "
const FADE_OUT: f32 = {FADE_OUT:?};
const FADE_TICK: f32 = {:?};

// How much of figure `figure` shows `age` seconds into its burst, of a
// burst's figures fading `fades` (`Fade::of_figure`).
fn fade_of(fades: u32, figure: u32, age: f32) -> f32 {{
    for (var i = 0u; i < 2u; i++) {{
        let h = (fades >> (16u * i)) & 0xFFFFu;
        if (h >> 11u) == figure + 1u {{
            let start = f32(h & 0x7FFu) * FADE_TICK;
            return clamp(1.0 - (age - start) / FADE_OUT, 0.0, 1.0);
        }}
    }}
    return 1.0;
}}
",
        Fade::TICK
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A figure fades from its moment (never later than asked) to nothing
    /// over the fade's time; others never; two at once, each its own.
    #[test]
    fn a_figure_fades_from_its_moment_and_others_never() {
        let f = Fade::NONE.with(0, 3.0).with(2, 1.234);
        let from = f.from(0).unwrap();
        assert!(from <= 3.0 && 3.0 - from < Fade::TICK, "{from}");
        assert!(f.from(2).unwrap() <= 1.234);
        assert_eq!(f.from(1), None);
        assert_eq!(f.of_figure(1, 5.0), 1.0);
        assert_eq!(f.of_figure(0, from - 0.1), 1.0);
        assert!((f.of_figure(0, from + FADE_OUT / 2.0) - 0.5).abs() < 1e-4);
        assert_eq!(f.of_figure(0, from + FADE_OUT + 1e-3), 0.0);
        assert_eq!(f.with(0, 4.0), f, "one fading keeps its moment");
        assert_eq!(f.with(1, 0.5), f, "none gives way");
        let t = Fade::ticks([(0, 750), (2, 308)]);
        assert_eq!(t.from(0), Some(750.0 * Fade::TICK));
        assert_eq!(t.from(2), Some(308.0 * Fade::TICK));
    }
}
