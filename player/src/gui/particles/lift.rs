//! How far figures of a burst are drawn back up out of a word's way
//! ([`Lift`]), as the burst's record carries it to the GPU
//! ([`super::Packed`]).

/// How far each of at most [`Lift::SLOTS`] figures of a burst is drawn
/// back up out of a word's way, 0 (not at all) to 1 (all the way: where it
/// came down from), where its motion can be lifted
/// ([`super::Motion::lifts`]); every other figure not at all. Each held in
/// a whole number, the figure's number past one in its high half and the
/// lift in steps of 1/65535 in its low half (rounded up: never less than
/// asked), so the GPU and the processor read the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lift(pub(super) [u32; Lift::SLOTS]);

impl Lift {
    /// How many figures of a burst can be lifted at once: as many as may be
    /// in front of the stage ([`crate::gui::fx::flight::FRONT_MOST`]).
    pub const SLOTS: usize = 2;

    /// No figure lifted.
    pub const NONE: Lift = Lift([0; Lift::SLOTS]);

    /// Figures `of` (their numbers and how far each is lifted) lifted: at
    /// most [`Lift::SLOTS`] of them.
    pub fn of(of: impl IntoIterator<Item = (u32, f32)>) -> Lift {
        let mut lift = Lift::NONE;
        let mut of = of.into_iter();
        for (slot, (figure, by)) in lift.0.iter_mut().zip(of.by_ref()) {
            let steps = (by.clamp(0.0, 1.0) * 65535.0).ceil() as u32;
            *slot = (figure + 1) << 16 | steps;
        }
        debug_assert!(of.next().is_none(), "more figures lifted than slots");
        lift
    }

    /// Two figures lifted, each by its number and its lift in steps (of
    /// 65535 all the way).
    pub const fn steps(of: [(u32, u16); Lift::SLOTS]) -> Lift {
        Lift([
            (of[0].0 + 1) << 16 | of[0].1 as u32,
            (of[1].0 + 1) << 16 | of[1].1 as u32,
        ])
    }

    /// How far figure `figure` is lifted.
    pub fn of_figure(self, figure: u32) -> f32 {
        (self.0.iter())
            .find(|&&l| l >> 16 == figure + 1)
            .map_or(0.0, |&l| (l & 0xFFFF) as f32 / 65535.0)
    }
}
