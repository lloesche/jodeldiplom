//! Karaoke mode's loading screen: while the story's scene showing cannot
//! be drawn from its Gaussians yet (the song just started or sought, the
//! mode just entered, the story or the scene's Gaussians not made yet,
//! their reading or their sending over to the GPU under way), the backdrop
//! shows the song's cover filling the window, calm and still
//! ([`super::ground::calm`]), the song's name and what it waits for over it
//! (Karaoke mode's card, [`crate::gui::screens::karaoke::mode`]). Once the
//! scene is drawn from its Gaussians it fades in over [`FADE_IN`], the
//! cover shown for at least [`LEAST`] all told. The song never waits for
//! it: the scenes follow the song's clock whatever shows.
//!
//! [`Loading`] is its state, stepped each frame by whether the scene is
//! ready; [`Waits`] says what for.

/// The least the loading screen shows, seconds, even where all is ready at
/// once: never a flash.
pub const LEAST: f32 = 1.0;
/// How long the scene takes to fade in over the cover, seconds.
pub const FADE_IN: f32 = 0.5;
/// How long the scene may not be ready while it shows before the loading
/// screen comes back, seconds: a frame or two of the GPU's word coming late
/// is not a wait (the backdrop shows the cover meanwhile all the same).
pub const GRACE: f32 = 0.2;

/// What the loading screen waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Waits {
    /// The song's story is not made yet.
    Story,
    /// The scene's Gaussians are not made yet (or none it can be drawn
    /// from).
    Made,
    /// The scene's Gaussians are being read.
    Read,
    /// The scene's Gaussians are being sent over to the GPU (or its passes
    /// made).
    Gpu,
    /// Nothing: the scene is ready, the cover shown its least.
    Nothing,
}

impl Waits {
    /// What the loading screen says it waits for.
    pub fn line(self) -> &'static str {
        match self {
            Waits::Story => "Making the song's story…",
            Waits::Made => "Making the scene…",
            Waits::Read => "Reading the scene…",
            Waits::Gpu => "Setting up the GPU…",
            Waits::Nothing => "Ready",
        }
    }
}

/// The loading screen's state: showing (for how long), the scene fading
/// in (how far), or gone (the scene live; for how long it has not been
/// ready, where it is not).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Loading {
    /// The cover shows, these seconds so far.
    Showing(f32),
    /// The scene fades in over it, these seconds so far.
    Fading(f32),
    /// The scene shows alone; not ready these seconds (0: ready).
    Live(f32),
}

impl Default for Loading {
    fn default() -> Loading {
        Loading::Showing(0.0)
    }
}

impl Loading {
    /// Shown again from its start (a story new to the backdrop).
    pub fn restart(&mut self) {
        *self = Loading::default();
    }

    /// `dt` seconds on, the scene `ready` or not: how much of the cover
    /// shows over it now (1 all of it, 0 none). The cover shows until the
    /// scene is ready and [`LEAST`] has passed, then fades out over
    /// [`FADE_IN`] (eased); a scene not ready while it fades, or longer than
    /// [`GRACE`] once live, brings it back whole.
    pub fn step(&mut self, ready: bool, dt: f32) -> f32 {
        let dt = dt.max(0.0);
        *self = match *self {
            Loading::Showing(shown) if ready && shown + dt >= LEAST => Loading::Fading(0.0),
            Loading::Showing(shown) => Loading::Showing(shown + dt),
            Loading::Fading(_) if !ready => Loading::Showing(0.0),
            Loading::Fading(t) if t + dt >= FADE_IN => Loading::Live(0.0),
            Loading::Fading(t) => Loading::Fading(t + dt),
            Loading::Live(_) if ready => Loading::Live(0.0),
            Loading::Live(late) if late + dt > GRACE => Loading::Showing(0.0),
            Loading::Live(late) => Loading::Live(late + dt),
        };
        self.cover()
    }

    /// How much of the cover shows over the scene (1 all, 0 none).
    pub fn cover(self) -> f32 {
        match self {
            Loading::Showing(_) => 1.0,
            Loading::Fading(t) => 1.0 - super::scenes::ease(t / FADE_IN),
            Loading::Live(_) => 0.0,
        }
    }

    /// Whether it moves by itself: frames must keep coming till it is
    /// gone.
    pub fn moving(self) -> bool {
        !matches!(self, Loading::Live(_))
    }
}

/// The loading screen in a frame: how much of it shows (1 whole, 0 gone)
/// and what it waits for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shown {
    /// How much of it shows.
    pub share: f32,
    /// What it waits for.
    pub waits: Waits,
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    /// Steps `n` frames of `dt`, the scene `ready`: the cover's share each.
    fn run(l: &mut Loading, ready: bool, n: usize) -> Vec<f32> {
        (0..n).map(|_| l.step(ready, DT)).collect()
    }

    /// Ready at once, the cover still shows whole for a second, then fades
    /// out over half a second, smoothly and never back up.
    #[test]
    fn the_cover_shows_a_second_at_the_least_then_fades_out() {
        let mut l = Loading::default();
        let whole = run(&mut l, true, 59);
        assert!(whole.iter().all(|&c| c == 1.0), "{whole:?}");
        let fading = run(&mut l, true, 40);
        assert!(fading.windows(2).all(|w| w[1] <= w[0]), "{fading:?}");
        assert!(fading.windows(2).all(|w| w[0] - w[1] < 0.1), "{fading:?}");
        // Fading from the second's end (a frame either way), over half a
        // second's frames.
        assert!(fading[..3].contains(&1.0) && fading[2] < 1.0, "{fading:?}");
        let between = fading.iter().filter(|&&c| c > 0.0 && c < 1.0).count();
        assert!((27..=31).contains(&between), "{between}: {fading:?}");
        assert_eq!(*fading.last().expect("frames"), 0.0);
        assert_eq!(l, Loading::Live(0.0));
        assert!(!l.moving());
    }

    /// Not ready, the cover shows as long as it takes; ready after 3 s, it
    /// fades out at once (its least long past).
    #[test]
    fn the_cover_waits_as_long_as_the_scene_does() {
        let mut l = Loading::default();
        assert!(run(&mut l, false, 180).iter().all(|&c| c == 1.0));
        assert!(l.moving());
        let next = l.step(true, DT);
        assert_eq!(next, 1.0);
        assert!(matches!(l, Loading::Fading(_)));
        assert!(run(&mut l, true, 32).last().is_some_and(|&c| c == 0.0));
    }

    /// A scene no longer ready (a seek into one whose Gaussians are not
    /// read) brings the cover back whole once [`GRACE`] has passed, and it
    /// shows its least again; a frame or two late is no wait.
    #[test]
    fn a_seek_into_a_scene_not_ready_brings_the_cover_back() {
        let mut l = Loading::Live(0.0);
        assert_eq!(run(&mut l, false, 2), [0.0, 0.0]);
        assert_eq!(l.step(true, DT), 0.0);
        let back = run(&mut l, false, 20);
        assert_eq!(*back.last().expect("frames"), 1.0);
        assert!(back.iter().take(11).all(|&c| c == 0.0), "{back:?}");
        // Shown whole a second again (a few frames of it before ready).
        let again = run(&mut l, true, 50);
        assert!(again.iter().all(|&c| c == 1.0));
        // Not ready while it fades in: whole again at once.
        let mut l = Loading::Fading(0.2);
        assert_eq!(l.step(false, DT), 1.0);
        assert_eq!(l, Loading::Showing(0.0));
    }

    /// A long frame (the window held up) counts as it is: the least is
    /// time shown, not frames.
    #[test]
    fn the_least_is_time_not_frames() {
        let mut l = Loading::default();
        assert_eq!(l.step(true, 0.5), 1.0);
        assert_eq!(l.step(true, 0.6), 1.0);
        assert!(matches!(l, Loading::Fading(_)));
        assert_eq!(l.step(true, 1.0), 0.0);
        assert_eq!(l, Loading::Live(0.0));
    }

    /// Every wait says what it waits for.
    #[test]
    fn every_wait_says_what_for() {
        for w in [Waits::Story, Waits::Made, Waits::Read, Waits::Gpu] {
            assert!(!w.line().is_empty());
        }
    }
}
