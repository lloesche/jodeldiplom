//! A view of a stretch of a song's time, as the Transition tab's blocks
//! show one ([`TimeView`]): held where it was put, or following the
//! playhead (leading it, [`TimeView::leading`]); zoomed round a time
//! ([`zoomed_start`]), a time brought into it ([`TimeView::lead_to`]),
//! dragged by the pointer ([`Pan`], the drag of a view: [`PanOf`]), and
//! zoomed to fit the lyrics' words ([`fit_lyrics`], measuring them by
//! [`crate::core::lanes::words_left_out`]).
//!
//! A view's span is its owner's: the Transition tab's comes from its zoom
//! (bars of the track).

use jodel_lyrics::Word;

use crate::core::lanes::Block;

/// The share of the span shown before the playhead while a view leads it,
/// and before a time brought into view.
pub const LEAD: f64 = 1.0 / 3.0;

/// How long a right-click jump eases the view to its destination, in
/// milliseconds.
pub const EASE_MS: u64 = 300;

/// Where a view of a song's time is, and the drag of it under way.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TimeView {
    place: Place,
    pan: Option<Drag>,
    ease: Option<Ease>,
}

/// A smooth ease-out glide of the view from `from` towards its place,
/// started at `at` (milliseconds on the app's clock).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Ease {
    /// Where the view stood when the jump started (seconds).
    from: f64,
    /// When the jump started, in milliseconds.
    at: u64,
    /// Where a seek is headed while the engine has not reported it yet
    /// (seconds into the track); `None` once heard or when easing to a
    /// held place.
    pending: Option<f64>,
}

/// Cubic ease-out factor (0 to 1) for an ease started at `at` evaluated at
/// `now_ms`; `None` once [`EASE_MS`] has elapsed.
fn ease_progress(at: u64, now_ms: u64) -> Option<f64> {
    let p = now_ms.saturating_sub(at) as f64 / EASE_MS as f64;
    (p < 1.0).then(|| 1.0 - (1.0 - p).powi(3))
}

/// A drag of a view under way.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Drag {
    /// Moved by the pointer at its own scale ([`Pan`]).
    Panned(Pan),
    /// Placed by whoever drags it, step by step ([`TimeView::hold`]): its
    /// owner works out where each step puts it (Edit Mode's lanes, by
    /// their time map).
    Placed,
}

/// Where a view is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Place {
    /// Held with this many seconds at its left edge.
    Held(f64),
    /// Following the playhead.
    Following,
}

impl Default for Place {
    /// Following the playhead.
    fn default() -> Place {
        Place::Following
    }
}

impl TimeView {
    /// A view held with `start` at its left edge.
    pub fn held(start: f64) -> TimeView {
        TimeView {
            place: Place::Held(start),
            pan: None,
            ease: None,
        }
    }

    /// Whether it follows the playhead.
    pub fn is_following(&self) -> bool {
        self.place == Place::Following
    }

    /// Its left edge while it leads the playhead, `span` across: held,
    /// where it was put; following, the playhead [`LEAD`] of the way in.
    /// `None` following a playhead there is not.
    pub fn leading(&self, span: f64, playhead: Option<f64>) -> Option<f64> {
        match self.place {
            Place::Held(start) => Some(start),
            Place::Following => playhead.map(|p| p - LEAD * span),
        }
    }

    /// Like [`TimeView::leading`], with any active ease-out jump evaluated at
    /// `now_ms`. When easing to a following playhead, playback advancing
    /// during the animation is tracked seamlessly so the glide lands directly
    /// on the live playhead.
    pub fn leading_at(&self, span: f64, playhead: Option<f64>, now_ms: u64) -> Option<f64> {
        let target = match self.place {
            Place::Held(start) => Some(start),
            Place::Following => self
                .ease
                .and_then(|e| e.pending)
                .or(playhead)
                .map(|p| lead_start(p, span)),
        }?;
        let Some(u) = self.ease.and_then(|e| ease_progress(e.at, now_ms)) else {
            return Some(target);
        };
        let from = self.ease.unwrap().from;
        Some(from + u * (target - from))
    }

    /// The held focus time for a playhead-centred view (such as Edit Mode),
    /// with any active ease-out jump evaluated at `now_ms`: `Some(time)` while
    /// held or easing, `None` when following with no active ease.
    pub fn held_at(&self, playhead: f64, now_ms: u64) -> Option<f64> {
        if let Some(ease) = self.ease {
            if let Some(u) = ease_progress(ease.at, now_ms) {
                let target = match self.place {
                    Place::Held(start) => start,
                    Place::Following => ease.pending.unwrap_or(playhead),
                };
                return Some(ease.from + u * (target - ease.from));
            }
        }
        match self.place {
            Place::Held(start) => Some(start),
            Place::Following => None,
        }
    }

    /// Held with `start` at its left edge, cancelling any active ease.
    pub fn hold(&mut self, start: f64) {
        self.place = Place::Held(start);
        self.ease = None;
    }

    /// Following the playhead again, cancelling any active ease.
    pub fn follow(&mut self) {
        self.place = Place::Following;
        self.ease = None;
    }

    /// Following the playhead again, smoothly easing from `from` over
    /// [`EASE_MS`] starting at `at` (milliseconds) when `from` differs from
    /// the destination (given in `from`'s coordinates as `dest_edge`). `dest`
    /// is the seek target in song seconds while the engine has not reported it
    /// yet.
    pub fn ease_follow(&mut self, from: f64, dest_edge: f64, at: u64, dest: Option<f64>) {
        self.place = Place::Following;
        self.ease = (from.is_finite() && dest_edge.is_finite() && (dest_edge - from).abs() > 1e-6)
            .then_some(Ease {
                from,
                at,
                pending: dest.filter(|d| d.is_finite()),
            });
    }

    /// Held with `to` at its left edge, smoothly easing from `from` over
    /// [`EASE_MS`] starting at `at` (milliseconds).
    pub fn ease_hold(&mut self, from: f64, to: f64, at: u64) {
        self.place = Place::Held(to);
        self.ease = (from.is_finite() && (to - from).abs() > 1e-6).then_some(Ease {
            from,
            at,
            pending: None,
        });
    }

    /// Cancels any active ease without changing whether the view is held or
    /// following.
    pub fn cancel_ease(&mut self) {
        self.ease = None;
    }

    /// The engine reported that a seek to `seconds` completed: drop any
    /// matching pending seek target so an active ease tracks the live playhead
    /// from now on, while ignoring stale confirmations from an earlier rapid
    /// right-click.
    pub fn seeked(&mut self, seconds: f64) {
        if let Some(ease) = self.ease.as_mut() {
            if ease
                .pending
                .is_none_or(|dest| (seconds - dest).abs() <= 0.5)
            {
                ease.pending = None;
            }
        }
    }

    /// Forgets an ease once [`EASE_MS`] has elapsed at `now_ms`.
    pub fn tick(&mut self, now_ms: u64) {
        if self
            .ease
            .is_some_and(|e| now_ms.saturating_sub(e.at) >= EASE_MS)
        {
            self.ease = None;
        }
    }

    /// Whether an ease is still in progress at `now_ms`.
    pub fn is_easing(&self, now_ms: u64) -> bool {
        self.ease
            .is_some_and(|e| now_ms.saturating_sub(e.at) < EASE_MS)
    }

    /// When an active ease ends, in milliseconds, for the scheduler's wake-up.
    pub fn ease_due(&self) -> Option<u64> {
        self.ease.map(|e| e.at.saturating_add(EASE_MS))
    }

    /// Held with `time` [`LEAD`] of the way into a view `span` across.
    pub fn lead_to(&mut self, time: f64, span: f64) {
        self.hold(lead_start(time, span));
    }

    /// A drag of it starts, the pointer `at` across, its left edge `start`
    /// seconds, a unit across worth `per_unit` seconds ([`Pan`]); it is held
    /// once the pointer moves.
    pub fn start_pan(&mut self, at: f32, start: f64, per_unit: f64) {
        self.pan = Some(Drag::Panned(Pan {
            at,
            start,
            per_unit,
        }));
    }

    /// A drag of it starts that its owner places step by step
    /// ([`TimeView::hold`]); it ends as any drag does.
    pub fn start_drag(&mut self) {
        self.pan = Some(Drag::Placed);
    }

    /// The pointer dragging it is `at` across: held where that puts it.
    pub fn pan_to(&mut self, at: f32) {
        if let Some(Drag::Panned(pan)) = self.pan {
            self.hold(pan.start_at(at));
        }
    }

    /// Its drag ends.
    pub fn end_pan(&mut self) {
        self.pan = None;
    }

    /// Whether it is dragged.
    pub fn panning(&self) -> bool {
        self.pan.is_some()
    }
}

/// The left edge of a view `span` across with `time` [`LEAD`] of the way in
/// (not before the song).
pub fn lead_start(time: f64, span: f64) -> f64 {
    (time - LEAD * span).max(0.0)
}

/// The left edge of a view `span` across with `time` in its middle (not
/// before the song).
pub fn centred_start(time: f64, span: f64) -> f64 {
    (time - 0.5 * span).max(0.0)
}

/// The left edge of a view zoomed to `span` across from the one showing
/// `window` (from, to seconds), `at` (seconds) staying where it was across
/// it; `outside` of the way across where it was not in view.
pub fn zoomed_start((start, end): (f64, f64), span: f64, at: f64, outside: f64) -> f64 {
    let share = if end > start && (start..=end).contains(&at) {
        (at - start) / (end - start)
    } else {
        outside
    };
    (at - share * span).max(0.0)
}

/// A drag of a view with the secondary button.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pan {
    /// Where across the pointer was pressed, in the window's units.
    pub at: f32,
    /// The view's left edge then, in seconds.
    pub start: f64,
    /// Seconds a unit across is worth (negative: the view follows the
    /// pointer, as over the whole track; positive: the waveform does).
    pub per_unit: f64,
}

impl Pan {
    /// The view's left edge with the pointer `at` across: dragged right,
    /// the waveform goes right, to earlier times.
    pub fn start_at(&self, at: f32) -> f64 {
        let moved = f64::from(at) - f64::from(self.at);
        (self.start - moved * self.per_unit).max(0.0)
    }
}

/// Which view the secondary button drags: a Transition block's, by its
/// lanes or (`overview`) its whole track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanOf {
    /// The block.
    pub block: Block,
    /// Over the whole track.
    pub overview: bool,
}

/// Whether the view `of` is dragged.
pub fn panning(state: &crate::core::State, of: PanOf) -> bool {
    crate::core::transition::tab::block(state, of.block)
        .view
        .panning()
}

/// What the secondary button does to the view it drags.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PanInput {
    /// Pressed `at` across (in the window's units), over a part `width`
    /// wide: the drag starts.
    Start {
        /// Where.
        at: f32,
        /// The width of what it was pressed on.
        width: f32,
    },
    /// The pointer is `at` across.
    To(f32),
    /// Let go of.
    End,
}

/// What `z` zooms to: of `spans` (the seconds across a view `letters`
/// letters wide, the narrowest first), the widest at which `cut(per)` (how
/// many words a view at `per` letters a second does not show whole) is no
/// more than at `floor` letters a second (the words no zoom shows whole:
/// the Transition tab's lanes', [`crate::core::lanes::LYRICS_MOST_PER`]). Its index, and
/// whether one is; else the narrowest's, 0.
pub fn widest_fit(
    spans: &[f64],
    letters: u16,
    floor: f64,
    cut: &dyn Fn(f64) -> usize,
) -> (usize, bool) {
    let per = |span: f64| f64::from(letters) / span.max(1e-3);
    let least = cut(floor);
    let fits = |span: f64| cut(per(span)) <= least;
    match (0..spans.len()).rev().find(|&k| fits(spans[k])) {
        Some(k) => (k, true),
        None => (0, false),
    }
}

/// What the key that zooms a view to fit its lyrics is called, beside it.
pub const FIT_LYRICS: &str = "fit lyrics";

/// What `z` says without timed words to fit the zoom to.
pub const NOTHING_TO_FIT: &str = "No timed lyrics to fit the zoom to";

/// What `z` says once it has zoomed `what` (`the playing track`) to show
/// `shown` (`16 bars`): fitted to its lyrics, or (`fits` false) in all
/// the way with words still too tight.
pub fn fit_said(what: &str, shown: &str, fits: bool) -> String {
    if fits {
        format!("Zoomed {what} to fit its lyrics: {shown}")
    } else {
        format!("Zoomed {what} in all the way ({shown}); some words still do not fit")
    }
}

/// What a view's `z` fits its lyrics over ([`fit_lyrics`]).
pub struct LyricsFit<'a> {
    /// What the view shows, as said (`the song`, `the playing track`).
    pub what: &'a str,
    /// The lyrics' words fitted ([`crate::core::lanes::fitted_words`]).
    pub words: &'a [&'a Word],
    /// The letters across the view (0: not measured yet).
    pub letters: u16,
    /// The spans it shows, the narrowest first.
    pub spans: &'a [f64],
    /// The letters a second the words no span shows whole are counted at.
    pub floor: f64,
    /// How many of the words a view at so many letters a second does not
    /// show whole.
    pub cut: &'a dyn Fn(&[&Word], f64) -> usize,
    /// How a span (its index) is said: `16 bars`, `4.2 s`.
    pub shown: &'a dyn Fn(usize) -> String,
}

/// What `z` comes to ([`fit_lyrics`]).
#[derive(Clone, Debug, PartialEq)]
pub enum Fitted {
    /// No timed words to fit to.
    Nothing,
    /// The span to zoom to (its index), and what is said of it.
    Zoom {
        /// The span's index.
        index: usize,
        /// What is said.
        said: String,
    },
}

impl Fitted {
    /// What is said of it.
    pub fn said(&self) -> &str {
        match self {
            Fitted::Nothing => NOTHING_TO_FIT,
            Fitted::Zoom { said, .. } => said,
        }
    }
}

/// `z` on a view: the widest of its spans at which its lyrics' words show
/// whole but those no span shows so ([`widest_fit`]), and what is said of
/// it ([`fit_said`]). `None` while the view is not measured.
pub fn fit_lyrics(fit: &LyricsFit) -> Option<Fitted> {
    if fit.letters == 0 {
        return None;
    }
    if fit.words.is_empty() {
        return Some(Fitted::Nothing);
    }
    let cut = |per| (fit.cut)(fit.words, per);
    let (index, fits) = widest_fit(fit.spans, fit.letters, fit.floor, &cut);
    let said = fit_said(fit.what, &(fit.shown)(index), fits);
    Some(Fitted::Zoom { index, said })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Held, a view stays; leading, the playhead a third in; following
    /// again, held where it was put.
    #[test]
    fn a_view_is_held_or_leads_the_playhead() {
        let held = TimeView::held(12.0);
        assert_eq!(held.leading(9.0, Some(40.0)), Some(12.0));
        let leading = TimeView::default();
        assert!(leading.is_following());
        assert_eq!(leading.leading(9.0, Some(40.0)), Some(37.0));
        assert_eq!(leading.leading(9.0, None), None);
        let mut v = TimeView::default();
        v.lead_to(30.0, 9.0);
        assert_eq!(v, TimeView::held(27.0));
        v.follow();
        assert!(v.is_following());
        v.pan_to(0.0);
        assert_eq!(v.leading(9.0, None), None);
        v.lead_to(1.0, 9.0);
        assert_eq!(v, TimeView::held(0.0));
        assert_eq!(centred_start(10.0, 4.0), 8.0);
        assert_eq!(centred_start(1.0, 4.0), 0.0);
    }

    /// Zoomed, the time under the pointer stays where it was across the
    /// view; one out of view comes in where asked.
    #[test]
    fn a_zoom_keeps_the_time_where_it_was_across() {
        assert_eq!(zoomed_start((10.0, 20.0), 5.0, 12.5, LEAD), 11.25);
        assert_eq!(zoomed_start((10.0, 20.0), 6.0, 40.0, 0.5), 37.0);
        assert_eq!(zoomed_start((10.0, 20.0), 400.0, 11.0, 0.5), 0.0);
    }

    /// A drag moves the view the other way, in proportion, never before 0,
    /// holding it; let go of, the pointer moves it no more.
    #[test]
    fn a_drag_moves_the_view_with_the_pointer() {
        let pan = Pan {
            at: 100.0,
            start: 10.0,
            per_unit: 0.1,
        };
        assert_eq!(pan.start_at(80.0), 12.0);
        assert_eq!(pan.start_at(300.0), 0.0);
        let mut v = TimeView::default();
        v.start_pan(100.0, 10.0, 0.1);
        assert!(v.panning() && v.is_following());
        v.pan_to(80.0);
        assert_eq!(v.leading(5.0, Some(50.0)), Some(12.0));
        v.end_pan();
        v.pan_to(0.0);
        assert!(!v.panning());
        assert_eq!(v.leading(5.0, Some(50.0)), Some(12.0));
        // A drag its owner places: the pointer alone moves it not.
        let mut v = TimeView::default();
        v.start_drag();
        assert!(v.panning());
        v.pan_to(80.0);
        assert!(v.is_following());
        v.hold(3.0);
        v.end_pan();
        assert!(!v.panning() && v == TimeView::held(3.0));
    }

    /// The widest span that cuts no more words than the floor does.
    #[test]
    fn the_fit_is_the_widest_span_that_cuts_no_more_than_the_floor() {
        let spans = [1.0, 2.0, 4.0, 8.0];
        // A word cut at under 10 letters a second; 20 letters across.
        let cut = |per: f64| usize::from(per < 10.0);
        assert_eq!(widest_fit(&spans, 20, 20.0, &cut), (1, true));
        assert_eq!(widest_fit(&spans, 20, 4.0, &cut), (3, true));
        let never = |_: f64| 1;
        assert_eq!(widest_fit(&spans, 20, 20.0, &never), (3, true));
        let worse = |per: f64| usize::from(per < 100.0) * 2;
        assert_eq!(widest_fit(&spans, 20, 400.0, &worse), (0, false));
    }

    /// `z`: nothing before the view is measured, said so without words,
    /// else the widest span that fits, said.
    #[test]
    fn z_fits_a_view_and_says_so() {
        let mut word = Word::new("hello");
        (word.start, word.end) = (Some(1.0), Some(1.5));
        let words = [&word];
        // A word cut where fewer than its letters a second show.
        let cut = |words: &[&Word], per: f64| {
            (words.iter())
                .filter(|w| (w.end.unwrap() - w.start.unwrap()) * per < w.text.len() as f64)
                .count()
        };
        let shown = |k: usize| format!("span {k}");
        let fit = LyricsFit {
            what: "the song",
            words: &words,
            letters: 20,
            spans: &[1.0, 2.0, 4.0],
            floor: 20.0,
            cut: &cut,
            shown: &shown,
        };
        // 5 letters in 0.5 s: 10 letters a second, 20 across: 2 s.
        let fitted = fit_lyrics(&fit).unwrap();
        assert_eq!(
            fitted,
            Fitted::Zoom {
                index: 1,
                said: fit_said("the song", "span 1", true)
            }
        );
        assert!(fit_lyrics(&LyricsFit { letters: 0, ..fit }).is_none());
        let none = LyricsFit { words: &[], ..fit };
        assert_eq!(fit_lyrics(&none).unwrap().said(), NOTHING_TO_FIT);
    }

    /// A right-click jump eases smoothly over [`EASE_MS`] with cubic ease-out,
    /// tracks a moving playhead seamlessly to zero-jump completion, retargets
    /// from the current animated position, and cancels cleanly.
    #[test]
    fn ease_follow_and_hold_interpolate_retarget_and_cancel() {
        let mut v = TimeView::default();
        v.ease_follow(10.0, 20.0, 1000, Some(20.0));
        assert!(v.is_following());
        assert!(v.is_easing(1000));
        assert_eq!(v.ease_due(), Some(1000 + EASE_MS));
        // Before the engine reports the seek, a stale playhead does not pull
        // the animation backwards.
        assert!((v.held_at(10.0, 1000).unwrap() - 10.0).abs() < 1e-9);
        assert!((v.held_at(10.0, 1150).unwrap() - 18.75).abs() < 1e-9);
        // A stale seek confirmation from an unrelated target does not drop
        // the pending destination.
        v.seeked(10.0);
        assert!((v.held_at(10.0, 1150).unwrap() - 18.75).abs() < 1e-9);
        // Once the engine confirms the seek, playback advancing is tracked so
        // the animation lands directly on the moving playhead.
        v.seeked(20.0);
        let mid = v.held_at(20.15, 1150).unwrap();
        let expected_mid = 10.0 + 0.875 * (20.15 - 10.0);
        assert!((mid - expected_mid).abs() < 1e-9, "{mid} vs {expected_mid}");
        assert!(!v.is_easing(1300));
        assert_eq!(v.held_at(20.3, 1300), None);
        v.tick(1300);
        assert_eq!(v.ease_due(), None);

        // Short jumps (<= 0.5 s) also ignore a stale pre-seek playhead until confirmed.
        v.ease_follow(10.0, 10.3, 1500, Some(10.3));
        assert!((v.held_at(10.0, 1650).unwrap() - (10.0 + 0.875 * 0.3)).abs() < 1e-9);

        // Retargeting mid-ease starts from the current animated position.
        v.ease_follow(10.0, 20.0, 2000, Some(20.0));
        let cur = v.held_at(20.0, 2150).unwrap();
        assert!((cur - 18.75).abs() < 1e-9);
        v.ease_follow(cur, 30.0, 2150, Some(30.0));
        assert!((v.held_at(30.0, 2150).unwrap() - 18.75).abs() < 1e-9);
        let retarget_mid = v.held_at(30.0, 2300).unwrap();
        assert!((retarget_mid - (18.75 + 0.875 * 11.25)).abs() < 1e-9);

        // Zero-distance follow does not start an ease.
        v.ease_follow(30.0, 30.0, 2500, Some(30.0));
        assert!(!v.is_easing(2500));

        // Held ease: interpolates, clamps nothing past target, and cancels on
        // hold/follow/cancel_ease.
        v.ease_hold(5.0, 25.0, 3000);
        assert!(!v.is_following());
        assert!((v.leading_at(10.0, None, 3150).unwrap() - 22.5).abs() < 1e-9);
        v.cancel_ease();
        assert!(!v.is_easing(3150));
        assert_eq!(v.leading_at(10.0, None, 3150), Some(25.0));

        // Clamping near the start of a track when span > 0: eases smoothly to 0.
        v.ease_follow(20.0, lead_start(2.0, 30.0), 4000, Some(2.0));
        let near_start = v.leading_at(30.0, Some(2.0), 4150).unwrap();
        assert!((near_start - (20.0 + 0.875 * (0.0 - 20.0))).abs() < 1e-9);
        assert_eq!(v.leading_at(30.0, Some(2.0), 4300), Some(0.0));
    }
}
