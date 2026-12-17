//! Edit Mode's ruler: where in the song its lanes are, as bar numbers (from
//! the song's rhythm analysis) and times along the waveform, in Edit Mode
//! and in Inspect alike, and the playhead's time and bar in its band.
//!
//! Which marks are labelled is chosen here ([`lay`]), a pure function of
//! where each moment lies across (Edit Mode's time map, any zoom, either
//! way across, faster through a dense passage) and how wide a label is: the
//! finest step whose labels all keep apart, so labels never overlap or run
//! past the lane's ends at any zoom or width. Every 1, 2, 4, 8 … bars are
//! numbered; times every tenth of a second up to every ten minutes, on the
//! same line (a time that would meet a bar's number keeps its tick only).
//! The
//! window draws what it gives ([`crate::gui::screens::karaoke::edit::ruler`]).
//!
//! A song without bars (the tempo off, not analysed yet, or no downbeat
//! found) shows times only: no bar is ever made up.

use crate::core::State;

/// Bars between numbered bars, finest first.
const BAR_STEPS: [usize; 9] = [1, 2, 4, 8, 16, 32, 64, 128, 256];

/// Seconds between labelled times, finest first.
const TIME_STEPS: [f64; 13] = [
    0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0,
];

/// Seconds between small ticks finer than any labelled time, finest first.
const FINE_TICKS: [f64; 3] = [0.01, 0.02, 0.05];

/// The least room between two small ticks between labelled times, in the
/// lane's units: closer, they are left out.
pub const LEAST_TICK_GAP: f32 = 10.0;

/// A mark on the ruler: where it is in the song and across, and what it
/// says (none: a small tick between labelled ones).
#[derive(Clone, Debug, PartialEq)]
pub struct Mark {
    /// Seconds into the song.
    pub time: f64,
    /// Across, in the lane's units.
    pub x: f32,
    /// What it says.
    pub label: Option<String>,
}

/// The ruler over a lane: its bars and its times, on one line (no label of
/// either meets another).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ruler {
    /// The numbered bars (a bar's number: its place among the song's bars,
    /// from 1).
    pub bars: Vec<Mark>,
    /// The labelled times and the small ticks between them.
    pub times: Vec<Mark>,
}

/// What a ruler is laid over.
pub struct Lane<'a> {
    /// Where it runs across, left and right, in its units.
    pub across: (f32, f32),
    /// The song's length, in seconds: nothing past it, nor before 0.
    pub length: f64,
    /// When each bar starts, ascending (none: times only).
    pub bars: Option<&'a [f64]>,
    /// Where `time` lies across (later to the right, or to the left on a
    /// right-to-left song's lane; faster through a dense passage).
    pub x: &'a dyn Fn(f64) -> f32,
    /// The time at `x` across: the inverse of [`Lane::x`].
    pub time: &'a dyn Fn(f32) -> f64,
    /// How wide a label is, in the lane's units, by its text.
    pub width: &'a dyn Fn(&str) -> f32,
    /// The least room between one label's end and the next one's start.
    pub air: f32,
}

impl Lane<'_> {
    /// The times shown, earliest first, within the song.
    fn span(&self) -> (f64, f64) {
        let (a, b) = ((self.time)(self.across.0), (self.time)(self.across.1));
        let (a, b) = (a.min(b), a.max(b));
        (a.max(0.0), b.min(self.length))
    }

    /// `(time, label)` laid where it is across, where its label fits whole
    /// on the lane (from its mark rightwards).
    fn placed(&self, time: f64, label: String) -> Option<(f32, f32, Mark)> {
        let x = (self.x)(time);
        let w = (self.width)(&label);
        let (left, right) = self.across;
        (x.is_finite() && x >= left && x + w <= right).then(|| {
            let mark = Mark {
                time,
                x,
                label: Some(label),
            };
            (x, x + w, mark)
        })
    }

    /// The marks `wanted` gives, laid, where every one fits whole and none
    /// comes within `air` of the next across; none where any does
    /// (or `wanted` gives too many to be worth trying).
    fn apart(&self, wanted: impl Iterator<Item = (f64, String)>, air: f32) -> Option<Vec<Mark>> {
        let mut laid: Vec<(f32, f32, Mark)> = Vec::new();
        for (time, label) in wanted {
            if laid.len() > MOST_LABELS {
                return None;
            }
            laid.extend(self.placed(time, label));
        }
        laid.sort_by(|a, b| a.0.total_cmp(&b.0));
        let keeps_apart = laid.windows(2).all(|p| p[1].0 >= p[0].1 + air);
        keeps_apart.then(|| laid.into_iter().map(|(_, _, m)| m).collect())
    }
}

/// The most labels a ruler tries at one step: past it, the step is too
/// fine for any lane.
const MOST_LABELS: usize = 2000;

/// The ruler over `lane`: its times labelled every tenth of a second up to
/// every ten minutes, at the finest step whose labels keep apart
/// ([`Lane::apart`]); its bars numbered every 1, 2, 4 … bars, at the finest
/// step whose numbers keep far enough apart that a time's label fits
/// between each two (the times that meet a bar's number give way, keeping
/// their ticks); small ticks between the times where they are far enough
/// apart ([`LEAST_TICK_GAP`]). No bars where the lane has none; nothing
/// where not even the coarsest step's labels fit.
pub fn lay(lane: &Lane) -> Ruler {
    let (from, to) = lane.span();
    if from.is_nan() || to.is_nan() || from > to {
        return Ruler::default();
    }
    // How many labels at most could keep apart across the lane, each at
    // least as wide as `shortest`: a step giving more is not tried.
    let room = |shortest: &str| {
        let each = ((lane.width)(shortest) + lane.air).max(1.0);
        f64::from((lane.across.1 - lane.across.0 + lane.air).max(0.0) / each).floor()
    };
    let times = TIME_STEPS.iter().enumerate().find_map(|(k, &every)| {
        if (to - from) / every > room(&time_text(0.0, every)) + 1.0 {
            return None;
        }
        let wanted = steps(every, (from, to)).map(|t| (t, time_text(t, every)));
        Some((lane.apart(wanted, lane.air)?, &TIME_STEPS[..k]))
    });
    // Between two numbered bars, room for a time's label wherever the
    // times' step falls: the least between two times' marks, the widest
    // label and the air on either side.
    let (step, widest) = times.as_ref().map_or((0.0, 0.0), |(labels, _)| {
        let mut xs: Vec<f32> = labels.iter().map(|m| m.x).collect();
        xs.sort_by(f32::total_cmp);
        let step = xs
            .windows(2)
            .map(|p| p[1] - p[0])
            .fold(f32::INFINITY, f32::min);
        let widest = (labels.iter())
            .filter_map(|m| Some((lane.width)(m.label.as_deref()?)))
            .fold(0.0, f32::max);
        (if step.is_finite() { step } else { 0.0 }, widest)
    });
    let bars = lane.bars.filter(|b| !b.is_empty()).and_then(|bars| {
        let shown = bars.partition_point(|&t| t < from)..bars.partition_point(|&t| t <= to);
        let air = 2.0 * lane.air + step + widest;
        let most = room("1");
        BAR_STEPS.iter().find_map(|&every| {
            if (shown.len() / every) as f64 > most + 1.0 {
                return None;
            }
            let numbered = (shown.clone())
                .filter(|k| k % every == 0)
                .map(|k| (bars[k], (k + 1).to_string()));
            lane.apart(numbered, air)
        })
    });
    let bars = bars.unwrap_or_default();
    // The bars and the times share one line: a time whose label would meet
    // a bar's keeps its tick and gives way.
    let taken: Vec<(f32, f32)> = (bars.iter())
        .filter_map(|m| Some((m.x, m.x + (lane.width)(m.label.as_deref()?))))
        .collect();
    let free = |m: &Mark| {
        let Some(label) = m.label.as_deref() else {
            return true;
        };
        let (a, b) = (m.x, m.x + (lane.width)(label));
        (taken.iter()).all(|&(l, r)| b + lane.air <= l || a >= r + lane.air)
    };
    let times = times
        .map(|(labels, finer)| {
            let every = TIME_STEPS[finer.len()];
            let finer: Vec<f64> = FINE_TICKS.iter().chain(finer).copied().collect();
            let ticks = ticks(lane, every, &finer, (from, to));
            let mut all: Vec<Mark> = (labels.into_iter())
                .map(|m| match free(&m) {
                    true => m,
                    false => Mark { label: None, ..m },
                })
                .chain(ticks)
                .collect();
            all.sort_by(|a, b| a.time.total_cmp(&b.time));
            all
        })
        .unwrap_or_default();
    Ruler { bars, times }
}

/// Every whole multiple of `every` seconds from `from` to `to`.
fn steps(every: f64, (from, to): (f64, f64)) -> impl Iterator<Item = f64> {
    let first = (from / every).ceil() as i64;
    let last = (to / every + 1e-9).floor() as i64;
    (first..=last.max(first - 1)).map(move |k| k as f64 * every)
}

/// The small ticks between times labelled `every` seconds: at the finest of
/// the steps `finer` that divides it whole whose ticks keep
/// [`LEAST_TICK_GAP`] apart everywhere on `lane`, those not on a label.
fn ticks(lane: &Lane, every: f64, finer: &[f64], span: (f64, f64)) -> Vec<Mark> {
    let divides = |step: f64| {
        let n = every / step;
        (n - n.round()).abs() < 1e-6 && n.round() >= 2.0
    };
    let (left, right) = lane.across;
    let fits = |step: f64| {
        if (span.1 - span.0) / step > MOST_LABELS as f64 {
            return None;
        }
        let mut xs: Vec<(f64, f32)> = steps(step, span)
            .map(|t| (t, (lane.x)(t)))
            .filter(|&(_, x)| x >= left && x <= right)
            .collect();
        xs.sort_by(|a, b| a.1.total_cmp(&b.1));
        let apart = xs.windows(2).all(|p| p[1].1 - p[0].1 >= LEAST_TICK_GAP);
        apart.then_some(xs)
    };
    let Some(xs) = finer.iter().filter(|&&s| divides(s)).find_map(|&s| fits(s)) else {
        return Vec::new();
    };
    xs.into_iter()
        .filter(|&(t, _)| {
            let n = t / every;
            (n - n.round()).abs() > 1e-6
        })
        .map(|(time, x)| Mark {
            time,
            x,
            label: None,
        })
        .collect()
}

/// `seconds` as a ruler labelled `every` seconds says it: `m:ss`, with
/// tenths (`m:ss.s`) where it is labelled finer than every second.
pub fn time_text(seconds: f64, every: f64) -> String {
    if every < 1.0 {
        tenths(seconds)
    } else {
        let s = seconds.max(0.0).round() as u64;
        format!("{}:{:02}", s / 60, s % 60)
    }
}

/// `seconds` to the tenth: `m:ss.s`.
fn tenths(seconds: f64) -> String {
    let d = (seconds.max(0.0) * 10.0).round() as u64;
    format!("{}:{:02}.{}", d / 600, d / 10 % 60, d % 10)
}

/// The bar `time` is in, counted from 1 (none before the first bar starts,
/// or without bars).
pub fn bar_at(bars: &[f64], time: f64) -> Option<usize> {
    let n = bars.partition_point(|&b| b <= time);
    (n > 0).then_some(n)
}

/// Where the playhead is, as Edit Mode's band says it: its time to the
/// tenth and, where the song has bars (`bars`), the bar it is in
/// (`1:03.1 · bar 27`).
pub fn playhead_text(time: f64, bars: Option<&[f64]>) -> String {
    match bars.and_then(|b| bar_at(b, time)) {
        Some(bar) => format!("{} · bar {bar}", tenths(time)),
        None => tenths(time),
    }
}

/// What Edit Mode's band says of the playhead ([`playhead_text`]) while its
/// song is the one loaded; none otherwise (no playhead on its lanes).
pub fn playhead(state: &State) -> Option<String> {
    super::edit_mode(state)?;
    super::active_track(state).then(|| playhead_text(state.heard(), bars(state).as_deref()))
}

/// When each bar of the song Karaoke mode is about starts, by its rhythm
/// analysis as the beats count (a grid fixed by hand in force): none with
/// the tempo off, before it is analysed, or where it found no bars.
pub fn bars(state: &State) -> Option<Vec<f64>> {
    if !state.config.bpm {
        return None;
    }
    let a = &crate::core::karaoke::rhythm_of(state)?.analysis;
    let bars: Vec<f64> = (a.downbeats.iter())
        .filter_map(|&d| a.beats.get(d).copied())
        .collect();
    (!bars.is_empty()).then_some(bars)
}

/// The length of the song Karaoke mode is about, in seconds: the track's
/// where it plays, else its analysis's; none where neither is known.
pub fn length(state: &State) -> Option<f64> {
    let playing = super::active_track(state)
        .then(|| state.playing.duration())
        .flatten();
    playing
        .or_else(|| crate::core::karaoke::rhythm_of(state).map(|r| r.length()))
        .filter(|&t| t > 0.0 && t.is_finite())
}

#[cfg(test)]
mod tests;
