use super::*;

/// A label's width as the window lays it, near enough: 7 units a letter.
fn width(text: &str) -> f32 {
    7.0 * text.chars().count() as f32
}

/// A lane `across` wide showing a song `length` long at `per` units a
/// second from `start` seconds at its left; `dir` -1 for one running right
/// to left; `dense`: twice as fast from 40 s to 50 s.
struct Map {
    per: f64,
    start: f64,
    dir: f32,
    dense: bool,
    across: (f32, f32),
}

impl Map {
    /// How far along the lane `t` is, at one unit a second (twice as far
    /// through the dense stretch).
    fn along(&self, t: f64) -> f64 {
        if !self.dense {
            return t;
        }
        t + (t.clamp(40.0, 50.0) - 40.0)
    }

    /// The inverse of [`Map::along`].
    fn back(&self, a: f64) -> f64 {
        if !self.dense || a <= 40.0 {
            return a;
        }
        if a <= 60.0 {
            return 40.0 + (a - 40.0) / 2.0;
        }
        a - 10.0
    }

    fn x(&self, t: f64) -> f32 {
        let d = ((self.along(t) - self.along(self.start)) * self.per) as f32;
        match self.dir > 0.0 {
            true => self.across.0 + d,
            false => self.across.1 - d,
        }
    }

    fn time(&self, x: f32) -> f64 {
        let d = match self.dir > 0.0 {
            true => x - self.across.0,
            false => self.across.1 - x,
        };
        self.back(self.along(self.start) + f64::from(d) / self.per)
    }
}

/// The ruler `map` lays over a song `length` long with `bars`.
fn ruler(map: &Map, length: f64, bars: Option<&[f64]>) -> Ruler {
    let x = |t| map.x(t);
    let time = |x| map.time(x);
    lay(&Lane {
        across: map.across,
        length,
        bars,
        x: &x,
        time: &time,
        width: &width,
        air: 6.0,
    })
}

/// No two labels of a row closer than the air, each whole on the lane.
fn apart(marks: &[Mark], across: (f32, f32)) {
    let mut spans: Vec<(f32, f32)> = (marks.iter())
        .filter_map(|m| Some((m.x, m.x + width(m.label.as_deref()?))))
        .collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (a, b) in &spans {
        assert!(*a >= across.0 && *b <= across.1, "{a}–{b} off {across:?}");
    }
    for p in spans.windows(2) {
        assert!(p[1].0 >= p[0].1 + 6.0, "{:?} overlaps {:?}", p[0], p[1]);
    }
}

/// Bars at 120 BPM in four, from 0.5 s, over a song 200 s long.
fn bars() -> Vec<f64> {
    (0..100).map(|k| 0.5 + 2.0 * f64::from(k)).collect()
}

/// At every zoom (from a whole song in a narrow window to a tenth of a
/// second filling a wide one), either way across, through a dense stretch
/// or not, at the song's ends and its middle: no labels overlap or run off
/// the lane, every one in the song, and some show where any fit.
#[test]
fn labels_never_overlap_at_any_zoom() {
    let bars = bars();
    for per in [0.5, 2.0, 8.0, 30.0, 120.0, 600.0, 3000.0] {
        for width in [120.0, 360.0, 1400.0] {
            for start in [-20.0, 0.0, 41.0, 95.3, 190.0] {
                for (dir, dense) in [(1.0, false), (-1.0, false), (1.0, true), (-1.0, true)] {
                    let across = (84.0, 84.0 + width);
                    let map = Map {
                        per,
                        start,
                        dir,
                        dense,
                        across,
                    };
                    let r = ruler(&map, 200.0, Some(&bars));
                    // One line: no label meets another, bar or time.
                    let all: Vec<Mark> = r.bars.iter().chain(&r.times).cloned().collect();
                    apart(&all, across);
                    for m in r.bars.iter().chain(&r.times) {
                        assert!((0.0..=200.0).contains(&m.time), "{}", m.time);
                        assert!((m.x - map.x(m.time)).abs() < 1e-3);
                    }
                    let shown = (map.time(across.0), map.time(across.1));
                    let seen = shown.0.max(shown.1).min(200.0) - shown.0.min(shown.1).max(0.0);
                    if width >= 360.0 && seen > 30.0 {
                        assert!(!r.times.is_empty(), "{per} {width} {start}");
                        assert!(!r.bars.is_empty(), "{per} {width} {start}");
                    }
                }
            }
        }
    }
}

/// Zoomed in, every bar is numbered and times go by the tenth; zoomed
/// out, every so many bars and every so many seconds, the labels' step
/// coarser the further out.
#[test]
fn density_follows_the_zoom() {
    let bars = bars();
    let with = |per, bars: Option<&[f64]>| {
        let map = Map {
            per,
            start: 60.0,
            dir: 1.0,
            dense: false,
            across: (0.0, 1000.0),
        };
        ruler(&map, 200.0, bars)
    };
    let at = |per| with(per, Some(&bars));
    let step = |marks: &[Mark]| {
        let labelled: Vec<f64> = (marks.iter())
            .filter(|m| m.label.is_some())
            .map(|m| m.time)
            .collect();
        // The step: the least between two labelled (a time may give way
        // to a bar's number).
        (labelled.windows(2).map(|p| p[1] - p[0])).fold(f64::INFINITY, f64::min)
    };
    let close = at(1000.0);
    assert!((step(&close.times) - 0.1).abs() < 1e-9);
    let first = (close.times.iter())
        .find_map(|m| m.label.as_deref())
        .unwrap();
    assert!(first.starts_with("1:00.") && first.len() == 6, "{first}");
    let far = at(5.0);
    assert!(step(&far.times) >= 10.0, "{}", step(&far.times));
    // Bars two seconds long, ten units apart: numbered every few, room
    // for times' labels between two.
    assert!(step(&far.bars) >= 8.0, "{}", step(&far.bars));
    let near = at(200.0);
    assert!((step(&near.bars) - 2.0).abs() < 1e-9);
    // With bars, times still show between them at every zoom; without,
    // their step coarser the further out.
    let mut last = 0.0;
    for per in [3000.0, 600.0, 120.0, 30.0, 8.0, 2.0] {
        let labelled = |r: &Ruler| r.times.iter().filter(|m| m.label.is_some()).count();
        assert!(
            labelled(&at(per)) >= if per >= 8.0 { 2 } else { 1 },
            "{per}"
        );
        let s = step(&with(per, None).times);
        assert!(s >= last - 1e-9, "{per}: {s} after {last}");
        last = s;
    }
}

/// The bars are numbered by their place among the analysis's bars, from
/// 1, each at its start; every so many from the first: 1, 5, 9 … at four.
#[test]
fn bar_numbers_match_the_analysis() {
    let bars = bars();
    for per in [3.0, 12.0, 40.0, 200.0] {
        let map = Map {
            per,
            start: 0.0,
            dir: 1.0,
            dense: false,
            across: (0.0, 900.0),
        };
        let r = ruler(&map, 200.0, Some(&bars));
        assert!(!r.bars.is_empty());
        let every = match r.bars.get(1) {
            Some(m) => m.label.as_ref().unwrap().parse::<usize>().unwrap() - 1,
            None => 1,
        };
        for m in &r.bars {
            let n: usize = m.label.as_ref().unwrap().parse().unwrap();
            assert_eq!(m.time, bars[n - 1], "{per}");
            assert_eq!((n - 1) % every, 0, "{per}: bar {n} every {every}");
        }
        assert_eq!(r.bars[0].label.as_deref(), Some("1"));
    }
}

/// Without bars (the tempo off, or not analysed) the ruler shows times
/// only, and the band the playhead's time alone.
#[test]
fn times_only_without_an_analysis() {
    let map = Map {
        per: 60.0,
        start: 30.0,
        dir: 1.0,
        dense: false,
        across: (0.0, 800.0),
    };
    for none in [None, Some(&[][..])] {
        let r = ruler(&map, 200.0, none);
        assert!(r.bars.is_empty());
        assert!(!r.times.is_empty());
        assert_eq!(playhead_text(63.14, none), "1:03.1");
    }
    assert_eq!(playhead_text(63.14, Some(&bars())), "1:03.1 · bar 32");
    // Before the first bar: no bar said.
    assert_eq!(playhead_text(0.2, Some(&bars())), "0:00.2");
}

/// At the song's ends: nothing before 0 or after its end, the first bar
/// and 0:00 labelled at its start, the last bar where it fits.
#[test]
fn the_ends_of_the_song() {
    let bars = bars();
    let start = Map {
        per: 40.0,
        start: -5.0,
        dir: 1.0,
        dense: false,
        across: (0.0, 1000.0),
    };
    let r = ruler(&start, 200.0, Some(&bars));
    assert_eq!(r.times[0].time, 0.0);
    assert_eq!(r.bars[0].label.as_deref(), Some("1"));
    // Without bars, 0:00 labelled at the song's start.
    let r = ruler(&start, 200.0, None);
    assert_eq!(r.times[0].time, 0.0);
    assert_eq!(r.times[0].label.as_deref(), Some("0:00"));
    let end = Map {
        per: 40.0,
        start: 185.0,
        dir: 1.0,
        dense: false,
        across: (0.0, 1000.0),
    };
    let r = ruler(&end, 200.0, Some(&bars));
    assert!(r.times.iter().all(|m| m.time <= 200.0));
    assert!(r.times.iter().any(|m| m.label.is_some() && m.time >= 190.0));
    // The last bar numbered is among the song's last few, none past them.
    let number = |m: &Mark| m.label.as_ref().unwrap().parse::<usize>().unwrap();
    let every = number(&r.bars[1]) - number(&r.bars[0]);
    let last = number(r.bars.last().unwrap());
    assert!(last <= 100 && last + every > 100, "{last} every {every}");
    // A song past its bars: the playhead's bar the last.
    assert_eq!(bar_at(&bars, 199.9), Some(100));
    assert_eq!(bar_at(&bars, 0.5), Some(1));
    assert_eq!(bar_at(&bars, 0.49), None);
}

/// Times said as m:ss, to the tenth where labelled finer than a second;
/// an hour on as minutes.
#[test]
fn times_are_said_as_minutes_and_seconds() {
    assert_eq!(time_text(0.0, 1.0), "0:00");
    assert_eq!(time_text(59.6, 1.0), "1:00");
    assert_eq!(time_text(125.0, 5.0), "2:05");
    assert_eq!(time_text(62.25, 0.5), "1:02.3");
    assert_eq!(time_text(3725.0, 60.0), "62:05");
    assert_eq!(playhead_text(59.97, None), "1:00.0");
}

/// A lane too narrow for any label shows none, and a lane showing nothing
/// of the song (all before it) nothing at all.
#[test]
fn nothing_where_nothing_fits() {
    let narrow = Map {
        per: 1.0,
        start: 0.0,
        dir: 1.0,
        dense: false,
        across: (0.0, 20.0),
    };
    let r = ruler(&narrow, 200.0, Some(&bars()));
    assert!(r.times.iter().all(|m| m.label.is_none()));
    let before = Map {
        per: 100.0,
        start: -50.0,
        dir: 1.0,
        dense: false,
        across: (0.0, 1000.0),
    };
    assert_eq!(ruler(&before, 200.0, Some(&bars())), Ruler::default());
}
