//! Edit Mode's labels on the stage: what a press takes, and their rows,
//! each a chip high, kept off the felt under the glass.

use super::*;
use crate::core::karaoke::edit::labels::LabelKind;
use crate::core::lyric_edit::Part;
use crate::gui::stage::{lines, meter};

/// A label's half height, as drawn in rows [`ROW`] pixels high.
const R: f32 = CHIP / 2.0;

/// A label from `x.0` to `x.1` in the row whose middle is `y`, as drawn in
/// rows [`ROW`] pixels high.
fn target(label: usize, x: (f32, f32), y: f32) -> LabelTarget {
    LabelTarget {
        label,
        x,
        y,
        radius: R,
    }
}

/// A press anywhere on a label as drawn takes it, by its start, its middle
/// or its end as a word's bubble is taken, and a little round it still;
/// in crowded rows, its top and its bottom edges included, each press
/// takes the label it is on (the nearest where two are near), never the
/// band; off them all, the band.
#[test]
fn a_press_anywhere_on_a_label_takes_it_in_crowded_rows() {
    // Five rows ROW high, each with labels overlapping those above and
    // below, side by side in their rows.
    let mut labels = Vec::new();
    for r in 0..5 {
        let y = ROW / 2.0 + ROW * r as f32;
        let shift = 37.0 * r as f32;
        labels.push(target(labels.len(), (100.0 + shift, 300.0 + shift), y));
        labels.push(target(labels.len(), (300.0 + shift, 420.0 + shift), y));
    }
    let r = R;
    for t in &labels {
        let (x0, x1) = t.x;
        let mid = (x0 + x1) / 2.0;
        let presses = [
            ((mid, t.y - r + 0.5), Part::Middle, "its top"),
            ((mid, t.y + r - 0.5), Part::Middle, "its bottom"),
            ((mid, t.y - r - 0.5), Part::Middle, "just over its top"),
            ((mid, t.y + r + 0.5), Part::Middle, "just under its bottom"),
            ((x0 + 1.0, t.y), Part::Start, "its start"),
            ((x1 - 1.0, t.y - r + 1.0), Part::End, "its end, high"),
            ((x0 - 2.0, t.y), Part::Start, "just before it"),
            ((mid, t.y), Part::Middle, "its middle"),
        ];
        for (at, part, what) in presses {
            // Where two labels share an end in a row, the press there is
            // the one it is on (or nearer).
            let got = hit(&labels, at);
            let Hit::Label(Some((k, p))) = got else {
                panic!("{what} of {}: {got:?}", t.label);
            };
            let near = (labels.iter())
                .map(|o| o.off(at))
                .fold(f32::INFINITY, f32::min);
            assert_eq!(
                labels[k].off(at),
                near,
                "{what} of {}: the nearest",
                t.label
            );
            if t.off(at)
                < labels
                    .iter()
                    .filter(|o| o.label != t.label)
                    .map(|o| o.off(at))
                    .fold(f32::INFINITY, f32::min)
            {
                assert_eq!((k, p), (t.label, part), "{what} of {}", t.label);
            }
        }
    }
    assert_eq!(hit(&labels, (50.0, 10.0)), Hit::Label(None), "off them");
    assert_eq!(hit(&labels, (700.0, 50.0)), Hit::Label(None), "past them");
    // On a lane running right to left: its start on its right.
    let rtl = [target(0, (300.0, 100.0), 20.0)];
    let at = |x, y| hit(&rtl, (x, y));
    let on = |label, part| Hit::Label(Some((label, part)));
    assert_eq!(at(297.0, 20.0), on(0, Part::Start));
    assert_eq!(at(104.0, 20.0), on(0, Part::End));
    assert_eq!(at(98.0, 20.0), on(0, Part::End), "just past its end");
    assert_eq!(at(200.0, 20.0), on(0, Part::Middle));
}

/// Two labels in rows next to each other: a press between them takes the
/// nearer, whichever was placed first.
#[test]
fn between_two_rows_the_nearer_label_is_taken() {
    let r = R;
    for order in [[0, 1], [1, 0]] {
        let rows = [ROW / 2.0, ROW * 1.5];
        let labels: Vec<_> = (order.iter())
            .map(|&k| target(k, (100.0, 300.0), rows[k]))
            .collect();
        let gap = (rows[0] + r, rows[1] - r);
        assert_eq!(
            hit(&labels, (200.0, gap.0 + 0.3)),
            Hit::Label(Some((0, Part::Middle)))
        );
        assert_eq!(
            hit(&labels, (200.0, gap.1 - 0.3)),
            Hit::Label(Some((1, Part::Middle)))
        );
    }
}

/// Karaoke mode on a made-up song, Edit Mode on, its labels read (none),
/// Inspect open or not.
fn editing(inspect: bool) -> crate::core::State {
    use crate::core::karaoke::edit::{inspect::Act, takes::Read, EditAct};
    use crate::core::{karaoke::SongLyrics, keymap::Op, update, Action, Screen, State};
    let mut state = State::new("/m".into(), Default::default());
    state.screen = Screen::Karaoke;
    state.queue.paths.push("/m/song.flac".into());
    let lyrics = std::sync::Arc::new(jodel_lyrics::Lyrics::parse(
        "[00:01.00]<00:01.00>one <00:01.50>two<00:02.00>",
        jodel_lyrics::Source::Unknown,
    ));
    state.karaoke.lyrics.insert(
        state.queue.paths[0].clone(),
        SongLyrics::Found {
            lyrics: lyrics.clone(),
            shown: lyrics,
            found: None,
        },
    );
    update(&mut state, Action::Op(Op::KaraokeEdit));
    let read = Read {
        path: state.queue.paths[0].clone(),
        id: state.karaoke.take_serial,
        takes: Ok(vec![]),
        labels: Some(vec![]),
        detected: Err("none in a test".into()),
    };
    update(&mut state, Action::EditRead(Box::new(read)));
    if inspect {
        update(
            &mut state,
            Action::KaraokeEdit(EditAct::Inspect(Act::Toggle)),
        );
    }
    state
}

/// With 1 to 8 rows of overlapping labels, Inspect open or not, at several
/// window sizes: the glass reaches as far down with Inspect open as closed
/// (only moved), never onto the felt under it (the lyric lines', with
/// Inspect open the progress bar's ring) nor its air; every row is a chip
/// high whatever their count, two show (in a window 720 points high or
/// more), every label drawn lies between the divider and the glass's
/// stitching, and the rest scroll.
#[test]
fn no_label_crosses_onto_the_felt_under_the_glass() {
    use crate::gui::screens::karaoke::edit::inspect::reserved_usual as reserved;
    let sizes = [
        (1280.0, 720.0),
        (1280.0, 800.0),
        (2000.0, 1125.0),
        (1920.0, 1080.0),
        (3024.0, 1964.0),
    ];
    let mut high = std::collections::HashMap::new();
    for inspect in [false, true] {
        let state = editing(inspect);
        for (w, h) in sizes {
            let area = (0.0, 0.0, w, h);
            let unit = made::unit(h);
            let under = reserved(&state, iced::Size::new(w, h));
            assert_eq!(under.is_some(), inspect);
            for n in 1..=8usize {
                let mut song = Song::of(&state, None, jodel_looks::Signals::QUIET, None);
                song.under = under;
                let shown = &mut song.edit.as_mut().expect("Edit Mode shows").labels;
                shown.list = (0..n)
                    .map(|k| Label {
                        kind: LabelKind::ALL[k % LabelKind::ALL.len()],
                        start: 0.2 + 0.05 * k as f64,
                        end: 2.5,
                    })
                    .collect();
                shown.rows = (0..n).collect();
                let mut stage = Stage::default();
                let lane = stage.song_lane(&song, area, 0.0);
                let glass = lane.glass(area).rect();
                let floor = match inspect {
                    true => meter::ring_top(area),
                    false => lines::felt_top(area),
                };
                let what = format!("{w}x{h}, {n} rows, Inspect {inspect}");
                assert!(glass[3] <= floor - lane.pill * LABEL_AIR + 1e-3, "{what}");
                let tall = glass[3] - glass[1];
                let was = *high.entry((w as u32, h as u32)).or_insert(tall);
                assert!((was - tall).abs() < 1e-3, "{what}: {tall} against {was}");
                let (top, bottom) = label_band(&lane, unit);
                assert!(glass[3] - bottom >= stitched(unit) - 1e-3, "{what}");
                let row = ROW * unit;
                let showing = ((bottom - top) / row + 1e-3).floor() as usize;
                assert!(showing >= 2, "{what}: {showing} rows show");
                stage.edit.on = true;
                let mut out = Vec::new();
                stage.edit_labels(&song, (&lane, &lane.glass(area)), unit, &mut out);
                let drawn = &stage.edit.labels;
                assert_eq!(drawn.len(), n.min(showing), "{what}");
                for t in drawn {
                    assert!(
                        (t.radius - CHIP / 2.0 * unit).abs() < 1e-3,
                        "{what}: a chip high"
                    );
                    assert!(t.y - t.radius >= top - 1e-3, "{what}");
                    assert!(t.y + t.radius <= bottom + 1e-3, "{what}");
                }
                assert!(
                    out.iter().all(|i| i.quad[3] <= bottom + 1e-3),
                    "{what}: cut over the stitching"
                );
                assert_eq!(stage.edit.scroll.most, n.saturating_sub(showing), "{what}");
            }
        }
    }
}

/// In a window under about 720 points high only one row shows (the rest
/// scroll), and nothing reaches the lines' felt.
#[test]
fn a_short_window_shows_one_row() {
    let state = editing(false);
    for (w, h) in [(800.0, 500.0), (1024.0, 640.0)] {
        let area = (0.0, 0.0, w, h);
        let unit = made::unit(h);
        let mut song = Song::of(&state, None, jodel_looks::Signals::QUIET, None);
        let shown = &mut song.edit.as_mut().expect("Edit Mode shows").labels;
        shown.list = (0..3)
            .map(|k| Label {
                kind: LabelKind::ALL[k],
                start: 0.2,
                end: 2.5,
            })
            .collect();
        shown.rows = vec![0, 1, 2];
        let mut stage = Stage::default();
        let lane = stage.song_lane(&song, area, 0.0);
        let glass = lane.glass(area);
        assert!(glass.rect()[3] <= lines::felt_top(area) - lane.pill * LABEL_AIR + 1e-3);
        stage.edit.on = true;
        stage.edit_labels(&song, (&lane, &glass), unit, &mut Vec::new());
        assert_eq!(stage.edit.labels.len(), 1, "{w}x{h}");
        assert_eq!(stage.edit.scroll.most, 2, "{w}x{h}");
    }
}

/// Down to the smallest window, rows show whole or not at all: where there
/// is room for no whole row, none is drawn, nothing is pressed nor placed
/// there, and the core is told none show (never one cut off).
#[test]
fn with_room_for_no_row_none_shows() {
    let state = editing(false);
    let mut none = 0;
    for (w, h) in [
        (480.0, 300.0),
        (640.0, 360.0),
        (800.0, 450.0),
        (800.0, 500.0),
    ] {
        let area = (0.0, 0.0, w, h);
        let unit = made::unit(h);
        let mut song = Song::of(&state, None, jodel_looks::Signals::QUIET, None);
        let shown = &mut song.edit.as_mut().expect("Edit Mode shows").labels;
        shown.list = vec![Label {
            kind: LabelKind::Breath,
            start: 0.2,
            end: 2.5,
        }];
        shown.rows = vec![0];
        let mut stage = Stage::default();
        let lane = stage.song_lane(&song, area, 0.0);
        let glass = lane.glass(area);
        stage.edit.on = true;
        stage.edit_labels(&song, (&lane, &glass), unit, &mut Vec::new());
        let (top, room) = label_band(&lane, unit);
        let fits = ((room - top) / (ROW * unit) + 1e-3).floor().max(0.0) as usize;
        assert_eq!(stage.edit.scroll.showing, Some(fits), "{w}x{h}");
        if fits == 0 {
            none += 1;
            assert!(stage.edit.labels.is_empty(), "{w}x{h}");
            assert!(stage.edit.band.is_none(), "{w}x{h}");
        } else {
            let [_, _, _, bottom] = stage.edit.band.expect("the band");
            assert!(bottom <= room + 1e-3, "{w}x{h}: whole rows only");
        }
    }
    assert!(none > 0, "the smallest window has room for no row");
}
