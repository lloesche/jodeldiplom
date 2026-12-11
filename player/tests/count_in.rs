//! The count-in over everything: at the start of a song and on resuming
//! after a pause, its number and its patch are the last shapes the stage
//! draws, over the lane's felt (a song with notes, so the lane is drawn),
//! the effects and the shapes over everything; never over the result
//! screen.

use std::path::Path;
use std::sync::Arc;

use jodeldiplom::core::karaoke::result::{Shown, SongResult};
use jodeldiplom::core::shine::Reference;
use jodeldiplom::core::singing::Singing;
use jodeldiplom::gui::stage::gpu::{Instance, Shape, StageFrame};
use jodeldiplom::gui::stage::{Song, Stage, Tint};
use jodeldiplom::view::karaoke::{KaraokePicture, ResultShown};

#[path = "common/sung.rs"]
mod sung;
use sung::{picture_at, song, LENGTH};

/// The stage at `now` into the song with notes, its picture changed by
/// `with` (a fresh stage each time, so two frames differ only by it).
fn frame(now: f64, with: impl Fn(&mut KaraokePicture, &mut Singing)) -> StageFrame {
    let (lyrics, melody) = song();
    let sung: Vec<&jodel_lyrics::Line> = lyrics.lines.iter().collect();
    let mut singing = Singing::default();
    singing.prepare(
        Path::new("song"),
        &lyrics,
        &jodeldiplom::core::singing::melodic(&melody),
    );
    let phrases = vec![None; singing.notes.lines.len()];
    singing.set_reference(Some(Arc::new(Reference { phrases })));
    let mut picture = picture_at(&sung, now, &singing);
    with(&mut picture, &mut singing);
    let song = Song::new(&singing, sung.clone(), Some(LENGTH));
    let area = (0.0, 0.0, 1600.0, 900.0);
    let mut stage = Stage::default();
    let frame = stage.scene(
        (&song, true),
        &picture,
        area,
        (now, 1.0 / 60.0),
        &Tint::STAGE,
    );
    frame.expect("a stage")
}

/// At the start (no controls) and on resuming after a pause (the
/// controls' bar still showing, the singing well into the song): the
/// count-in adds shapes only at the very end of what is drawn over
/// everything, its patch of felt and its number among them; the lane's
/// felt and everything else stays where it was, under it.
#[test]
fn the_count_in_is_drawn_last_over_the_lane() {
    for (now, number, controls) in [(0.0, 3, None), (12.5, 2, Some(1.0))] {
        let plain = frame(now, |p, _| p.controls = controls);
        let counted = frame(now, |p, _| {
            p.controls = controls;
            p.count = Some((number, 0.2));
        });
        // The lane is drawn: its felt, wider than half the screen.
        let lane = plain
            .instances
            .iter()
            .any(|i| i.is(Shape::Felt) && i.quad[2] - i.quad[0] > 800.0);
        assert!(lane, "{now}: the lane's felt");
        // The same shapes, kind by kind (where in the atlas text lies may
        // differ: the count-in's glyphs come first).
        let kinds = |l: &[Instance]| -> Vec<&str> {
            l.iter().map(|i| Shape::name_of(i.params[0])).collect()
        };
        assert_eq!(kinds(&counted.behind), kinds(&plain.behind), "{now}");
        assert_eq!(kinds(&counted.instances), kinds(&plain.instances), "{now}");
        assert_eq!(kinds(&counted.screen), kinds(&plain.screen), "{now}");
        let n = plain.top.len();
        assert!(counted.top.len() > n, "{now}: the count-in drawn");
        assert_eq!(kinds(&counted.top[..n]), kinds(&plain.top), "{now}");
        let added = &counted.top[n..];
        assert!(added.iter().any(|i| i.is(Shape::Felt)), "{now}: its patch");
        assert!(added.iter().any(|i| i.is(Shape::Text)), "{now}: its number");
    }
}

/// While the result screen shows (the song's certificate), a count-in
/// set in the picture draws nothing: the frame is the same, shape for
/// shape, as without it.
#[test]
fn the_count_in_never_draws_over_the_result() {
    let result = |p: &mut KaraokePicture, singing: &mut Singing| {
        let (tally, phrases, notes) = singing.take();
        let song = SongResult::new(
            "Shine on".into(),
            (&tally, false),
            phrases,
            notes,
            None.into(),
        );
        p.result = Some(ResultShown {
            shown: Arc::new(Shown::new(song, 1, 0)),
            t: 2.0,
            next: String::new(),
            again: false,
        });
    };
    let plain = frame(30.0, result);
    let counted = frame(30.0, |p, s| {
        result(p, s);
        p.count = Some((3, 0.2));
    });
    assert!(
        !plain.top.is_empty() || !plain.instances.is_empty(),
        "the result"
    );
    let kinds =
        |l: &[Instance]| -> Vec<&str> { l.iter().map(|i| Shape::name_of(i.params[0])).collect() };
    for (with, without) in [
        (&counted.behind, &plain.behind),
        (&counted.instances, &plain.instances),
        (&counted.top, &plain.top),
        (&counted.screen, &plain.screen),
    ] {
        assert_eq!(kinds(with), kinds(without));
    }
}
