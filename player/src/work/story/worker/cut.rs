//! The scenes' turns of a round: their parts taken apart ([`cut`]),
//! Flash3D's Gaussians made where only they are owed, and in research
//! mode SHARP's after them, in a model turn of their own ([`sharp`]); both
//! of those quietly ([`quiet_turn`]).

use std::time::{Duration, Instant};

use super::{finish, not_now, turn, Ask, Stands, Tried};
use crate::core::prep::Story;
use crate::core::{Action, Heard, StoryFact, StorySong};
use crate::work::scenes::splats::Maker;
use crate::work::scenes::{self, Scenes, TakenApart, Took};
use crate::work::song_name;
use crate::work::stages::Stage;

/// The scenes' models' turn for `song` where its scenes are to be taken
/// apart: finished (told ready, and the song playing's story told of it),
/// each picture taken apart noted in the trace with its time; none where
/// it was given up (what is taken apart kept) or not done now. Where only
/// its Gaussians are owed, they are made quietly. Either way on to SHARP's
/// turn where its Gaussians are owed.
pub(super) fn cut(ask: &Ask, tried: &mut Tried, song: &StorySong, stand: Stands) -> Option<Stands> {
    let scenes = match stand {
        Stands::Cut(scenes) => scenes,
        Stands::Splats(scenes) => {
            let still = || (ask.still)(song);
            let made = || ask.models.take_apart(&scenes, &ask.places.scenes, &still);
            quiet_turn(
                ask,
                song,
                (Stage::Scenes, "Gaussians"),
                made,
                Took::to_string,
            );
            tell_gaussians(ask, song, &scenes);
            return sharp_owed(ask, scenes);
        }
        stand => return Some(stand),
    };
    let still = || (ask.still)(song);
    let store = &ask.places.scenes;
    let cut = turn(ask, song, Stage::Scenes, Some(Story::Cutting), |_| {
        ask.models.take_apart(&scenes, store, &still)
    });
    match cut {
        Ok(TakenApart::All(took)) => {
            let name = song_name(&song.path);
            for (k, t) in took.iter().enumerate() {
                if let Some(t) = t {
                    crate::trace::note(format_args!("scenes: {name} scene {k}: {t}"));
                }
            }
            finish(ask, tried, song, StoryFact::Made);
            (ask.on_drawn)(&song.path);
            sharp_owed(ask, scenes)
        }
        Ok(TakenApart::GivenUp) => None,
        Err(why) => {
            not_now(ask, tried, song, why);
            None
        }
    }
}

/// `scenes` on to SHARP's turn where its Gaussians are made now and one of
/// theirs is owed (research mode only: nothing read otherwise).
fn sharp_owed(ask: &Ask, scenes: Scenes) -> Option<Stands> {
    let owed = ask.models.makes_sharp() && scenes::owed(Maker::Sharp, &scenes) == Ok(true);
    owed.then_some(Stands::Sharp(scenes))
}

/// SHARP's turn for `song`, its story made, where its scenes' SHARP
/// Gaussians are owed (research mode): made quietly, every song's in one
/// turn after another (the model loaded once a round).
pub(super) fn sharp(ask: &Ask, song: &StorySong, stand: Stands) -> Option<Stands> {
    let Stands::Sharp(scenes) = stand else {
        return Some(stand);
    };
    let still = || (ask.still)(song);
    let made = || ask.models.sharp(&scenes, &still);
    let said = |t: &Duration| format!("SHARP's Gaussians {:.0} ms", t.as_secs_f64() * 1000.0);
    quiet_turn(
        ask,
        song,
        (Stage::SceneSharp, "SHARP's Gaussians"),
        made,
        said,
    );
    tell_gaussians(ask, song, &scenes);
    None
}

/// How many of `song`'s `scenes` have their Gaussians now, told for the
/// queue's 3D icon.
fn tell_gaussians(ask: &Ask, song: &StorySong, scenes: &Scenes) {
    ask.outbox.send(Action::Heard {
        path: song.path.clone(),
        part: Heard::Gaussians(scenes::gaussians_told(scenes)),
    });
}

/// `job` for `song`, its story made, in `stage`'s turn: Gaussians made
/// quietly (the queue shows the story made, not cut again), each picture's
/// time noted in the trace as `said` says it and the backdrop told of them
/// once kept; where they are not made, why noted in the trace as `what`
/// (the story stays made).
fn quiet_turn<T>(
    ask: &Ask,
    song: &StorySong,
    (stage, what): (Stage, &str),
    job: impl Fn() -> Result<TakenApart<T>, String>,
    said: impl Fn(&T) -> String,
) {
    let name = song_name(&song.path);
    ask.models.stages().run(&[stage], &name, || {
        let started = Instant::now();
        let made = job();
        match &made {
            Ok(TakenApart::All(took)) => {
                for (k, t) in took.iter().enumerate() {
                    if let Some(t) = t {
                        crate::trace::note(format_args!("scenes: {name} scene {k}: {}", said(t)));
                    }
                }
                (ask.on_drawn)(&song.path);
            }
            Ok(TakenApart::GivenUp) => {}
            Err(why) => crate::trace::note(format_args!("story: {name}: no {what}: {why}")),
        }
        crate::trace::took(format_args!("story: {name}: {what}"), started, made.is_ok());
    });
}
