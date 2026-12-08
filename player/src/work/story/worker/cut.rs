//! The scenes' turns of a round: their parts taken apart ([`cut`]),
//! Flash3D's Gaussians made where only they are owed, and each camera
//! model's after them, each in a model turn of its own ([`gaussians`]);
//! all of those quietly ([`quiet_turn`]). Each scene's Gaussians made are
//! told to the queue as they come ([`Telling`]: the count gone up, a
//! frame of them).

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{finish, not_now, turn, Ask, Stands, Tried};
use crate::core::prep::{SplatPreview, Story};
use crate::core::{Action, GaussiansTold, Heard, StoryFact, StorySong};
use crate::work::scenes::camera::{CameraModel, CAMERAS};
use crate::work::scenes::splats::Maker;
use crate::work::scenes::{self, Scenes, Splatted, TakenApart, Took};
use crate::work::song_name;
use crate::work::stages::Stage;

/// The scenes' models' turn for `song` where its scenes are to be taken
/// apart: finished (told ready, and the song playing's story told of it),
/// each picture taken apart noted in the trace with its time; none where
/// it was given up (what is taken apart kept) or not done now. Where only
/// its Gaussians are owed, they are made quietly. Either way on to the
/// first camera model's turn whose Gaussians are owed.
pub(super) fn cut(ask: &Ask, tried: &mut Tried, song: &StorySong, stand: Stands) -> Option<Stands> {
    let scenes = match stand {
        Stands::Cut(scenes) => scenes,
        Stands::Splats(scenes) => {
            let still = || (ask.still)(song);
            let mut telling = Telling::new(ask, song, &scenes);
            let made = || {
                let made = &mut |s: Splatted<'_>| telling.made(&s);
                ask.models
                    .take_apart(&scenes, &ask.places.scenes, &still, made)
            };
            quiet_turn(
                ask,
                song,
                (Stage::Scenes, "Gaussians"),
                made,
                Took::to_string,
            );
            return cameras_owed(ask, scenes, None);
        }
        stand => return Some(stand),
    };
    let still = || (ask.still)(song);
    let store = &ask.places.scenes;
    let mut telling = Telling::new(ask, song, &scenes);
    let cut = turn(ask, song, Stage::Scenes, Some(Story::Cutting), |_| {
        let made = &mut |s: Splatted<'_>| telling.made(&s);
        ask.models.take_apart(&scenes, store, &still, made)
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
            cameras_owed(ask, scenes, None)
        }
        Ok(TakenApart::GivenUp) => None,
        Err(why) => {
            not_now(ask, tried, song, why);
            None
        }
    }
}

/// `scenes` on to the turn of the first camera model (after `after`, of
/// [`CAMERAS`]) whose Gaussians are made now and one of theirs is owed;
/// none where none is.
pub(super) fn cameras_owed(ask: &Ask, scenes: Scenes, after: Option<Maker>) -> Option<Stands> {
    let rest = match after {
        None => &CAMERAS[..],
        Some(m) => &CAMERAS[CAMERAS.iter().position(|c| c.maker == m)? + 1..],
    };
    let owed = |m: Maker| ask.models.makes(m) && scenes::owed(m, &scenes) == Ok(true);
    let maker = rest.iter().map(|c| c.maker).find(|&m| owed(m))?;
    Some(Stands::Gaussians(maker, scenes))
}

/// `model`'s turn for `song`, its story made, where its scenes' Gaussians
/// of that model are owed: made quietly, every song's in one turn after
/// another (the model loaded once a round); on to the next camera model's
/// turn where its are owed.
pub(super) fn gaussians(
    ask: &Ask,
    song: &StorySong,
    stand: Stands,
    model: &CameraModel,
) -> Option<Stands> {
    let scenes = match stand {
        Stands::Gaussians(maker, scenes) if maker == model.maker => scenes,
        stand => return Some(stand),
    };
    let still = || (ask.still)(song);
    let mut telling = Telling::new(ask, song, &scenes);
    let made = || {
        let made = &mut |s: Splatted<'_>| telling.made(&s);
        ask.models.gaussians(model.maker, &scenes, &still, made)
    };
    let what = format!("{}'s Gaussians", model.maker.label());
    let said = |t: &Duration| format!("{what} {:.0} ms", t.as_secs_f64() * 1000.0);
    quiet_turn(ask, song, (model.stage, &what), made, said);
    cameras_owed(ask, scenes, Some(model.maker))
}

/// `song`'s scenes in 3D as the queue's 3D icon is told of them while a
/// maker makes them: each maker's count, read once as its turn starts
/// ([`scenes::gaussians_told`]), gone up with each scene made, told then
/// with that scene's preview ([`Ask::preview`]): one telling a scene.
struct Telling<'a> {
    ask: &'a Ask<'a>,
    song: &'a StorySong,
    told: GaussiansTold,
}

impl<'a> Telling<'a> {
    /// For `song`'s `scenes`, their counts as they are now.
    fn new(ask: &'a Ask<'a>, song: &'a StorySong, scenes: &Scenes) -> Telling<'a> {
        let told = scenes::gaussians_told(scenes);
        Telling { ask, song, told }
    }

    /// `made` (a scene's Gaussians just kept) counted and previewed, and
    /// told.
    fn made(&mut self, made: &Splatted<'_>) {
        let latest = (self.ask.preview)(made).map(|picture| SplatPreview {
            maker: made.maker,
            index: made.index,
            of: made.of,
            picture: Arc::new(picture),
        });
        self.told.made_one(made.maker, latest);
        self.ask.outbox.send(Action::Heard {
            path: self.song.path.clone(),
            part: Heard::Gaussians(self.told.clone()),
        });
    }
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
    mut job: impl FnMut() -> Result<TakenApart<T>, String>,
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
