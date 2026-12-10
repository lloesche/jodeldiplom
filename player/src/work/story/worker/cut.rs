//! The scenes' turns of a round: their parts taken apart ([`cut`]), then
//! each camera model's Gaussians, each in a model turn of its own
//! ([`gaussians`]), each scene's limits measured as its Gaussians are made;
//! then the limits still owed ([`limits`]). Each is told working, its step
//! said scene by scene, like every turn of the story's. A song is made only
//! past the last of them ([`after`]). Each scene's Gaussians made are told
//! to the queue as they come ([`Telling`]: the count gone up, its limits, a
//! frame of them, the step's caption).

use std::sync::Arc;

use super::{finish, not_now, tell_pictures, turn, turn_of, Ask, Stands, Tried};
use crate::core::prep::{SplatPreview, Story};
use crate::core::{Action, GaussiansTold, Heard, StoryFact, StorySong};
use crate::work::scenes::camera::{CameraModel, CAMERAS};
use crate::work::scenes::splats::Maker;
use crate::work::scenes::{self, limits, Scenes, Splatted, TakenApart};
use crate::work::song_name;
use crate::work::stages::Stage;

/// The scenes' models' turn for `song` where its scenes are to be taken
/// apart: its pictures told to the queue and the song playing's story told
/// of them, each picture taken apart noted in the trace with its time; none
/// where it was given up (what is taken apart kept) or not done now. On to
/// the first camera model's turn whose Gaussians are owed, else made
/// ([`after`]).
pub(super) fn cut(ask: &Ask, tried: &mut Tried, song: &StorySong, stand: Stands) -> Option<Stands> {
    let Stands::Cut(scenes) = stand else {
        return Some(stand);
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
            (ask.on_drawn)(&song.path);
            match owed(ask, scenes, None) {
                // Made: told with its pictures.
                Ok(None) => {
                    finish(ask, tried, song, StoryFact::Made);
                    None
                }
                // Its pictures told while its 3D waits its turn (or is not
                // made now).
                next => {
                    tell_pictures(ask, song);
                    next.unwrap_or_else(|why| {
                        not_now(ask, tried, song, why);
                        None
                    })
                }
            }
        }
        Ok(TakenApart::GivenUp) => None,
        Err(why) => {
            not_now(ask, tried, song, why);
            None
        }
    }
}

/// What `scenes`, taken apart, still owe after the turn of `after` (none:
/// before every camera model's, of [`CAMERAS`]): the turn of the first
/// camera model after it one of whose Gaussians is owed, else their limits'
/// turn where some are owed ([`limits::any_owed`]), else nothing (none).
/// Why not now where what is owed cannot be made now: its model not there
/// or failed this round ([`super::Models::makes`], [`super::Models::measures`]),
/// or a picture that cannot be read.
pub(super) fn owed(
    ask: &Ask,
    scenes: Scenes,
    after: Option<Maker>,
) -> Result<Option<Stands>, String> {
    let from = match after {
        None => 0,
        Some(m) => (CAMERAS.iter().position(|c| c.maker == m)).map_or(CAMERAS.len(), |k| k + 1),
    };
    for maker in CAMERAS[from..].iter().map(|c| c.maker) {
        let label = maker.label();
        match scenes::owed(maker, &scenes) {
            Ok(false) => {}
            Ok(true) => {
                ask.models.makes(maker)?;
                return Ok(Some(Stands::Gaussians(maker, scenes)));
            }
            Err(e) => {
                return Err(format!(
                    "its scenes could not be read for {label}'s 3D: {e}"
                ))
            }
        }
    }
    if limits::any_owed(&scenes) {
        ask.models.measures()?;
        return Ok(Some(Stands::Limits(scenes)));
    }
    Ok(None)
}

/// `song`'s `scenes` on after the turn of `after` ([`owed`]): on to the
/// next turn they owe; made where they owe none (told ready, kept in
/// `tried` as finished); not now where what they owe cannot be made now
/// (told why, tried again later).
pub(super) fn after(
    ask: &Ask,
    tried: &mut Tried,
    song: &StorySong,
    scenes: Scenes,
    after: Option<Maker>,
) -> Option<Stands> {
    match owed(ask, scenes, after) {
        Ok(Some(stand)) => Some(stand),
        Ok(None) => {
            finish(ask, tried, song, StoryFact::Made);
            None
        }
        Err(why) => {
            not_now(ask, tried, song, why);
            None
        }
    }
}

/// The limits' turn for `song` where some of its scenes' Gaussians are
/// owed their limits ([`Stands::Limits`]): measured on the stories' own
/// device, in a turn of the GPU's that loads no model (none is swapped for
/// it), told working ([`Story::Limits`]), each told to the queue's 3D icon
/// as it is kept; then the song made. Where one cannot be measured, or
/// some are still owed after (Gaussians that cannot be read), not now: why
/// told and noted in the trace, tried again later.
pub(super) fn limits(
    ask: &Ask,
    tried: &mut Tried,
    song: &StorySong,
    stand: Stands,
) -> Option<Stands> {
    let Stands::Limits(scenes) = stand else {
        return Some(stand);
    };
    // The measure failed on a song before it this round: held off.
    if let Err(why) = ask.models.measures() {
        not_now(ask, tried, song, why);
        return None;
    }
    let still = || (ask.still)(song);
    let name = song_name(&song.path);
    let measured = turn_of(ask, song, (&[], "limits"), Some(Story::Limits), |_| {
        let mut told = scenes::gaussians_told(&scenes);
        let measure = |what: &limits::Measuring<'_>| ask.models.measure(what);
        for maker in Maker::ALL {
            let store = &ask.places.scenes;
            let mut tell = |m: limits::Measured| {
                note_measured(&name, &m);
                told.measured(m.maker, m.index, m.limits);
                ask.outbox.send(Action::Heard {
                    path: song.path.clone(),
                    part: Heard::Gaussians(told.clone()),
                });
            };
            limits::measure_owed((maker, &scenes, store), &measure, &still, &mut tell)?;
        }
        Ok::<(), String>(())
    });
    match measured {
        Ok(()) if !still() => None,
        Ok(()) if limits::any_owed(&scenes) => {
            let why = "some of its 3D could not be read to measure its limits";
            not_now(ask, tried, song, why.into());
            None
        }
        Ok(()) => {
            finish(ask, tried, song, StoryFact::Made);
            None
        }
        Err(why) => {
            not_now(ask, tried, song, format!("its 3D's limits: {why}"));
            None
        }
    }
}

/// `m` measured of `name`'s scene, said in the trace with its time.
fn note_measured(name: &str, m: &limits::Measured) {
    crate::trace::note(format_args!(
        "scenes: {name} scene {}: {}'s limits {:.0} ms",
        m.index,
        m.maker.label(),
        m.took.as_secs_f64() * 1000.0
    ));
}

/// `model`'s turn for `song`, its scenes taken apart, where its scenes'
/// Gaussians of that model are owed: every song's in one turn after another
/// (the model loaded once a round), told working with the scene begun
/// ([`Story::Gaussians`]), each picture's time noted in the trace and the
/// song playing's story told of them once kept. On to the next camera
/// model's turn where its are owed, else made ([`after`]); none where it was
/// given up (what is made kept), not now where the model failed (why told,
/// tried again later).
pub(super) fn gaussians(
    ask: &Ask,
    tried: &mut Tried,
    (song, stand): (&StorySong, Stands),
    model: &CameraModel,
) -> Option<Stands> {
    let scenes = match stand {
        Stands::Gaussians(maker, scenes) if maker == model.maker => scenes,
        stand => return Some(stand),
    };
    let maker = model.maker;
    // Its model failed on a song before it this round: held off.
    if let Err(why) = ask.models.makes(maker) {
        not_now(ask, tried, song, why);
        return None;
    }
    let still = || (ask.still)(song);
    let mut telling = Telling::new(ask, song, &scenes);
    let begun = telling.next(maker);
    let what = format!("{}'s Gaussians", maker.label());
    let made = turn_of(ask, song, (&[model.stage], &what), begun, |_| {
        let made = &mut |s: Splatted<'_>| telling.made(&s);
        ask.models.gaussians(maker, &scenes, &still, made)
    });
    match made {
        Ok(TakenApart::All(took)) => {
            let name = song_name(&song.path);
            for (k, t) in took.iter().enumerate() {
                if let Some(t) = t {
                    let ms = t.as_secs_f64() * 1000.0;
                    crate::trace::note(format_args!("scenes: {name} scene {k}: {what} {ms:.0} ms"));
                }
            }
            (ask.on_drawn)(&song.path);
            after(ask, tried, song, scenes, Some(maker))
        }
        Ok(TakenApart::GivenUp) => None,
        Err(why) => {
            not_now(ask, tried, song, format!("{}'s 3D: {why}", maker.label()));
            None
        }
    }
}

/// `song`'s scenes in 3D as the queue's 3D icon is told of them while a
/// maker makes them: each maker's count, read once as its turn starts
/// ([`scenes::gaussians_told`]), gone up with each scene made, its limits
/// measured then (where they are measured now: [`limits`]), told then
/// with that scene's preview ([`Ask::preview`]): one telling a scene; and
/// the next scene begun told as the queue's caption says it
/// ([`Story::Gaussians`]).
struct Telling<'a> {
    ask: &'a Ask<'a>,
    song: &'a StorySong,
    scenes: &'a Scenes,
    told: GaussiansTold,
}

impl<'a> Telling<'a> {
    /// For `song`'s `scenes`, their counts as they are now.
    fn new(ask: &'a Ask<'a>, song: &'a StorySong, scenes: &'a Scenes) -> Telling<'a> {
        let told = scenes::gaussians_told(scenes);
        Telling {
            ask,
            song,
            scenes,
            told,
        }
    }

    /// The step of `maker`'s next scene, as its count stands (scene 1 of
    /// them where none is made yet); none once every scene has them.
    fn next(&self, maker: Maker) -> Option<Story> {
        let of = self.told.scenes;
        let made = (self.told.made.iter())
            .find(|(name, _)| *name == maker.label())
            .map_or(0, |&(_, n)| n);
        (made < of).then_some(Story::Gaussians(maker, made + 1, of))
    }

    /// The limits of `made` (a scene's Gaussians just kept) measured from
    /// what is in memory, between two pictures of the model's turn (its
    /// working buffers let go), and kept; where they cannot be, why noted
    /// in the trace (measured in the limits' turn after).
    fn measure(&mut self, made: &Splatted<'_>) {
        if self.ask.models.measures().is_err() {
            return;
        }
        let Some(scene) = self.scenes.scenes.get(made.index) else {
            return;
        };
        let (picture, hash) = (&scene.picture, &made.splats.picture);
        let store = &self.ask.places.scenes;
        let subjects = limits::subjects_of(store, picture, hash).unwrap_or_else(|| vec![[0.5; 2]]);
        let started = std::time::Instant::now();
        let what = limits::Measuring {
            maker: made.maker,
            splats: made.splats,
            subjects: &subjects,
        };
        let name = song_name(&self.song.path);
        let measured = (self.ask.models.measure(&what))
            .and_then(|l| limits::keep(made.maker, picture, hash, &l).map(|()| l));
        match measured {
            Ok(limits) => {
                let m = limits::Measured {
                    maker: made.maker,
                    index: made.index,
                    limits,
                    took: started.elapsed(),
                };
                note_measured(&name, &m);
                self.told.measured(m.maker, m.index, m.limits);
            }
            Err(why) => crate::trace::note(format_args!("story: {name}: no limits: {why}")),
        }
    }

    /// `made` (a scene's Gaussians just kept) counted, measured and
    /// previewed, and told; the next scene begun told where one is left.
    fn made(&mut self, made: &Splatted<'_>) {
        self.measure(made);
        let latest = (self.ask.preview)(made).map(|picture| SplatPreview {
            maker: made.maker,
            index: made.index,
            of: made.of,
            picture: Arc::new(picture),
        });
        self.told.made_one(made.maker, latest);
        let path = &self.song.path;
        self.ask.outbox.send(Action::Heard {
            path: path.clone(),
            part: Heard::Gaussians(self.told.clone()),
        });
        if let Some(next) = self.next(made.maker) {
            let part = Heard::Story(next);
            self.ask.outbox.send(Action::Heard {
                path: path.clone(),
                part,
            });
        }
    }
}
