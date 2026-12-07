//! The scenes' turns of a round: their parts taken apart, Flash3D's
//! Gaussians made where only they are owed ([`splat`]), and in research
//! mode SHARP's after them, in a model turn of their own ([`sharp`]).

use super::*;

/// The scenes' models' turn for `song` where its scenes are to be taken
/// apart: finished (told ready, and the song playing's story told of it),
/// each picture taken apart noted in the trace with its time; none where
/// it was given up (what is taken apart kept) or not done now.
pub(super) fn cut(ask: &Ask, tried: &mut Tried, song: &StorySong, stand: Stands) -> Option<Stands> {
    let scenes = match stand {
        Stands::Cut(scenes) => scenes,
        Stands::Splats(scenes) => {
            splat(ask, song, &scenes);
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
    let owed = ask.models.makes_sharp() && scenes::sharp::sharp_owed(&scenes) == Ok(true);
    owed.then_some(Stands::Sharp(scenes))
}

/// SHARP's turn for `song`, its story made, where its scenes' SHARP
/// Gaussians are owed (research mode): made quietly, every song's in one
/// turn after another (the model loaded once a round), the backdrop told of
/// them once kept; where they are not made, why noted in the trace.
pub(super) fn sharp(ask: &Ask, song: &StorySong, stand: Stands) -> Option<Stands> {
    let Stands::Sharp(scenes) = stand else {
        return Some(stand);
    };
    let name = song_name(&song.path);
    let still = || (ask.still)(song);
    ask.models.stages().run(&[Stage::SceneSharp], &name, || {
        let started = Instant::now();
        let made = ask.models.sharp(&scenes, &still);
        match &made {
            Ok(TakenApart::All(took)) => {
                for (k, t) in took.iter().enumerate() {
                    if let Some(t) = t {
                        let ms = t.splats.as_secs_f64() * 1000.0;
                        crate::trace::note(format_args!(
                            "scenes: {name} scene {k}: SHARP {ms:.0} ms"
                        ));
                    }
                }
                (ask.on_drawn)(&song.path);
            }
            Ok(TakenApart::GivenUp) => {}
            Err(why) => {
                crate::trace::note(format_args!("story: {name}: no SHARP Gaussians: {why}"))
            }
        }
        crate::trace::took(
            format_args!("story: {name}: SHARP's Gaussians"),
            started,
            made.is_ok(),
        );
    });
    None
}

/// The scenes' models' turn for `song`, its story made, where its scenes'
/// Gaussians alone are owed: made quietly (the queue shows the story made,
/// not cut again), the backdrop told of them once kept; where they are not
/// made, why noted in the trace (the story stays made).
fn splat(ask: &Ask, song: &StorySong, scenes: &Scenes) {
    let name = song_name(&song.path);
    let still = || (ask.still)(song);
    let store = &ask.places.scenes;
    ask.models.stages().run(&[Stage::Scenes], &name, || {
        let started = Instant::now();
        let made = ask.models.take_apart(scenes, store, &still);
        match &made {
            Ok(TakenApart::All(took)) => {
                for (k, t) in took.iter().enumerate() {
                    if let Some(t) = t {
                        crate::trace::note(format_args!("scenes: {name} scene {k}: {t}"));
                    }
                }
                (ask.on_drawn)(&song.path);
            }
            Ok(TakenApart::GivenUp) => {}
            Err(why) => crate::trace::note(format_args!("story: {name}: no Gaussians: {why}")),
        }
        crate::trace::took(
            format_args!("story: {name}: Gaussians"),
            started,
            made.is_ok(),
        );
    });
}
