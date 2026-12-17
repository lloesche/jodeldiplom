//! A story's extras, made beside it and never waited on: its moods heard
//! ([`hear_all`]) and its 3D preview drawn ([`ensure_preview`]); each told
//! done or given up ([`emit_extras_done`]).

use super::*;
use crate::work::status::{Extra, Extras};
/// Result of preparing a song's audio for mood hearing ([`to_hear`]).
enum MoodAudio {
    /// Moods already stand on disk.
    Stood,
    /// Audio decoded and ready for CLAP2-S.
    Ready(ToHear),
    /// Could not read folder/moods/audio now.
    Failed,
}

/// The moods of `songs` heard, each still wanted when its turn comes
/// ([`hear`]): the next song's audio read on a thread of its own while this
/// one's is heard on the GPU, so the reading (most of a song's time) does
/// not stand between the songs.
pub(super) fn hear_all(ask: &Ask, songs: &[&StorySong]) {
    let places = ask.places;
    let moods_bit = Extras::of(&[Extra::Moods]);
    std::thread::scope(|scope| {
        let read = |song: &StorySong| {
            let path = song.path.clone();
            std::thread::Builder::new()
                .name("moods reader".into())
                .spawn_scoped(scope, move || to_hear(places, &path))
                .expect("a thread")
        };
        // A cleared queue must also stop the read-ahead decoder.
        let mut next = songs
            .first()
            .filter(|s| (ask.still)(s))
            .map(|&song| read(song));
        for (i, &song) in songs.iter().enumerate() {
            let outcome = next
                .take()
                .map_or(MoodAudio::Failed, |r| r.join().unwrap_or(MoodAudio::Failed));
            next = songs
                .get(i + 1)
                .filter(|s| (ask.still)(s))
                .map(|&song| read(song));
            match outcome {
                MoodAudio::Stood => {
                    emit_extras_done(ask.outbox, &song.path, moods_bit, Extras::NONE);
                }
                MoodAudio::Failed => {
                    emit_extras_done(ask.outbox, &song.path, Extras::NONE, moods_bit);
                }
                MoodAudio::Ready(audio) => {
                    if (ask.still)(song) {
                        hear(ask, song, audio);
                    }
                }
            }
        }
    });
}

/// A song's audio read for its moods ([`to_hear`]).
struct ToHear {
    /// The song's folder.
    folder: PathBuf,
    /// Where the audio came from, for the model log.
    source: &'static str,
    /// The song mono at the model's rate.
    audio: Vec<f32>,
    /// When its reading began.
    started: Instant,
}

/// The audio of the song at `path` for its moods where none stand for it
/// in its folder: its kept stems, else its file.
fn to_hear(places: &Places, path: &Path) -> MoodAudio {
    let name = song_name(path);
    let not_now = |why: String| {
        crate::trace::note(format_args!("moods: {name}: none now: {why}"));
        MoodAudio::Failed
    };
    let Some(folder) = places.songs.folder(path) else {
        return not_now("its file could not be read".into());
    };
    match crate::work::moods::kept(&folder) {
        Ok(Some(_)) => return MoodAudio::Stood,
        Ok(None) => {}
        Err(e) => return not_now(format!("its moods could not be read: {e}")),
    }
    let started = Instant::now();
    let source = match crate::store::stems::is_kept(&folder) {
        true => "its stems",
        false => "its file",
    };
    match crate::work::moods::audio_of(Some(&folder), path) {
        Ok(audio) => MoodAudio::Ready(ToHear {
            folder,
            source,
            audio,
            started,
        }),
        Err(e) => not_now(format!("{source} could not be read: {e}")),
    }
}

/// The moods' turn for `song`, its audio read ([`to_hear`]): heard window
/// by window, each batch told ([`Story::Moods`]); kept with its model log.
/// Emits [`Action::ExtrasDone`] for [`Extra::Moods`] on both success and
/// failure (U2).
fn hear(ask: &Ask, song: &StorySong, read: ToHear) {
    let name = song_name(&song.path);
    let moods_bit = Extras::of(&[Extra::Moods]);
    let not_now = |why: String| {
        crate::trace::note(format_args!("moods: {name}: none now: {why}"));
        emit_extras_done(ask.outbox, &song.path, Extras::NONE, moods_bit);
    };
    let ToHear {
        folder,
        source,
        audio,
        started,
    } = read;
    // Read while the song before was heard: that may have been this same
    // song, queued twice.
    if matches!(crate::work::moods::kept(&folder), Ok(Some(_))) {
        emit_extras_done(ask.outbox, &song.path, moods_bit, Extras::NONE);
        return;
    }
    let of = crate::work::moods::windows(audio.len()).len();
    let begun = Story::Moods(Arc::new(MoodsSoFar::of(0, of, &[])));
    let heard = turn(ask, song, Stage::Moods, Some(begun), |tell| {
        let mut said = |done, of, so_far: &[crate::work::moods::Summary]| {
            tell(Story::Moods(Arc::new(MoodsSoFar::of(done, of, so_far))));
        };
        let mut model = |clips: &[Patches]| ask.models.moods(clips);
        crate::work::moods::listen(&audio, &mut model, &mut said)
    });
    let moods = match heard {
        Ok(moods) => moods,
        Err(e) => return not_now(e),
    };
    let log = crate::work::moods::log_text(&moods, source, started.elapsed());
    crate::work::moods::log(&folder, &log);
    match crate::work::moods::store(&folder, &moods) {
        Ok(()) => emit_extras_done(ask.outbox, &song.path, moods_bit, Extras::NONE),
        Err(e) => not_now(format!("not kept: {e}")),
    }
}

/// Emits [`Action::ExtrasDone`] on `outbox`.
pub(super) fn emit_extras_done(outbox: &Outbox, path: &Path, cleared: Extras, failed: Extras) {
    outbox.send(Action::ExtrasDone {
        path: path.to_path_buf(),
        cleared,
        failed,
    });
}

/// Ensures the fixed-maker cached 3D preview piece (`SCENE_PREVIEW`) is
/// committed in `song`'s folder once 3D is complete, doing zero GPU work when
/// a standing preview already exists, coordinating GPU rendering with
/// [`Stages`] via [`turn_of`], adopting any missing `SCENE_SHARP` /
/// `SCENE_INFINISPLAT` manifests before committing, and emitting
/// [`Action::ExtrasDone`] for [`Extra::ScenePreview`] on every outcome.
pub(super) fn ensure_preview(ask: &Ask, song: &StorySong) {
    let preview_bit = Extras::of(&[Extra::ScenePreview]);
    let Some(folder) = ask.places.songs.folder(&song.path) else {
        emit_extras_done(ask.outbox, &song.path, Extras::NONE, preview_bit);
        return;
    };
    match scenes::preview_standing(&folder) {
        Ok(true) => {
            emit_extras_done(ask.outbox, &song.path, preview_bit, Extras::NONE);
            return;
        }
        Ok(false) => {}
        Err(e) => {
            crate::trace::note(format_args!(
                "story: {}: preview check failed: {e}",
                song_name(&song.path)
            ));
            emit_extras_done(ask.outbox, &song.path, Extras::NONE, preview_bit);
            return;
        }
    }
    let Some(scenes) = ask.places.scenes.scenes_of(&song.path) else {
        emit_extras_done(ask.outbox, &song.path, Extras::NONE, preview_bit);
        return;
    };
    let Some(draw) = ask.preview else {
        emit_extras_done(ask.outbox, &song.path, Extras::NONE, preview_bit);
        return;
    };
    // Adopt missing 3D piece manifests before committing `SCENE_PREVIEW` so
    // `SCENE_PREVIEW` binds to `SCENE_SHARP` / `SCENE_INFINISPLAT` digests and
    // `load_splat_preview` never mislabels a SHARP preview as InfiniSplat.
    let pic_paths: Vec<PathBuf> = scenes.scenes.iter().map(|s| s.picture.clone()).collect();
    for maker in Maker::ALL {
        if crate::store::pieces::commit::absent(&folder, maker.piece()).unwrap_or(false) {
            let _ = scenes::kept::commit_gaussians(maker, &folder, &pic_paths);
        }
    }
    let committed = turn_of(ask, song, (&[], "preview"), None, |_| {
        let Some(preview) = scenes::fixed_preview(&scenes, draw) else {
            return Err("preview renderer unavailable".to_owned());
        };
        match scenes::commit_preview(&folder, &preview.picture) {
            Ok(true) => Ok(()),
            Ok(false) => Err("pictures manifest missing".to_owned()),
            Err(e) => Err(e.to_string()),
        }
    });
    match committed {
        Ok(()) => emit_extras_done(ask.outbox, &song.path, preview_bit, Extras::NONE),
        Err(why) => {
            crate::trace::note(format_args!(
                "story: {}: preview not committed: {why}",
                song_name(&song.path)
            ));
            emit_extras_done(ask.outbox, &song.path, Extras::NONE, preview_bit);
        }
    }
}
