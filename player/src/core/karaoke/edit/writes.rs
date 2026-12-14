//! What Edit Mode writes: Save (the draft as the user's work), Audit (the
//! song confirmed correct), Discard (the lyrics as saved put back) and
//! Revert (every edit forgotten: the song as detected).

use super::*;
use crate::work::lyrics::edits::{EditsWrite, HandWork};

/// The whole draft as shown written, confirmed by hand as `hand` (saved, or
/// audited), correcting the aligner that timed it, with its labels where
/// they were read: as it is (nothing it shows changes; the song's record
/// keeps what is confirmed of it), saved. Saved only with something not
/// saved; audited only with nothing and every sung word timed (the
/// caller's to ask). Whether it was written. Only Revert forgets it.
pub(super) fn write(state: &mut State, fx: &mut Vec<Effect>, hand: Hand) -> bool {
    let Some(e) =
        (state.karaoke.edit.as_deref_mut()).filter(|e| hand == Hand::Audited || e.unsaved())
    else {
        return false;
    };
    if !crate::core::lyric_edit::ready(&e.editor.lyrics) {
        return false;
    }
    let path = e.editor.path.clone();
    let timing = &mut e.editor.lyrics.timing;
    timing.origin = timing.origin.confirmed(hand);
    timing.detail = jodel_lyrics::Detail::Words;
    e.editor.saved_now();
    e.labels.saved_now();
    let lyrics = e.editor.lyrics.clone();
    let labels = e.labels.written();
    state.karaoke.take_serial += 1;
    let work = HandWork {
        lyrics,
        labels,
        serial: state.karaoke.take_serial,
    };
    let shown = Arc::new(work.lyrics.clone());
    let pending = Written::Edits {
        work: work.clone(),
        kept: false,
    };
    state.karaoke.written.insert(path.clone(), pending);
    set_shown(state, &path, shown);
    fx.push(Effect::SaveLyricEdits(path, EditsWrite::Keep(work)));
    true
}

/// Save: the edits written as the user's work ([`write`]), said. Asked on
/// leaving, Edit Mode goes; else a question is answered.
pub(super) fn save(state: &mut State, fx: &mut Vec<Effect>) {
    let leaving = edit_mode(state).is_some_and(|e| e.asking() == Some(Ask::Leave));
    if write(state, fx, Hand::Saved) {
        state.info("Saving your edits");
    } else {
        state.info("Nothing to save");
    }
    if leaving {
        close(state);
    } else {
        idle_from(state, |d| matches!(d, Doing::Asking(_)));
    }
}

/// Audit: the song, nothing unsaved, confirmed correct and written so
/// ([`write`]), said; refused (and said) while a word sung has no times.
pub(super) fn audit(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(e) = edit_mode(state).filter(|e| matches!(e.doing, Doing::Idle)) else {
        return;
    };
    if e.unsaved() {
        return state.info("Save your edits before the audit");
    }
    let lost = e.editor.lyrics.untimed();
    if lost > 0 {
        let words = if lost == 1 { "word is" } else { "words are" };
        return state.info(format!(
            "Not audited: {lost} sung {words} not timed (no times, or none of any length). Time them, or mark them not to be sung"
        ));
    }
    if write(state, fx, Hand::Audited) {
        state.info("Saving the audit");
    }
}

/// Discard: the lyrics and the labels as saved put back (each a change:
/// undone, the edits come back as a draft), Edit Mode off.
pub(super) fn discard(state: &mut State) {
    let Some(edit) = edit_mut(state) else {
        return;
    };
    let saved = edit.editor.saved.clone();
    let before = std::mem::replace(&mut edit.editor.lyrics, saved);
    edit.editor.selected = None;
    if before != edit.editor.lyrics {
        changed(state, before);
    }
    labels::discard(state);
    close(state);
}

/// Revert asked: the question, and the song's timing as detected read
/// again meanwhile ([`Effect::ReadDetected`]: one that landed since Edit
/// Mode came on is the one Revert shows).
pub(super) fn ask_revert(state: &mut State, fx: &mut Vec<Effect>) {
    state.karaoke.take_serial += 1;
    let id = state.karaoke.take_serial;
    let Some(e) = edit_mut(state) else {
        return;
    };
    let path = e.editor.path.clone();
    e.detected_read = id;
    // The read decides: one before it (since overtaken) is never used.
    e.detected = None;
    set_doing(state, Doing::Asking(Ask::Revert));
    fx.push(Effect::ReadDetected(path, id));
}

/// The song's timing as detected read again ([`ask_revert`]): kept for
/// Revert where Edit Mode is still on that song and it is the read last
/// asked (`id`: an older one is dropped).
pub(crate) fn detected_read(
    state: &mut State,
    (path, id): (&Path, u64),
    detected: Result<Arc<Lyrics>, String>,
) {
    let ours = |e: &&mut EditMode| e.editor.path == path && e.detected_read == id;
    if let Some(e) = edit_mut(state).filter(ours) {
        e.detected = Some(detected);
    }
}

/// Revert: every edit of the song forgotten, and no labels theirs, a
/// change as any other (undo brings the edits back as a draft), written as
/// no edits (the record set aside). The song's timing as the player
/// detected it (kept apart from the edits: [`super::takes::Read::detected`],
/// read again as Revert was asked) takes the place of the lyrics at once,
/// and nothing is timed for it. Where none can be read, the words as found
/// take their place (where they are at hand) and are timed again, as the
/// song is looked up after the write, said. Edit Mode, Inspect and its
/// zoom stay as they are.
pub(super) fn revert(state: &mut State, fx: &mut Vec<Effect>) {
    idle_from(state, |d| matches!(d, Doing::Asking(_)));
    let Some(e) = edit_mode(state) else {
        return;
    };
    let path = e.editor.path.clone();
    let (detected, said) = match &e.detected {
        Some(Ok(detected)) => (
            Some(Arc::clone(detected)),
            "Every edit forgotten: the song as detected (undo brings the edits back)".to_owned(),
        ),
        Some(Err(why)) => (None, format!(
            "Every edit forgotten: {why}, so the words as found are timed again (undo brings the edits back)"
        )),
        None => (None, "Every edit forgotten: its detected timing is not read yet, so the words as found are timed again (undo brings the edits back)".to_owned()),
    };
    state.karaoke.take_serial += 1;
    let serial = state.karaoke.take_serial;
    let Some(before) = before_revert(state, &path, serial).map(Box::new) else {
        return;
    };
    // In the edits' place: as detected, else the words as found.
    let instead = detected
        .clone()
        .or_else(|| found_text(state, &path).cloned());
    if let Some(instead) = instead {
        if let Some(before) = edit_mut(state).map(|e| e.editor.revert(Lyrics::clone(&instead))) {
            changed(state, before);
        }
        // The song as answered is no longer the user's edits.
        if let Some(SongLyrics::Found { lyrics, .. }) = state.karaoke.lyrics.get_mut(&path) {
            *lyrics = instead;
        }
    }
    labels::forget(state);
    let k = &mut state.karaoke;
    let lands = match detected {
        Some(_) => Lands::ByAck,
        None => Lands::ByAnswer,
    };
    k.written
        .insert(path.clone(), Written::Reverted { before, lands });
    fx.push(Effect::SaveLyricEdits(
        path,
        EditsWrite::Forget { serial, detected },
    ));
    show(state);
    state.info(said);
}

/// How the song at `path` is before a Revert numbered `serial` asked now
/// (Edit Mode on it): its lyrics as answered, and what its record holds as
/// Edit Mode saved it; with a save failed or not yet kept, as last
/// answered (its labels not known), that save kept to put back (and
/// whether it is kept meanwhile: [`BeforeRevert::kept`]). Over a Revert
/// still waiting, that one's before carried forward (it may never have
/// been written), this one's own kept for when that one lands
/// ([`BeforeRevert::prior`]).
fn before_revert(state: &State, path: &Path, serial: u64) -> Option<BeforeRevert> {
    let answered = match state.karaoke.lyrics.get(path) {
        Some(SongLyrics::Found { lyrics, .. }) => Some(Arc::clone(lyrics)),
        _ => None,
    };
    let e = edit_mode(state).filter(|e| e.editor.path == path)?;
    let (mut saved, mut labels) = (e.editor.saved.clone(), e.labels.saved());
    let written = state.karaoke.written.get(path);
    let (failed, kept) = match written {
        Some(Written::Failed(work)) => (Some(work.clone()), false),
        Some(Written::Edits { work, kept }) => (Some(work.clone()), *kept),
        _ => (None, false),
    };
    if failed.is_some() && !kept {
        if let Some(answered) = &answered {
            saved = Lyrics::clone(answered);
        }
        labels = None;
    }
    let own = BeforeRevert {
        serial,
        answered,
        saved,
        labels,
        failed,
        kept,
        prior: None,
    };
    Some(match written {
        Some(Written::Reverted { before, .. }) => BeforeRevert {
            serial,
            prior: Some((before.serial, Box::new(own))),
            ..BeforeRevert::clone(before)
        },
        _ => own,
    })
}

/// Revert's write for `path` failed ([`crate::core::karaoke::lyrics_written`]):
/// Edit Mode on that song told what it had saved before, the lyrics and
/// the labels (`before`); the song shows its draft (as Revert left it, to
/// save or undo).
pub(crate) fn revert_failed(state: &mut State, path: &Path, before: &BeforeRevert) {
    let Some(e) = edit_mut(state).filter(|e| e.editor.path == path) else {
        return;
    };
    e.editor.saved = before.saved.clone();
    e.labels.revert_failed(before.labels.clone());
    show(state);
}

/// The answer that lands a Revert without the song's timing as detected
/// ([`Lands::ByAnswer`]): Edit Mode on that song, its draft still the
/// edits (the words as found were not at hand as it was asked), takes
/// `answered` in their place, a change as any other.
pub(crate) fn reverted_again(state: &mut State, path: &Path, answered: &Arc<Lyrics>) {
    let edits = |e: &EditMode| e.editor.saved.timing.origin.hand().is_some();
    if !edit_mode(state).is_some_and(|e| e.editor.path == path && edits(e)) {
        return;
    }
    if let Some(before) = edit_mut(state).map(|e| e.editor.revert(Lyrics::clone(answered))) {
        changed(state, before);
    }
}
