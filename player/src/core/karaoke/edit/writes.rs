//! What Edit Mode writes: Save (the draft as the user's work), Audit (the
//! song confirmed correct), Discard (the lyrics as saved put back) and
//! Revert (every edit forgotten).

use super::*;
use crate::work::lyrics::edits::HandWork;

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
    fx.push(Effect::SaveLyricEdits(path, Some(work)));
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

/// Revert: every edit of the song forgotten and Edit Mode off. Where the
/// text as found is at hand, it takes the place of the lyrics, a change as
/// any other (undone in Edit Mode, the edits come back as a draft),
/// written as no edits; else no edits are written, nothing is noted and
/// the song's steps are forgotten (there is nothing to put in their place,
/// nor to undo to). Either way the song is timed again; its labels go with
/// its record.
pub(super) fn revert(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(path) = edit_mode(state).map(|e| e.editor.path.clone()) else {
        return;
    };
    let found = found_text(state, &path).map(|f| Lyrics::clone(f));
    let reverted = found.and_then(|found| edit_mut(state).map(|e| e.editor.revert(found)));
    let said = match reverted {
        Some(before) => {
            changed(state, before);
            "Every edit forgotten: the words as found, timed again (undo in Edit Mode brings them back)"
        }
        None => {
            // Nothing to undo to: the song's steps would put the edits
            // forgotten back over the lyrics found again.
            state.history.forgot(&Item::Lyrics(path.clone()));
            "Every edit forgotten: the words as found, timed again"
        }
    };
    state.karaoke.written.insert(path.clone(), Written::AsFound);
    fx.push(Effect::SaveLyricEdits(path, None));
    close(state);
    state.info(said);
}
