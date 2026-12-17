//! What the pointer and the keys do to the words in Edit Mode: a word
//! pressed, held and dragged in time or in pitch, let go of (a click, a
//! second soon after writing it), a line pressed, a text kept, the word
//! selected taken out. Each change passes through [`changed`].

use super::*;
/// `delete`: the word selected taken out, a change.
pub(super) fn delete(state: &mut State) {
    let Some(edit) = edit_mut(state) else {
        return;
    };
    if let Some(before) = edit.editor.apply(Change::DeleteWord) {
        changed(state, before);
    }
}

/// The `word`th word of the `line`th line with words as the game's notes
/// have it (where they are the song at `path`'s): its pitch at its start
/// and its end in the song's own key, and the hundredths of a semitone from
/// the lane's middle to its top at its first note.
fn notes_at(
    state: &State,
    path: &Path,
    (line, word): (usize, usize),
) -> Option<((f64, f64), Option<f64>)> {
    let singing = &state.karaoke.singing;
    if !singing.is_of(path) {
        return None;
    }
    let own = SEMITONE * f64::from(singing.shift());
    let lines = &singing.notes.lines;
    let mut notes = (lines.get(line)?.notes.iter().enumerate()).filter(|(_, n)| n.word == word);
    let (k, first) = notes.next()?;
    let last = notes.next_back().map_or(first, |(_, n)| n);
    let reach = singing.notes.lane_reach(line, k);
    Some(((first.cents - own, last.cents - own), reach))
}

/// A press on a word's `part`: it is selected and held (on the song Edit
/// Mode is on only).
pub(super) fn hold(state: &mut State, (line, word): (usize, usize), part: Part) {
    if !on_its_song(state) {
        return;
    }
    let Some(edit) = edit_mode(state) else {
        return;
    };
    let Some(at) = edit.editor.sung_word(line, word) else {
        return;
    };
    let path = edit.editor.path.clone();
    let own = edit.editor.lyrics[at].edit.pitch;
    let notes = notes_at(state, &path, (line, word));
    let Some(edit) = edit_mut(state) else {
        return;
    };
    edit.editor.select(at);
    edit.doing = Doing::Held(Holding::Word(Held {
        word: at,
        part,
        from: edit.editor.lyrics.clone(),
        pitch: own.or(notes.map(|n| n.0)),
        reach: notes.and_then(|n| n.1),
        across: None,
    }));
}

/// `cents` on whole semitones.
fn semitone(cents: f64) -> f64 {
    (cents / SEMITONE).round() * SEMITONE
}

/// The word held, its part dragged `secs` later across or `up` of the
/// lane higher from where it was pressed (whichever way it first went:
/// `across`): its times or its pitch as the press found them, changed by as
/// much (its middle by whole semitones, an end onto one, the other end as
/// it was); shown at once, a change once let go of. Up and down does
/// nothing to a word with no pitch scale on the lane.
pub(super) fn drag(state: &mut State, (secs, up): (f64, f64), across: bool) {
    let Some(edit) = edit_mut(state) else {
        return;
    };
    let Doing::Held(Holding::Word(held)) = &mut edit.doing else {
        return;
    };
    let change = if *held.across.get_or_insert(across) {
        Change::nudge(held.part, secs)
    } else {
        let (Some((a, b)), Some(reach)) = (held.pitch, held.reach) else {
            return;
        };
        let cents = up * reach;
        // Moved by no whole semitone (a wobble): as it was, no change.
        let (a2, b2) = match held.part {
            Part::Middle => (a + semitone(cents), b + semitone(cents)),
            Part::Start if semitone(a + cents) != semitone(a) => (semitone(a + cents), b),
            Part::End if semitone(b + cents) != semitone(b) => (a, semitone(b + cents)),
            Part::Start | Part::End => (a, b),
        };
        if (a2, b2) == (a, b) {
            edit.editor.lyrics = held.from.clone();
            show(state);
            return;
        }
        Change::Pitch(Some((a2, b2)))
    };
    edit.editor.drag(&held.from, change);
    show(state);
}

/// The word held let go of: a drag is one change; a click (it never
/// moved), a second soon after on the same word, writes it.
pub(super) fn drop_held(state: &mut State) {
    let now = state.now_ms;
    let Some(edit) = edit_mut(state) else {
        return;
    };
    let held = match std::mem::take(&mut edit.doing) {
        Doing::Held(Holding::Word(held)) => held,
        other => {
            edit.doing = other;
            return;
        }
    };
    if held.across.is_some() {
        if edit.editor.lyrics != held.from {
            changed(state, held.from);
        }
        return;
    }
    if edit.clicked.press(Target::Word(held.word), now) {
        let text = edit.editor.lyrics[held.word].text.clone();
        edit.doing = Doing::Writing(Writing::of(Target::Word(held.word), text));
    }
}

/// A press on the `sung`th line with words under the lane: a second soon
/// after writes it.
pub(super) fn press_line(state: &mut State, sung: usize) {
    if !on_its_song(state) {
        return;
    }
    let now = state.now_ms;
    let Some(edit) = edit_mut(state) else {
        return;
    };
    let Some(line) = sung_line(&edit.editor.lyrics, sung) else {
        return;
    };
    if edit.clicked.press(Target::Line(line), now) {
        let text = edit.editor.lyrics.lines[line].text();
        edit.doing = Doing::Writing(Writing::of(Target::Line(line), text));
    }
}

/// What was written kept: the word's text (none takes it out, several
/// put the rest in after it) or the line's, a change; of a word dropped
/// from the stretch marked, placed over it as written
/// ([`super::stretch::keep`]).
pub(super) fn keep(state: &mut State) {
    let Some(edit) = edit_mut(state) else {
        return;
    };
    let Writing {
        target,
        text,
        dropped,
    } = match std::mem::take(&mut edit.doing) {
        Doing::Writing(writing) => writing,
        other => {
            edit.doing = other;
            return;
        }
    };
    if let Some(dropped) = dropped {
        return super::stretch::keep(state, text, *dropped);
    }
    let (at, change) = match target {
        Target::Word(at) => (at, Change::ReplaceWord(text)),
        Target::Line(line) => (WordAt { line, word: 0 }, Change::ReplaceLine(text)),
    };
    edit.editor.select(at);
    if let Some(before) = edit.editor.apply(change) {
        changed(state, before);
    }
}

/// What was written left, the text as it was; a word dropped from the
/// stretch marked taken away again, the draft exactly as before the drop
/// ([`super::stretch::undrop`]).
pub(super) fn cancel(state: &mut State) {
    let Some(edit) = edit_mut(state) else {
        return;
    };
    match std::mem::take(&mut edit.doing) {
        Doing::Writing(Writing {
            dropped: Some(dropped),
            ..
        }) => super::stretch::undrop(state, dropped.before),
        Doing::Writing(_) => {}
        other => edit.doing = other,
    }
}
