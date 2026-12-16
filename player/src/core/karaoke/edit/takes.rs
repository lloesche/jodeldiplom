//! The song's automatic takes: chosen in Settings, read in the background as
//! Edit Mode comes on, and shown in the draft's place in it, read only (B).
//! Only a worker-validated answer can supply the initial timing. Archived
//! outputs always require a user action.
use super::*;
use crate::core::karaoke::TakeName;
use labels::Label;

/// What Edit Mode reads of its song in the background as it comes on
/// ([`Effect::LyricVersions`]): the automatic takes kept, the labels its
/// record holds, and its timing as detected (what Revert shows).
#[derive(Clone, Debug, PartialEq)]
pub struct Read {
    /// The song.
    pub path: PathBuf,
    /// The read's number: only the last one asked is taken.
    pub id: u64,
    /// The takes kept, or why they could not be read.
    pub takes: Result<Vec<Arc<Lyrics>>, String>,
    /// The labels of its record (`None`: it cannot be read now).
    pub labels: Option<Vec<Label>>,
    /// Its timing as the player detected it, kept apart from the edits
    /// ([`crate::work::lyrics::detected`]), or why it could not be
    /// read.
    pub detected: Result<Arc<Lyrics>, String>,
}

/// Queue a background read of the song's saved takes.
pub(crate) fn request_read(state: &mut State, path: PathBuf, fx: &mut Vec<Effect>) {
    state.karaoke.take_serial += 1;
    let id = state.karaoke.take_serial;
    state.karaoke.take_reads.insert(path.clone(), id);
    fx.push(Effect::ReadTakes(path, id));
}

/// Queue a background read of the song's saved takes if its lyrics are loaded,
/// no takes are cached yet, and no read is already in flight.
pub(crate) fn ensure_read(state: &mut State, path: &Path, fx: &mut Vec<Effect>) {
    let found = matches!(
        state.karaoke.lyrics.get(path),
        Some(SongLyrics::Found { .. })
    );
    if found
        && !state.karaoke.takes.contains_key(path)
        && !state.karaoke.take_reads.contains_key(path)
    {
        request_read(state, path.to_path_buf(), fx);
    }
}

/// Saved takes loaded for the current song, if any.
pub(crate) fn current(state: &State) -> Option<&[Arc<Lyrics>]> {
    let path = song_path(state)?;
    state.karaoke.takes.get(path).map(Vec::as_slice)
}

/// The active take's index among the current song's saved takes (0 when not
/// loaded or not present).
pub(crate) fn active_index(state: &State) -> usize {
    let Some(path) = song_path(state) else {
        return 0;
    };
    let Some(SongLyrics::Found { shown, .. }) = state.karaoke.lyrics.get(path) else {
        return 0;
    };
    let active = TakeName::of(shown);
    state
        .karaoke
        .takes
        .get(path)
        .and_then(|items| items.iter().position(|l| TakeName::of(l) == active))
        .unwrap_or(0)
}

pub(crate) fn takes(state: &mut State, path: PathBuf, mut items: Vec<Arc<Lyrics>>) {
    let Some(SongLyrics::Found { lyrics, shown, .. }) = state.karaoke.lyrics.get(&path) else {
        return;
    };
    // Lyrics confirmed by hand are a take of their own, whoever timed
    // what they corrected.
    let by_hand = lyrics.timing.origin.hand().is_some();
    let active = if by_hand { lyrics } else { shown };
    let origin = &active.timing.origin;
    let new = by_hand
        || (origin.aligner().is_some() && !items.iter().any(|l| l.timing.origin == *origin));
    if new && (!on(state) || by_hand) {
        items.insert(0, active.clone());
    }
    state.karaoke.takes.insert(path.clone(), items);
    if !on(state) && !state.karaoke.written.contains_key(&path) {
        if let Some(&wanted) = state.karaoke.chosen_takes.get(&path) {
            if let Some(choice) = state
                .karaoke
                .takes
                .get(&path)
                .and_then(|list| list.iter().find(|l| TakeName::of(l) == wanted))
                .cloned()
            {
                set_shown(state, &path, choice);
            }
        }
    }
}

/// Outcome of choosing a saved take for the current song in Settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChooseOutcome {
    /// Take applied.
    Chosen,
    /// Blocked by pending or failed Edit Mode writes for this song.
    BlockedByEdits,
    /// No current song, Edit Mode active, or takes not loaded / index invalid.
    Unavailable,
}

/// Switch the current song's displayed take to `index` in its loaded takes.
pub(crate) fn choose(state: &mut State, index: usize) -> ChooseOutcome {
    if on(state) {
        return ChooseOutcome::Unavailable;
    }
    let Some(path) = song_path(state).map(Path::to_path_buf) else {
        return ChooseOutcome::Unavailable;
    };
    if state.karaoke.written.contains_key(&path) {
        return ChooseOutcome::BlockedByEdits;
    }
    let Some(choice) = state
        .karaoke
        .takes
        .get(&path)
        .and_then(|items| items.get(index))
        .cloned()
    else {
        return ChooseOutcome::Unavailable;
    };
    state
        .karaoke
        .chosen_takes
        .insert(path.clone(), TakeName::of(&choice));
    set_shown(state, &path, choice);
    ChooseOutcome::Chosen
}

/// Edit Mode's background read answered ([`Read`]): taken where it is the
/// one Edit Mode on the song waits for (another dropped). The takes, the
/// one the draft is first among them put last; the labels, where they are
/// not known yet ([`labels::Labels::read`]: a write in flight or failed, or an
/// undo, has them); the timing detected, kept for Revert.
pub(crate) fn read(state: &mut State, r: Read) {
    let Some(e) =
        edit_mut(state).filter(|e| e.editor.path == r.path && e.takes == Takes::Reading(r.id))
    else {
        return;
    };
    e.labels.read(r.labels);
    // Unless read again since (as Revert was asked).
    if e.detected_read == r.id {
        e.detected = Some(r.detected);
    }
    let items = match r.takes {
        Ok(items) => items,
        Err(why) => {
            e.takes = Takes::Read(Vec::new());
            return state.info(why);
        }
    };
    let mut versions = items.clone();
    if versions.len() > 1
        && !e.editor.unsaved()
        && e.editor.lyrics.timing.origin.aligner().is_some()
        && versions[0].timing.origin == e.editor.lyrics.timing.origin
    {
        versions.rotate_left(1);
    }
    e.takes = Takes::Read(versions);
    e.showing = Showing::Draft;
    show(state);
    takes(state, r.path, items);
}

/// The draft shown again in place of the take shown (if one is).
pub(super) fn show_draft(state: &mut State) {
    let Some(e) = edit_mut(state) else {
        return;
    };
    if std::mem::take(&mut e.showing) == Showing::Draft {
        return;
    }
    let path = e.editor.path.clone();
    let draft = Arc::new(e.editor.lyrics.clone());
    set_shown(state, &path, draft);
}

/// A and B: idle, its takes read, the first take shown in the draft's
/// place (or the draft again, a take shown); `next`: the take after the
/// one shown.
pub(super) fn compare(state: &mut State, next: bool) {
    let Some(e) =
        edit_mut(state).filter(|e| !e.takes().is_empty() && matches!(e.doing, Doing::Idle))
    else {
        return;
    };
    let index = match (e.showing, next) {
        (Showing::Take(_), false) => return show_draft(state),
        (Showing::Take(i), true) => (i + 1) % e.takes().len(),
        (Showing::Draft, true) => 1 % e.takes().len(),
        (Showing::Draft, false) => 0,
    };
    e.showing = Showing::Take(index);
    let path = e.editor.path.clone();
    let take = e.takes()[index].clone();
    set_shown(state, &path, take);
}
