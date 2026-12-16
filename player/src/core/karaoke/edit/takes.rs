//! The song's versions in Edit Mode: its automatic takes, read in the
//! background as Edit Mode comes on, listed after the draft in the band's
//! list ([`toggle_list`], its keys [`key`]); one chosen is shown in the
//! draft's place, read only ([`show_version`]), until the draft is chosen
//! again or Use this makes it the draft ([`use_shown`]).
use super::*;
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
    let mut versions = match r.takes {
        Ok(items) => items,
        Err(why) => {
            e.takes = Takes::Read(Vec::new());
            return state.info(why);
        }
    };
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

/// The versions' list (the band's button): opened, idle, on the version
/// shown; closed where it is open.
pub(super) fn toggle_list(state: &mut State) {
    let Some(e) = edit_mut(state) else {
        return;
    };
    let idle = matches!(e.doing, Doing::Idle);
    e.list = match e.list {
        None if idle => Some(e.showing.entry()),
        _ => None,
    };
}

/// The keys on the versions' list while it is open: `↑` `↓` through it,
/// `enter` shows the version they are on, `esc` closes it; whether `op`
/// was the list's.
pub(super) fn key(state: &mut State, op: Op) -> bool {
    let Some(e) = edit_mut(state) else {
        return false;
    };
    let Some(cursor) = e.list else {
        return false;
    };
    // The draft, then each take.
    let last = e.takes().len();
    match op {
        Op::Up => e.list = Some(cursor.saturating_sub(1)),
        Op::Down => e.list = Some((cursor + 1).min(last)),
        Op::Open => show_version(state, Showing::of_entry(cursor)),
        Op::Back => e.list = None,
        _ => return false,
    }
    true
}

/// The versions' list closes while Edit Mode does anything but wait (a
/// word or a label held, a text written, a question asked).
pub(super) fn settle_list(state: &mut State) {
    if let Some(e) = edit_mut(state).filter(|e| !matches!(e.doing, Doing::Idle)) {
        e.list = None;
    }
}

/// A version chosen from the list, idle: the draft, or a take in its place,
/// read only; the list closes.
pub(super) fn show_version(state: &mut State, which: Showing) {
    let Some(e) = edit_mut(state).filter(|e| matches!(e.doing, Doing::Idle)) else {
        return;
    };
    e.list = None;
    let take = match which {
        Showing::Draft => return show_draft(state),
        Showing::Take(i) => match e.takes().get(i) {
            Some(take) => Arc::clone(take),
            None => return,
        },
    };
    e.showing = which;
    let path = e.editor.path.clone();
    set_shown(state, &path, take);
}

/// Use this, idle with a take shown: that take made the draft
/// ([`crate::core::lyric_edit::LyricEditor::replace`]), a change as any
/// other (one step: undone, the draft as it was comes back), not saved
/// until Save; the draft shown again.
pub(super) fn use_shown(state: &mut State) {
    let Some(e) = edit_mut(state).filter(|e| matches!(e.doing, Doing::Idle)) else {
        return;
    };
    let Showing::Take(i) = e.showing else {
        return;
    };
    let Some(take) = e.takes().get(i).cloned() else {
        return;
    };
    e.showing = Showing::Draft;
    e.list = None;
    match e.editor.replace(&take) {
        Some(before) => changed(state, before),
        None => show(state),
    }
}
