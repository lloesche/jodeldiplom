//! The play queue: what goes into it from the browser (a file, a folder
//! walked, a playlist read) and how; its rows removed and moved; the
//! queues saved as playlists. Every change the user makes passes through
//! [`edit`]: made here at once and in the engine, and a step of the
//! queue's history; an undo or a redo lays the step's queue over the queue
//! as it plays now and asks the engine for it ([`put_back`]).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_playback::Command;

use crate::browser::{self, EntryKind};
use crate::core::browse::{self, browser_rows, row_entry, Row};
use crate::core::history::Snapshot;
use crate::core::keymap::{self, Context, Op};
use crate::core::play_gate;
use crate::core::{Effect, ListKind, Placing, Screen, Side, State, WalkPurpose};

mod edit;
mod undo;

pub(crate) use edit::Edit;
use undo::Order;

fn tracks(n: usize) -> &'static str {
    if n == 1 {
        "track"
    } else {
        "tracks"
    }
}

/// Plays the browser's file at row `row` with its whole folder (or all
/// search results) queued around it. Returns `true` when playback started
/// immediately (not held waiting for preparation).
pub(crate) fn play_browser_from(state: &mut State, row: usize, fx: &mut Vec<Effect>) -> bool {
    let rows = browser_rows(state);
    let Some(first) = rows.get(row).and_then(|&r| row_entry(state, r)) else {
        return false;
    };
    let first = first.path.clone();
    // The whole folder (or all search results), unfiltered, so a filter
    // only picks where to start; playing starts at the file, and previous
    // goes back to the songs before it.
    let pool: Vec<PathBuf> = if state.browser.search.is_some() {
        rows.iter()
            .filter_map(|&r| row_entry(state, r))
            .filter(|e| e.kind == EntryKind::File)
            .map(|e| e.path.clone())
            .collect()
    } else {
        state
            .browser
            .entries
            .iter()
            .filter(|e| e.kind == EntryKind::File)
            .map(|e| e.path.clone())
            .collect()
    };
    let (paths, at) = match pool.iter().position(|p| *p == first) {
        Some(at) => (pool, at),
        None => (vec![first], 0),
    };
    edit(state, Edit::Load { paths, start: at }, fx);
    play_gate::play(state, at, fx)
}

/// Play with nothing playing or paused: the queue from its current track,
/// else the browser's file selected with its folder.
pub(crate) fn play_stopped(state: &mut State, fx: &mut Vec<Effect>) {
    if !state.queue.paths.is_empty() {
        let index = state
            .pending_play
            .as_ref()
            .map(|p| p.index)
            .or(state.queue.current)
            .unwrap_or(0);
        play_gate::play(state, index, fx);
    } else if browse::selected_entry(state).is_some_and(|e| e.kind == EntryKind::File) {
        play_browser_from(state, state.browser.cursor, fx);
    } else {
        let enter = keymap::hint(Context::List, Op::Open);
        state.info(format!("Nothing to play: pick a file and press {enter}"));
    }
}

/// Puts `paths` where `how` says: after the queue; after it, playing the
/// first; or in its place, playing from `start`. `name` is what they are,
/// for the message.
fn place(
    state: &mut State,
    paths: Vec<PathBuf>,
    start: usize,
    how: Placing,
    name: &str,
    fx: &mut Vec<Effect>,
) {
    let n = paths.len();
    match how {
        Placing::Append => {
            edit(state, Edit::Enqueue(paths), fx);
            state.info(format!("Queued {name} ({n} {})", tracks(n)));
        }
        Placing::AppendPlay => {
            let at = state.queue.paths.len();
            edit(state, Edit::Enqueue(paths), fx);
            if play_gate::play(state, at, fx) {
                state.info(format!("Queued and playing {name}"));
            }
        }
        Placing::Replace => {
            edit(state, Edit::Load { paths, start }, fx);
            state.queue.cursor = start;
            if play_gate::play(state, start, fx) {
                state.info(format!(
                    "Playing {name} ({n} {}, in place of the queue)",
                    tracks(n)
                ));
            }
        }
    }
}

/// The song heard, by its row in the queue (none while nothing plays).
fn heard(state: &State) -> Option<usize> {
    state
        .queue
        .current
        .filter(|_| state.playing.track.is_some())
}

/// The queue as it is now, as the history keeps it, `current` the row
/// heard: the songs shared with the last snapshot while they are the same
/// (a step's end is the next one's start).
fn snapshot(state: &mut State, current: Option<usize>) -> Snapshot {
    let q = &mut state.queue;
    let paths = match &q.shared {
        Some(shared) if **shared == q.paths => Arc::clone(shared),
        _ => Arc::clone(q.shared.insert(Arc::new(q.paths.clone()))),
    };
    Snapshot::Queue { paths, current }
}

/// Every change the user makes to the queue: made here at once (the rows,
/// the song heard's row) and sent to the engine, its answer counted in
/// `pending`, and noted in the history (a step of the queue's with the
/// action's other changes, or of the gesture going on: a drag, a key held).
pub(crate) fn edit(state: &mut State, edit: Edit, fx: &mut Vec<Effect>) {
    let heard_before = heard(state);
    let before = snapshot(state, heard_before);
    let q = &mut state.queue;
    edit.apply(&mut q.paths);
    let rows = q.paths.len();
    q.current = edit.heard_after(q.current, rows);
    q.pending += 1;
    if let Some(track) = state.playing.track.as_mut() {
        if let Some(row) = edit.row_after(track.index) {
            track.index = row;
        }
    }
    state.hold_for = state.hold_for.and_then(|row| edit.row_after(row));
    state.verify.bump_bg_epoch();
    play_gate::queue_edited(state, &edit);
    play_gate::sync_hold(state, fx);
    // The row the edit has heard next, whether or not anything plays yet (a
    // queue replaced while stopped is played from its start).
    let after = snapshot(state, edit.heard_after(heard_before, rows));
    state.history.note(before, after);
    fx.push(Effect::Engine(edit.command()));
}

/// A queue as the history kept it (`to`: its songs and the row heard then)
/// put back over the queue as it plays now, `from` the step's other end
/// ([`undo::put_back`]: the songs played stay before the one heard, which
/// plays on; the songs that were to come are to come): the rows here that
/// list at once, the engine asked for it, its answer counted in `pending`
/// and taken as the queue when it comes. The cursor goes to the first row
/// that changes.
pub(crate) fn put_back(
    state: &mut State,
    (to, to_heard): (&[PathBuf], Option<usize>),
    (from, from_heard): (&[PathBuf], Option<usize>),
    fx: &mut Vec<Effect>,
) {
    let order = |songs, heard| Order { songs, heard };
    let now = order(&state.queue.paths[..], heard(state));
    let (list, row) = undo::put_back(order(to, to_heard), order(from, from_heard), now);
    let q = &mut state.queue;
    let first = (0..list.len().max(q.paths.len())).find(|&i| list.get(i) != q.paths.get(i));
    q.paths.clone_from(&list);
    q.current = row;
    q.pending += 1;
    if let (Some(track), Some(row)) = (state.playing.track.as_mut(), row) {
        track.index = row;
    }
    if state.hold_for.is_some() {
        state.hold_for = row;
    }
    if let Some(first) = first {
        browse::set_cursor(state, Side::Queue, first);
    }
    state.verify.bump_bg_epoch();
    play_gate::sync_queue(state);
    play_gate::sync_hold(state, fx);
    fx.push(Effect::Engine(Command::Arrange(list)));
}

/// A new engine: the answers of the old one's will not come. The queue
/// loaded into it (the rows here: every edit and arrangement sent), unless
/// it is empty, that load counted as the only answer awaited
/// ([`crate::core::key::for_new_engine`] sends it first).
pub(crate) fn for_new_engine(state: &mut State) -> Option<Command> {
    let q = &mut state.queue;
    q.pending = usize::from(!q.paths.is_empty());
    (!q.paths.is_empty()).then(|| Command::Load(q.paths.clone()))
}

/// The row here of a song the engine started at its row `index`: while
/// changes made here are unanswered (`pending`), the engine's rows may be
/// from before them, so the row of its path nearest `index` (the earlier of
/// two as near); `index` where the rows are the engine's, or do not hold
/// the path.
pub(crate) fn started_row(state: &State, index: usize, path: &Path) -> usize {
    let q = &state.queue;
    if q.pending == 0 || q.paths.get(index).is_some_and(|p| p == path) {
        return index;
    }
    (q.paths.iter().enumerate())
        .filter(|(_, p)| *p == path)
        .min_by_key(|&(i, _)| i.abs_diff(index))
        .map_or(index, |(i, _)| i)
}

/// The session's queue, loaded into the engine at the start: the rows here
/// at once, the load counted, so an edit before its answer starts from it.
pub(crate) fn session(state: &mut State, paths: Vec<PathBuf>) -> Command {
    state.queue.paths.clone_from(&paths);
    state.queue.pending += 1;
    state.verify.bump_bg_epoch();
    Command::Load(paths)
}

/// Takes the selected queue row out.
pub(crate) fn remove(state: &mut State, fx: &mut Vec<Effect>) {
    let index = state.queue.cursor;
    if state.side != Side::Queue || index >= state.queue.paths.len() {
        return;
    }
    edit(state, Edit::Remove(index), fx);
    browse::set_cursor(state, Side::Queue, index);
}

/// Moves queue row `from` to `to`; the cursor goes with it.
fn move_row(state: &mut State, from: usize, to: usize, fx: &mut Vec<Effect>) {
    let len = state.queue.paths.len();
    if from >= len || to >= len || from == to {
        return;
    }
    edit(state, Edit::Move { from, to }, fx);
    browse::set_cursor(state, Side::Queue, to);
}

/// The selected queue row `by` rows up (`-1`) or down (`1`), while the
/// queue shows; a row at the top or the bottom stays.
pub(crate) fn move_selected(state: &mut State, by: isize, fx: &mut Vec<Effect>) {
    if state.side != Side::Queue {
        return;
    }
    let from = state.queue.cursor;
    if let Some(to) = from.checked_add_signed(by) {
        move_row(state, from, to, fx);
    }
}

/// A queue row dragged with the mouse onto row `to`.
pub(crate) fn drag(state: &mut State, to: usize, fx: &mut Vec<Effect>) {
    let from = state.queue.cursor;
    if state.side == Side::Queue && to != from {
        move_row(state, from, to, fx);
    }
}

/// [`jodel_playback::Event::QueueChanged`]: the engine's queue, unless one
/// from before changes made here; the cursor stays where it is in it. Never
/// a step of the history: playback's and the engine's changes are not the
/// user's.
pub(crate) fn engine_changed(state: &mut State, queue: Vec<PathBuf>, current: Option<usize>) {
    // A queue from before changes this side made is not taken.
    if state.queue.pending > 0 {
        state.queue.pending -= 1;
        if state.queue.pending > 0 {
            return;
        }
    }
    state.queue.paths = queue;
    state.queue.current = current;
    let cursor = state.queue.cursor;
    browse::set_cursor(state, Side::Queue, cursor);
    state.verify.bump_bg_epoch();
    play_gate::sync_queue(state);
}

/// `enter` (`how`: [`Placing::Append`]), `shift+enter`
/// ([`Placing::AppendPlay`]) and `alt+enter` ([`Placing::Replace`]) on the
/// list, and a double click on a row: in the queue, the track plays; in
/// the browser, a folder opens with `enter` (and goes into the queue, all
/// of it, with the others), and a file or playlist goes into the queue as
/// `how` says: after it, after it and playing, or in its place with its
/// whole folder (playing from the file).
pub(crate) fn activate(state: &mut State, how: Placing, fx: &mut Vec<Effect>) {
    match state.side.list() {
        None => {}
        Some(ListKind::Queue) => {
            if state.queue.cursor < state.queue.paths.len() {
                play_gate::play(state, state.queue.cursor, fx);
            }
        }
        Some(ListKind::Browser) => {
            let rows = browser_rows(state);
            let Some(&row) = rows.get(state.browser.cursor) else {
                return;
            };
            if row == Row::SearchBelow {
                browse::search_below(state, fx);
                return;
            }
            let Some(entry) = row_entry(state, row).cloned() else {
                return;
            };
            match (entry.kind, how) {
                // Up one folder, with the folder we came from selected.
                (EntryKind::Parent, _) => browse::go_parent(state, fx),
                (EntryKind::Dir, Placing::Append) => browse::enter_dir(state, entry.path, fx),
                (EntryKind::File, Placing::Replace) => {
                    if play_browser_from(state, state.browser.cursor, fx) {
                        state.info(format!(
                            "Playing {} with its folder, in place of the queue",
                            entry.name
                        ));
                    }
                }
                _ => queue_entry(state, entry, how, fx),
            }
        }
    }
}

/// A right click on a browser row ([`crate::core::Action::EnqueueRow`]):
/// the file, or the folder with everything below it, or the playlist's
/// tracks, after the queue.
pub(crate) fn enqueue(state: &mut State, fx: &mut Vec<Effect>) {
    if state.side != Side::Browser {
        return;
    }
    if let Some(entry) = browse::selected_entry(state).cloned() {
        queue_entry(state, entry, Placing::Append, fx);
    }
}

/// Puts `entry` into the queue as `how` says: a file at once, a folder's
/// files once it is walked, a playlist's tracks once it is read.
fn queue_entry(state: &mut State, entry: browser::Entry, how: Placing, fx: &mut Vec<Effect>) {
    match entry.kind {
        EntryKind::File => place(state, vec![entry.path], 0, how, &entry.name, fx),
        EntryKind::Dir => {
            state.info(format!("Collecting {}…", entry.name));
            fx.push(Effect::Walk {
                root: entry.path,
                purpose: WalkPurpose {
                    name: entry.name,
                    how,
                },
            });
        }
        EntryKind::Playlist => fx.push(Effect::ReadPlaylist {
            path: entry.path,
            how,
        }),
        EntryKind::Parent => {}
    }
}

/// [`crate::core::Action::Walked`]: the files a folder walk found, into the
/// queue as it was asked.
pub(crate) fn walked(
    state: &mut State,
    purpose: WalkPurpose,
    paths: Vec<PathBuf>,
    fx: &mut Vec<Effect>,
) {
    let WalkPurpose { name, how } = purpose;
    if paths.is_empty() {
        state.info(format!("Nothing to play in {name}"));
    } else {
        place(state, paths, 0, how, &name, fx);
    }
}

/// [`crate::core::Action::PlaylistRead`]: a playlist's tracks, into the
/// queue as `how` says.
pub(crate) fn playlist_read(
    state: &mut State,
    path: &Path,
    tracks: Result<Vec<PathBuf>, String>,
    how: Placing,
    fx: &mut Vec<Effect>,
) {
    let name = file_stem(path);
    match tracks {
        Err(why) => state.error(format!("{name}: {why}")),
        Ok(tracks) if tracks.is_empty() => {
            state.info(format!("Nothing to play in {name}"));
        }
        Ok(tracks) => place(state, tracks, 0, how, &name, fx),
    }
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

/// `ctrl+s`: the queue saved as a playlist among the saved queues.
pub(crate) fn save(state: &mut State, fx: &mut Vec<Effect>) {
    if state.queue.paths.is_empty() {
        return state.info("The queue is empty: nothing to save");
    }
    if state.queues_dir.is_none() {
        return state.info("No folder to save queues in");
    }
    fx.push(Effect::SaveQueue(state.queue.paths.clone()));
}

/// [`crate::core::Action::QueueSaved`]: where the queue was saved, or why
/// it was not.
pub(crate) fn saved(state: &mut State, result: Result<PathBuf, String>) {
    match result {
        Ok(path) => {
            let name = file_stem(&path);
            let open = keymap::hint(Context::Global, Op::QueueOpenSaved);
            state.info(format!(
                "Queue saved as {name} ({open} shows the saved queues)"
            ));
        }
        Err(why) => state.error(format!("The queue was not saved: {why}")),
    }
}

/// `ctrl+l`: the saved queues, in the browser.
pub(crate) fn open_saved(state: &mut State, fx: &mut Vec<Effect>) {
    let Some(dir) = state.queues_dir.clone() else {
        return state.info("No folder of saved queues");
    };
    state.screen = Screen::Main;
    state.side = Side::Browser;
    browse::enter_dir(state, dir, fx);
}
