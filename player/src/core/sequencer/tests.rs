use super::grid::GridAction;
use super::preview::Hear;
use super::preview::Listen;
use super::*;
use crate::core::book::Status;
use crate::core::keymap::{contexts, lookup, Context, Key, KeyCode, Meaning};
use crate::core::{update, Action, Bench, Struck};
use crate::jingle::cursor::{Focus, On, Press, Span};
use crate::jingle::edit::{Edit, NoteOp, Reach, Row, TrackOp};
use crate::jingle::knobs::knobs;
use crate::library::Origin;
use crate::sfx::conductor::{Filter, Since, TrackMask};
use crate::store::library::{Answered, ItemJob, Libraries, LibraryJob};
use jodel_rhythm::key::Key as SongKey;

/// The libraries in a folder of their own, their jobs done as the writer
/// does them.
struct Disk {
    _dir: jodel_testkit::TempDir,
    libraries: Libraries,
}

impl Disk {
    fn new(name: &str) -> Disk {
        let dir = jodel_testkit::TempDir::new(name);
        let data = crate::store::dirs::Data(dir.join("data"));
        Disk {
            libraries: Libraries::open(&data),
            _dir: dir,
        }
    }

    /// The library's jobs among `fx` done, each answered as the writer
    /// answers it.
    fn run(&mut self, state: &mut State, fx: Vec<Effect>) {
        for e in fx {
            if let Effect::Library(job) = e {
                let job = *job;
                let done = job.clone().run(&mut self.libraries);
                let mut fresh = self.libraries.reloaded();
                fresh.answered = Some(Answered { job, done });
                update(state, Action::LibraryChanged(Box::new(fresh)));
            }
        }
    }

    /// The library as it is now, read again into `state`.
    fn reload(&self, state: &mut State) {
        let fresh = self.libraries.reloaded();
        update(state, Action::LibraryChanged(Box::new(fresh)));
    }
}

fn seq(state: &mut State, a: SeqAction) -> Vec<Effect> {
    update(state, Action::Sequencer(a))
}

fn grid(state: &mut State, a: GridAction) -> Vec<Effect> {
    seq(state, SeqAction::Grid(a))
}

fn listen(state: &mut State, l: Listen) -> Vec<Effect> {
    seq(state, SeqAction::Listen(l))
}

fn op(state: &mut State, op: Op) -> Vec<Effect> {
    update(state, Action::Op(op))
}

/// The tab shown, the built-in library.
fn tab() -> State {
    let mut state = State::new("/music".into(), crate::config::Config::default());
    state.side = Side::Sequencer;
    update(&mut state, Action::Op(Op::Top));
    state
}

/// The tab shown over the library on `disk`.
fn tab_on(disk: &Disk) -> State {
    let mut state = tab();
    disk.reload(&mut state);
    state
}

/// The tab on the jingle `name`.
fn on(name: &str) -> State {
    let mut state = tab();
    seq(&mut state, SeqAction::Jingle(name.into()));
    assert_eq!(super::name(&state), Some(name));
    state
}

fn track_name(state: &State, t: usize) -> Option<String> {
    jingle(state).unwrap().tracks()[t].name().map(str::to_owned)
}

/// The jingles asked heard among `fx`.
fn heard(fx: &[Effect]) -> Vec<&Hear> {
    (fx.iter())
        .filter_map(|e| match e {
            Effect::Hear(h) => Some(h),
            _ => None,
        })
        .collect()
}

/// The notes struck on the bench among `fx`: their pitches.
fn struck(fx: &[Effect]) -> Vec<f32> {
    (fx.iter())
        .filter_map(|e| match e {
            Effect::Bench(Bench::Tap {
                what: Struck::Patches(p),
                note,
            }) if !p.is_empty() => Some(*note),
            _ => None,
        })
        .collect()
}

fn jobs(fx: &[Effect]) -> Vec<&LibraryJob> {
    (fx.iter())
        .filter_map(|e| match e {
            Effect::Library(job) => Some(&**job),
            _ => None,
        })
        .collect()
}

/// The prompt's name written over as `text`.
fn write(state: &mut State, text: &str) {
    while (state.sequencer.header.prompt.as_ref()).is_some_and(|p| !p.text.is_empty()) {
        op(state, Op::Erase);
    }
    for c in text.chars() {
        update(state, Action::Type(c));
    }
}

/// The tab sits between the Synth and the Themes tabs; its list's keys
/// step the jingles in the library's order (the built-in ones first),
/// `enter` gives the grid the keys (its context first, the tab's under
/// it), `esc` gives them back.
#[test]
fn the_tab_lists_the_jingles_and_gives_the_grid_its_keys() {
    let mut state = State::new("/music".into(), crate::config::Config::default());
    state.side = Side::Synth;
    op(&mut state, Op::ToggleSide);
    assert_eq!(state.side, Side::Sequencer);
    let first = state.catalog.jingles.entries()[0].name.clone();
    assert_eq!(name(&state), Some(first.as_str()));
    op(&mut state, Op::Down);
    let second = state.catalog.jingles.entries()[1].name.clone();
    assert_eq!(name(&state), Some(second.as_str()));
    assert_eq!(contexts(&state)[0], Context::Sequencer);
    op(&mut state, Op::Open);
    assert!(has_keys(&state));
    assert_eq!(
        contexts(&state)[..2],
        [Context::SeqGrid, Context::Sequencer]
    );
    let key = |state: &State, k: Key| match lookup(state, k) {
        Some(Meaning::Op(op)) => op,
        other => panic!("{k:?}: {other:?}"),
    };
    assert_eq!(key(&state, Key::plain(KeyCode::Down)), Op::Seq(Press::Down));
    assert_eq!(key(&state, Key::ch('h')), Op::SeqPlay, "the tab's own");
    assert_eq!(key(&state, Key::ch('H')), Op::SeqPlayTrack);
    op(&mut state, Op::Back);
    assert!(!has_keys(&state));
    op(&mut state, Op::ToggleSide);
    assert_eq!(state.side, Side::Themes);
}

/// The search: `/` types it, the list holds the jingles whose names hold
/// it, the selection on the first unless it is among them; `enter` keeps
/// it, `esc` clears it.
#[test]
fn the_search_lists_the_jingles_it_finds() {
    let mut state = tab();
    let all = listed(&state).count();
    op(&mut state, Op::Filter);
    assert_eq!(contexts(&state)[0], Context::SequencerSearch);
    for c in "STING".chars() {
        update(&mut state, Action::Type(c));
    }
    let found: Vec<String> = listed(&state).map(|e| e.name.clone()).collect();
    assert!(found.len() > 1 && found.len() < all, "{found:?}");
    assert!(found.iter().all(|n| n.contains("stinger")));
    assert_eq!(name(&state), Some(found[0].as_str()));
    op(&mut state, Op::Accept);
    assert!(matches!(state.sequencer.search, Some(Search::Held(_))));
    op(&mut state, Op::Down);
    assert_eq!(name(&state), Some(found[1].as_str()));
    op(&mut state, Op::Back);
    assert_eq!(
        (state.sequencer.search.as_ref(), listed(&state).count()),
        (None, all)
    );
}

/// A name written lands on the track it was begun on: another track
/// chosen while it is written lets it go (nothing renamed); typed and
/// kept, it is that track's.
#[test]
fn a_name_lands_on_the_track_it_was_begun_on() {
    let mut state = on("stinger-x32");
    grid(&mut state, GridAction::Track(Some(2)));
    grid(&mut state, GridAction::Name);
    assert_eq!(contexts(&state), [Context::SeqTrackName]);
    for c in "hit".chars() {
        update(&mut state, Action::Type(c));
    }
    grid(&mut state, GridAction::Track(Some(3)));
    assert_eq!(state.sequencer.naming, None);
    op(&mut state, Op::Accept);
    assert_eq!(
        (track_name(&state, 2), track_name(&state, 3)),
        (None, Some("octave".into()))
    );
    grid(&mut state, GridAction::Track(Some(2)));
    grid(&mut state, GridAction::Name);
    for c in "hit".chars() {
        update(&mut state, Action::Type(c));
    }
    op(&mut state, Op::Erase);
    op(&mut state, Op::Accept);
    assert_eq!(track_name(&state, 2), Some("hi".into()));
}

/// The keys on a note in the roll: alt with an arrow moves it a step
/// (onto the next note on its pitch refused: it and the cursor stay),
/// delete takes it away; a press on it only chooses it.
#[test]
fn the_keys_move_and_delete_the_note_there() {
    let mut state = on("stinger-x32");
    let pluck = (jingle(&state).unwrap().tracks().iter())
        .find_map(|t| t.grid())
        .unwrap()
        .instrument
        .clone();
    grid(
        &mut state,
        GridAction::Edit(Edit::Add { instrument: pluck }),
    );
    let t = jingle(&state).unwrap().tracks().len() - 1;
    let row = Row::Degree(1);
    let res = Span::of(jingle(&state).unwrap()).res;
    for step in [0, res] {
        let toggle = TrackOp::Toggle {
            at: step,
            width: res,
            row,
            reach: Reach::Cell,
        };
        grid(&mut state, GridAction::Edit(Edit::track(t, toggle)));
    }
    let steps = |s: &State| -> Vec<i32> {
        let n = jingle(s).unwrap().tracks()[t].grid().unwrap();
        n.notes.iter().map(|n| n.step).collect()
    };
    assert_eq!(steps(&state), [0, res]);
    let focus = Focus {
        track: t,
        at: 0,
        row,
    };
    let press = |focus| GridAction::Press { focus, edit: None };
    grid(&mut state, GridAction::Track(Some(t)));
    grid(&mut state, press(focus));
    assert_eq!(state.sequencer.on(), On::Roll);
    assert_eq!(steps(&state), [0, res], "a press only chooses it");
    op(&mut state, Op::Seq(Press::Later));
    assert_eq!(steps(&state), [0, res], "onto the next: refused");
    assert_eq!(state.sequencer.cursor, focus);
    op(&mut state, Op::Seq(Press::Delete));
    assert_eq!(steps(&state), [res]);
    op(&mut state, Op::Seq(Press::Later));
    assert_eq!(steps(&state), [res], "no note there");
    grid(&mut state, press(Focus { at: res, ..focus }));
    op(&mut state, Op::Seq(Press::Later));
    assert_eq!(steps(&state), [2 * res]);
    assert_eq!(state.sequencer.cursor.at, 2 * res);
}

/// One track unfolded at a time: one chosen unfolds (the cursor in its
/// roll), another chosen in its place; a press on another row's step
/// unfolds nothing (the cursor on that row); `r` unfolds the cursor's
/// track or folds it; `esc` folds the track unfolded, then gives the keys
/// back.
#[test]
fn a_track_unfolds_and_folds_by_its_name_and_the_keys() {
    let mut state = on("stinger-x32");
    let tab = |s: &State| (s.sequencer.track, s.sequencer.on());
    grid(&mut state, GridAction::Track(Some(2)));
    assert_eq!(tab(&state), (Some(2), On::Roll));
    grid(&mut state, GridAction::Track(Some(5)));
    assert_eq!(tab(&state), (Some(5), On::Roll));
    let at = Focus {
        track: 0,
        at: 0,
        row: Row::Degree(1),
    };
    grid(
        &mut state,
        GridAction::Press {
            focus: at,
            edit: None,
        },
    );
    assert_eq!(tab(&state), (Some(5), On::Steps));
    op(&mut state, Op::SeqSwitch);
    assert_eq!(tab(&state), (Some(0), On::Roll));
    assert_eq!(state.sequencer.cursor, at, "the cursor stays");
    op(&mut state, Op::SeqSwitch);
    assert_eq!(tab(&state), (None, On::Steps));
    op(&mut state, Op::SeqSwitch);
    op(&mut state, Op::Back);
    assert_eq!((state.sequencer.track, state.sequencer.keys), (None, true));
    op(&mut state, Op::Back);
    assert!(!state.sequencer.keys);
}

/// The track chosen taken away: none chosen; one before it taken away:
/// it is still the one chosen (a place down), the cursor with it, and so
/// are the tracks muted and soloed.
#[test]
fn the_chosen_track_and_the_muted_follow_the_tracks_taken_away() {
    let mut state = on("stinger-x32");
    grid(&mut state, GridAction::Track(Some(5)));
    listen(&mut state, Listen::Mute(5));
    listen(&mut state, Listen::Solo(1));
    let arpeggio = jingle(&state).unwrap().tracks()[5].clone();
    grid(
        &mut state,
        GridAction::Edit(Edit::track(1, TrackOp::Remove)),
    );
    assert_eq!(state.sequencer.track, Some(4));
    assert_eq!(state.sequencer.cursor.track, 4);
    assert_eq!(jingle(&state).unwrap().tracks()[4], arpeggio);
    let hearing = &state.sequencer.hearing;
    assert!(hearing.muted(4) && !hearing.muted(5));
    assert_eq!(hearing.soloed, 0, "the soloed one taken away");
    grid(
        &mut state,
        GridAction::Edit(Edit::track(4, TrackOp::Remove)),
    );
    assert_eq!(state.sequencer.track, None);
    assert_eq!(state.sequencer.hearing.muted, 0);
}

/// A setting's slider dragged sets it on its step, held until let go
/// of; the level of a track of notes is its first.
#[test]
fn a_setting_s_slider_drags_its_value() {
    let mut state = on("payout");
    // The coins' shower: its third setting the coins' velocity.
    grid(&mut state, GridAction::Track(Some(2)));
    grid(&mut state, GridAction::Knob { k: 2, share: 0.333 });
    assert_eq!(state.sequencer.dragging, Some(2));
    let shown = |s: &State| knobs(&jingle(s).unwrap().tracks()[2])[2].value;
    assert!((shown(&state) - 0.33).abs() < 1e-9, "{}", shown(&state));
    grid(&mut state, GridAction::Knob { k: 2, share: 1.0 });
    grid(&mut state, GridAction::KnobEnd);
    assert_eq!((shown(&state), state.sequencer.dragging), (1.0, None));
}

/// A name being written is let go of as the tab is left: typing on
/// another tab (the browser's filter) is that tab's, and no track is
/// renamed.
#[test]
fn a_name_written_goes_with_the_tab() {
    let mut state = on("stinger-x32");
    grid(&mut state, GridAction::Track(Some(2)));
    grid(&mut state, GridAction::Name);
    update(&mut state, Action::Type('h'));
    update(&mut state, Action::ShowSide(Side::Browser));
    assert_eq!(state.sequencer.naming, None);
    op(&mut state, Op::Filter);
    for c in "abc".chars() {
        update(&mut state, Action::Type(c));
    }
    let filter = state.browser.filter.as_ref().map(|f| f.text.as_str());
    assert_eq!(filter, Some("abc"));
    assert_eq!(track_name(&state, 2), None);
}

/// Every preview: the jingle whole (its tracks muted or soloed left out,
/// all where none is), a track alone (muted or not), from the cursor on,
/// another jingle of the list whole; each with the transpose and the
/// theme heard through.
#[test]
fn the_previews_play_what_is_asked_with_the_tracks_heard() {
    let mut state = on("tick");
    let whole = |state: &mut State| heard(&op(state, Op::SeqPlay))[0].clone();
    let h = whole(&mut state);
    assert_eq!((h.jingle.as_str(), h.filter), ("tick", Filter::ALL));
    assert_eq!((h.transpose, h.theme.as_str()), (0, state.theme().name));
    // No song: the jingle heard in the stand-in key, as its notes are.
    assert_eq!(preview::heard_key(&state), (SongKey::on(0, false), true));
    assert_eq!(h.key, SongKey::on(0, false));
    // The pip muted: the tick alone; the pip soloed over it: the pip.
    grid(&mut state, GridAction::Track(Some(1)));
    op(&mut state, Op::SeqMute);
    assert_eq!(whole(&mut state).filter.tracks, TrackMask::of([0]));
    op(&mut state, Op::SeqSolo);
    assert_eq!(whole(&mut state).filter.tracks, TrackMask::of([1]));
    // The track chosen alone, whatever is muted.
    op(&mut state, Op::SeqMute);
    op(&mut state, Op::SeqSolo);
    op(&mut state, Op::SeqMute);
    let alone = heard(&op(&mut state, Op::SeqPlayTrack))[0].filter;
    assert_eq!(alone.tracks, TrackMask::only(1));
    // From the cursor on: its tick, the tracks heard.
    let at = Focus {
        track: 0,
        at: 480,
        row: Row::Drum,
    };
    grid(
        &mut state,
        GridAction::Press {
            focus: at,
            edit: None,
        },
    );
    let from = heard(&listen(&mut state, Listen::FromCursor))[0].filter;
    assert_eq!(
        (from.from, from.tracks),
        (Since::Tick(480), TrackMask::of([0]))
    );
    // The transpose (within its reach) and the theme heard through.
    for _ in 0..30 {
        op(&mut state, Op::SeqTranspose(1));
    }
    listen(&mut state, Listen::Theme(1));
    let h = whole(&mut state);
    assert_eq!(h.transpose, preview::TRANSPOSE);
    assert_ne!(h.theme, state.theme().name);
    // Another jingle of the list: all of it, nothing of this one's muted.
    let other = heard(&listen(&mut state, Listen::Jingle("zap".into())))[0].clone();
    assert_eq!((other.jingle.as_str(), other.filter), ("zap", Filter::ALL));
}

/// A note is heard as it is pressed or placed, on its pitch (as the
/// conductor pitches it alone), and as it is moved onto another pitch
/// (once a pitch, not a step); one taken away, or moved along its row,
/// is not.
#[test]
fn a_note_is_heard_as_it_is_pressed_placed_or_moved_to_a_pitch() {
    let mut state = on("tick");
    grid(&mut state, GridAction::Track(Some(1)));
    let pip = |s: &State| jingle(s).unwrap().tracks()[1].grid().unwrap().clone();
    let res = Span::of(jingle(&state).unwrap()).res;
    let at = |tick, degree| Focus {
        track: 1,
        at: tick,
        row: Row::Degree(degree),
    };
    let press = |focus, edit| GridAction::Press { focus, edit };
    // Pressed: its own pitch (no song: in the stand-in key, C major, the
    // pip's tonic over its register's C5).
    let fx = grid(&mut state, press(at(0, 1), None));
    assert_eq!(preview::pitch(&state, &pip(&state), 0), Some(72.0));
    let want = preview::pitch(&state, &pip(&state), 0).unwrap();
    assert_eq!(struck(&fx), [want]);
    // Placed on the third degree two steps on: heard there.
    let place = |tick, degree| {
        Some(Edit::track(
            1,
            TrackOp::Toggle {
                at: tick,
                width: res,
                row: Row::Degree(degree),
                reach: Reach::Cell,
            },
        ))
    };
    let fx = grid(&mut state, press(at(2 * res, 3), place(2 * res, 3)));
    assert_eq!(pip(&state).notes.len(), 2);
    let third = preview::pitch(&state, &pip(&state), 1).unwrap();
    assert_eq!(struck(&fx), [third]);
    assert_ne!(third, want);
    // Moved along its row: silent; up a row: heard at the new pitch.
    let shift = |step, degree| {
        Some(Edit::note(
            1,
            1,
            NoteOp::Move {
                at: step,
                row: Row::Degree(degree),
            },
        ))
    };
    let fx = grid(&mut state, press(at(3 * res, 3), shift(3 * res, 3)));
    assert!(struck(&fx).is_empty(), "{fx:?}");
    let fx = grid(&mut state, press(at(3 * res, 4), shift(3 * res, 4)));
    let fourth = preview::pitch(&state, &pip(&state), 1).unwrap();
    assert_eq!(struck(&fx), [fourth]);
    // The transpose followed (the pip follows one).
    listen(&mut state, Listen::Transpose(2));
    let fx = grid(&mut state, press(at(3 * res, 4), None));
    let up = preview::pitch(&state, &pip(&state), 1).unwrap();
    assert_eq!(struck(&fx), [up]);
    assert_ne!(up, fourth);
    // Taken away by a press on its cell: silent.
    let fx = grid(&mut state, press(at(3 * res, 4), place(3 * res, 4)));
    assert_eq!(pip(&state).notes.len(), 1);
    assert!(struck(&fx).is_empty(), "{fx:?}");
    // The keys: a note placed with enter is heard.
    op(&mut state, Op::Seq(Press::Right));
    let fx = op(&mut state, Op::Seq(Press::Enter));
    assert_eq!(struck(&fx).len(), 1, "{fx:?}");
}

/// A track timed by seconds (the reels' ticks) edited in its roll: a note
/// placed at so many milliseconds is heard; the keys move it a few
/// milliseconds later and hold it; From cursor plays from its
/// milliseconds (every track from where it starts); delete takes it away,
/// and an undo puts it back.
#[test]
fn a_track_timed_by_seconds_is_edited_in_its_roll() {
    use crate::jingle::axis::SNAP_MS;
    let mut state = on("lost-x32");
    grid(&mut state, GridAction::Track(Some(0)));
    let ticks = |s: &State| jingle(s).unwrap().tracks()[0].notes().unwrap().clone();
    let before = ticks(&state).notes.len();
    assert_eq!(ticks(&state).time, crate::jingle::Time::Secs);
    let at = Focus {
        track: 0,
        at: 700,
        row: Row::Drum,
    };
    let place = Edit::track(
        0,
        TrackOp::Toggle {
            at: 700,
            width: SNAP_MS,
            row: Row::Drum,
            reach: Reach::Cell,
        },
    );
    let fx = grid(
        &mut state,
        GridAction::Press {
            focus: at,
            edit: Some(place),
        },
    );
    let placed = ticks(&state);
    assert_eq!(placed.notes.len(), before + 1);
    assert_eq!(placed.notes.last().unwrap().secs, 0.7);
    assert_eq!(struck(&fx).len(), 1, "heard: {fx:?}");
    op(&mut state, Op::Seq(Press::Later));
    op(&mut state, Op::Seq(Press::Longer));
    let n = *ticks(&state).notes.last().unwrap();
    assert_eq!((n.secs, n.hold), (0.705, Some(0.005)));
    assert_eq!(state.sequencer.cursor.at, 705);
    let from = heard(&listen(&mut state, Listen::FromCursor))[0].filter;
    assert_eq!(from.from, Since::Track { track: 0, ms: 705 });
    op(&mut state, Op::Seq(Press::Delete));
    assert_eq!(ticks(&state).notes.len(), before);
    op(&mut state, Op::Undo);
    assert_eq!(ticks(&state).notes.len(), before + 1);
}
/// A jingle inside steps to another of the library, never to one that
/// plays the jingle it is in (itself, or through others): offered none
/// such, and refused with a notice.
#[test]
fn a_jingle_inside_never_plays_itself() {
    let mut state = on("phrase-diva");
    grid(&mut state, GridAction::Track(Some(1)));
    let inside = crate::view::sequencer::SeqView::of(&state).unwrap().inside;
    assert!(inside.iter().any(|n| n == "zap"), "{inside:?}");
    assert!(!inside.iter().any(|n| n == "phrase-diva"));
    let to = |name: &str| GridAction::Edit(Edit::track(1, TrackOp::Jingle(name.into())));
    grid(&mut state, to("zap"));
    let crate::jingle::Track::Jingle(sub) = &jingle(&state).unwrap().tracks()[1] else {
        panic!("a jingle inside");
    };
    assert_eq!(sub.jingle, "zap");
    let before = jingle(&state).unwrap().clone();
    grid(&mut state, to("phrase-diva"));
    assert_eq!(jingle(&state), Some(&before));
    assert!(state.message.is_some(), "said why");
}
/// A built-in jingle edited, saved (the user's file over it), edited
/// again and the edit undone, then set back as built after a
/// confirmation.
#[test]
fn a_built_in_jingle_is_edited_saved_and_set_back() {
    let mut disk = Disk::new("seq-built-in");
    let mut state = tab_on(&disk);
    seq(&mut state, SeqAction::Jingle("zap".into()));
    assert!(!header::can::<JingleLibrary>(&state).does(Ask::Save));
    let add = Edit::Add {
        instrument: "Chime".into(),
    };
    grid(&mut state, GridAction::Edit(add));
    assert_eq!(state.jingles.status("zap"), Status::Edited);
    let edited = jingle(&state).unwrap().clone();
    let fx = op(&mut state, Op::SeqLibrary(Ask::Save));
    let save = LibraryJob::Jingle(ItemJob::Save {
        name: "zap".into(),
        item: edited.clone(),
    });
    assert_eq!(jobs(&fx), [&save]);
    disk.run(&mut state, fx);
    assert_eq!(selected(&state).unwrap().origin, Origin::Edited);
    let c = header::can::<JingleLibrary>(&state);
    assert!(c.does(Ask::AsBuilt) && !c.does(Ask::Save) && !c.does(Ask::Delete));
    grid(
        &mut state,
        GridAction::Edit(Edit::track(1, TrackOp::Remove)),
    );
    let fx = op(&mut state, Op::SeqLibrary(Ask::Discard));
    assert!(jobs(&fx).is_empty());
    assert_eq!(jingle(&state), Some(&edited));
    // As built, asked first: nothing written until it is confirmed.
    let fx = op(&mut state, Op::SeqLibrary(Ask::Delete));
    assert!(jobs(&fx).is_empty());
    assert_eq!(contexts(&state)[0], Context::SequencerName);
    let fx = op(&mut state, Op::Accept);
    let revert = LibraryJob::Jingle(ItemJob::Revert { name: "zap".into() });
    assert_eq!(jobs(&fx), [&revert]);
    disk.run(&mut state, fx);
    assert_eq!(selected(&state).unwrap().origin, Origin::BuiltIn);
    assert_eq!(jingle(&state).unwrap().tracks().len(), 1);
}

/// A new jingle named (a name the library refuses said, and refused): one
/// track of notes, none in it, selected once the writer says it is
/// written; saved as a copy that sounds as it did (its seed kept), the
/// original's edits dropped once the copy is written; renamed, and
/// deleted, the next one selected.
#[test]
fn a_new_jingle_is_named_copied_renamed_and_deleted() {
    let mut disk = Disk::new("seq-new");
    let mut state = tab_on(&disk);
    op(&mut state, Op::SeqLibrary(Ask::New));
    assert_eq!(contexts(&state)[0], Context::SequencerName);
    write(&mut state, "Zap");
    let fx = op(&mut state, Op::Accept);
    assert!(jobs(&fx).is_empty(), "taken, case aside");
    write(&mut state, "ding");
    let fx = op(&mut state, Op::Accept);
    let [LibraryJob::Jingle(ItemJob::SaveAs { name, item, .. })] = &jobs(&fx)[..] else {
        panic!("{fx:?}");
    };
    assert_eq!(name, "ding");
    assert_eq!(item.tracks().len(), 1);
    assert!(item.tracks()[0].grid().unwrap().notes.is_empty());
    assert_eq!(super::name(&state), None, "waited for");
    disk.run(&mut state, fx);
    assert_eq!(super::name(&state), Some("ding"));
    assert_eq!(selected(&state).unwrap().origin, Origin::Own);
    // Edited, then saved as a copy: the copy keeps the seed, the edit
    // goes with it.
    grid(
        &mut state,
        GridAction::Edit(Edit::Lands(crate::jingle::Lands::Beat)),
    );
    let key = jingle(&state).unwrap().key();
    op(&mut state, Op::SeqLibrary(Ask::SaveAs));
    write(&mut state, "dong");
    let fx = op(&mut state, Op::Accept);
    disk.run(&mut state, fx);
    assert_eq!(super::name(&state), Some("dong"));
    assert_eq!(jingle(&state).unwrap().key(), key, "it sounds as it did");
    assert_eq!(state.jingles.status("ding"), Status::Kept);
    // Renamed: refused while it has edits.
    grid(
        &mut state,
        GridAction::Edit(Edit::Lands(crate::jingle::Lands::Now)),
    );
    op(&mut state, Op::SeqLibrary(Ask::Rename));
    assert!(state.sequencer.header.prompt.is_none());
    op(&mut state, Op::SeqLibrary(Ask::Discard));
    op(&mut state, Op::SeqLibrary(Ask::Rename));
    write(&mut state, "dang");
    let fx = op(&mut state, Op::Accept);
    disk.run(&mut state, fx);
    assert_eq!(super::name(&state), Some("dang"));
    assert_eq!(jingle(&state).unwrap().key(), key);
    // Deleted after a confirmation, the one before it selected.
    op(&mut state, Op::SeqLibrary(Ask::Delete));
    let fx = op(&mut state, Op::Accept);
    let delete = LibraryJob::Jingle(ItemJob::Delete {
        name: "dang".into(),
    });
    assert_eq!(jobs(&fx), [&delete]);
    disk.run(&mut state, fx);
    assert!(state.catalog.jingles.entry("dang").is_none());
    assert_eq!(super::name(&state), Some("ding"));
}

/// A jingle of the user's played inside another, or by a theme's event:
/// not deleted (it is said what plays it); one played inside another not
/// renamed either (its file is not rewritten), one a theme's event plays
/// renamed with the theme's line.
#[test]
fn a_jingle_a_jingle_or_an_event_plays_is_not_deleted() {
    let mut disk = Disk::new("seq-users");
    let mine = crate::jingle::Jingle::blank("mine", "Pluck");
    disk.libraries.jingles.save_as("mine", &mine).unwrap();
    let text = "lands = \"now\"\n[[track]]\nkind = \"jingle\"\njingle = \"mine\"\n";
    let wrapper = crate::jingle::Jingle::read("wrapper", text).unwrap();
    disk.libraries.jingles.save_as("wrapper", &wrapper).unwrap();
    let evented = crate::jingle::Jingle::blank("evented", "Pluck");
    disk.libraries.jingles.save_as("evented", &evented).unwrap();
    let themes = disk.libraries.jingles.folder().with_file_name("themes");
    crate::themes::events::set(&themes, "winter", "zap", Some("evented")).unwrap();
    let mut state = tab_on(&disk);
    let users = state.catalog.jingle_users("mine");
    assert_eq!(users.jingles, ["wrapper"]);
    seq(&mut state, SeqAction::Jingle("mine".into()));
    let c = header::can::<JingleLibrary>(&state);
    assert!(!c.does(Ask::Delete) && !c.does(Ask::Rename));
    op(&mut state, Op::SeqLibrary(Ask::Delete));
    assert!(state.sequencer.header.prompt.is_none());
    assert!(state.message.as_ref().unwrap().text.contains("wrapper"));
    seq(&mut state, SeqAction::Jingle("evented".into()));
    let c = header::can::<JingleLibrary>(&state);
    assert!(!c.does(Ask::Delete) && c.does(Ask::Rename));
    op(&mut state, Op::SeqLibrary(Ask::Delete));
    let said = &state.message.as_ref().unwrap().text;
    assert!(said.contains("winter"), "{said}");
    op(&mut state, Op::SeqLibrary(Ask::Rename));
    write(&mut state, "eventful");
    let fx = op(&mut state, Op::Accept);
    disk.run(&mut state, fx);
    assert_eq!(super::name(&state), Some("eventful"));
    let users = state.catalog.jingle_users("eventful");
    assert_eq!(users.themes, ["winter"]);
    assert!(state.catalog.jingle_users("evented").is_empty());
}

/// While the library is not written this session every action that
/// writes is refused up front, with a notice; undoing edits is not.
#[test]
fn a_read_only_library_refuses_every_write() {
    let mut state = on("zap");
    state.library_read_only = true;
    grid(
        &mut state,
        GridAction::Edit(Edit::Lands(crate::jingle::Lands::Beat)),
    );
    let fx = op(&mut state, Op::SeqLibrary(Ask::Save));
    assert!(jobs(&fx).is_empty());
    assert!(state.message.as_ref().unwrap().text.contains("not written"));
    for ask in [Ask::New, Ask::SaveAs] {
        seq(&mut state, SeqAction::Ask(ask));
        assert!(state.sequencer.header.prompt.is_none(), "{ask:?}");
    }
    op(&mut state, Op::SeqLibrary(Ask::Discard));
    assert_eq!(state.jingles.status("zap"), Status::AsBuilt);
}

/// An instrument renamed on the Synth tab: a jingle's edit not saved yet
/// plays it under its new name too (as the jingle's file does), still an
/// edit.
#[test]
fn an_instrument_renamed_is_renamed_in_the_jingles_edits() {
    use crate::core::synth_tab::SynthAction;
    let mut disk = Disk::new("seq-instrument-renamed");
    let bell = disk.libraries.instruments.items().get("Chime").unwrap();
    disk.libraries
        .instruments
        .save_as("My Bell", &bell)
        .unwrap();
    let ding = crate::jingle::Jingle::blank("ding", "My Bell");
    disk.libraries.jingles.save_as("ding", &ding).unwrap();
    let mut state = tab_on(&disk);
    seq(&mut state, SeqAction::Jingle("ding".into()));
    let lands = Edit::Lands(crate::jingle::Lands::Beat);
    grid(&mut state, GridAction::Edit(lands));
    assert_eq!(state.jingles.status("ding"), Status::KeptEdited);
    state.side = Side::Synth;
    let pick = SynthAction::Pick("My Bell".into());
    update(&mut state, Action::Synth(pick));
    op(&mut state, Op::SynthRename);
    write_synth(&mut state, "Our Bell");
    let fx = op(&mut state, Op::Accept);
    disk.run(&mut state, fx);
    let draft = state.jingles.get("ding").unwrap();
    assert_eq!(draft.instruments(), ["Our Bell"]);
    assert_eq!(draft.lands, crate::jingle::Lands::Beat);
    assert_eq!(state.jingles.status("ding"), Status::KeptEdited);
}

/// The Synth tab's prompt's name written over as `text`.
fn write_synth(state: &mut State, text: &str) {
    while (state.synth.header.prompt.as_ref()).is_some_and(|p| !p.text.is_empty()) {
        op(state, Op::Erase);
    }
    for c in text.chars() {
        update(state, Action::Type(c));
    }
}
