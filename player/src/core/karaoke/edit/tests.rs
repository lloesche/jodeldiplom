//! Edit Mode's tests: in and out (asked with edits not saved, saved when
//! left another way), the keys it takes, the words moved, made longer,
//! their pitch set and slid, selected, taken out and written, a line
//! written; the draft shown until Save; undo and redo by song; Revert; the
//! timing coming back; the run not sung whole.

use std::path::PathBuf;
use std::sync::Arc;

use jodel_lyrics::{Lyrics, Source};
use jodel_playback::{Command, PlayState};
use jodel_rhythm::waveform::Melody;

use super::*;
use crate::config::Config;
use crate::core::history::Scope;
use crate::core::keymap::{lookup, Key, KeyCode, Meaning};
use crate::core::{update, Action, Screen, Side, DOUBLE_CLICK_MS};
use crate::work::lyrics::edits::EditsWrite;
use crate::work::lyrics::tracks::NoTracks;
use crate::work::lyrics::WriteAck;
use inspect::TrackKind;

/// `l` confirmed by hand as `status`, as Edit Mode writes it: correcting
/// the aligner that timed it, timed word by word.
fn hand(l: &Lyrics, status: Hand) -> Lyrics {
    let mut l = l.clone();
    l.timing.origin = l.timing.origin.confirmed(status);
    l.timing.detail = jodel_lyrics::Detail::Words;
    l
}

/// The number of the song's write in flight, if one is.
fn writing_serial(s: &State) -> Option<u64> {
    match s.karaoke.written.get(&path()) {
        Some(Written::Edits { work, .. }) => Some(work.serial),
        _ => None,
    }
}

/// The lyrics of the song's write that failed, kept to save again.
fn failed(s: &State) -> Option<&Lyrics> {
    match s.karaoke.written.get(&path()) {
        Some(Written::Failed(work)) => Some(&work.lyrics),
        _ => None,
    }
}

/// The number of the song's write waiting for an answer: edits in flight,
/// failed, or Revert's.
fn waiting_serial(s: &State) -> u64 {
    match s.karaoke.written.get(&path()) {
        Some(Written::Edits { work, .. } | Written::Failed(work)) => work.serial,
        Some(Written::Reverted { before, .. }) => before.serial,
        None => panic!("no write waiting"),
    }
}

/// Revert asked, the song's timing as detected read again as it was read
/// before (none read before: none again).
fn ask_revert(s: &mut State) -> Vec<Effect> {
    let read = edit(s).detected.clone();
    let fx = act(s, EditAct::AskRevert);
    if let (Some(read), Some(id)) = (read, detected_asked(&fx)) {
        update(s, Action::DetectedRead(path(), id, read));
    }
    fx
}

/// The number of the read of the song's timing as detected among `fx`.
fn detected_asked(fx: &[Effect]) -> Option<u64> {
    fx.iter().find_map(|e| match e {
        Effect::ReadDetected(p, id) if *p == path() => Some(*id),
        _ => None,
    })
}

/// The worker's answer that the song's write serial could not be made.
fn not_saved(serial: u64) -> Action {
    let (why, rescued) = ("test".into(), None);
    Action::LyricsWritten(
        path(),
        crate::work::lyrics::WriteAck::NotSaved {
            serial,
            why,
            rescued,
        },
    )
}

/// The worker's answer that the song's write waiting could not be made.
fn fail_write(s: &mut State) {
    let serial = waiting_serial(s);
    update(s, not_saved(serial));
}

/// A save that failed keeps the draft (no answer of what was saved before
/// takes its place), unsaved, to save again from Edit Mode; failed again
/// with the song's lyrics no longer wanted, it is still kept, never let go
/// of.
#[test]
fn a_failed_save_keeps_the_draft_to_save_again() {
    use crate::work::lyrics::Answer;
    let mut s = state();
    let a = hand(&song(), Hand::Audited);
    if let Some(SongLyrics::Found { lyrics, shown, .. }) = s.karaoke.lyrics.get_mut(&path()) {
        *lyrics = Arc::new(a.clone());
        *shown = lyrics.clone();
    }
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.));
    let b = saves(&act(&mut s, EditAct::Save)).remove(0).unwrap();
    assert_ne!(a, b);
    assert_eq!(b.timing.origin.hand(), Some(Hand::Saved));
    op(&mut s, Op::KaraokeEdit);
    fail_write(&mut s);
    assert_eq!(failed(&s), Some(&b));
    let late = Answer::Found {
        lyrics: a.clone(),
        timed: Some(a.clone()),
        found: None,
    };
    update(&mut s, Action::Lyrics(path(), late));
    assert_eq!(*shown_lyrics(&s), b);
    op(&mut s, Op::KaraokeEdit);
    assert_eq!(edit(&s).editor.lyrics, b);
    assert!(edit(&s).editor.unsaved());
    assert_eq!(saves(&act(&mut s, EditAct::Save)), [Some(b.clone())]);
    assert!(matches!(
        s.karaoke.written.get(&path()),
        Some(Written::Edits { .. })
    ));
    op(&mut s, Op::KaraokeEdit);
    (s.queue.paths, s.karaoke.held) = (Vec::new(), None);
    fail_write(&mut s);
    let now = s.now_ms + 1;
    update(&mut s, Action::Tick(now));
    assert!(s.karaoke.lyrics_wanted.is_empty());
    assert_eq!(failed(&s), Some(&b));
    assert!(s.karaoke.lyrics.contains_key(&path()));
}

/// An audit whose write failed leaves Edit Mode on the song with the song
/// as answered: not audited, Audit to press again.
#[test]
fn a_failed_audit_is_offered_again() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let audit = saves(&act(&mut s, EditAct::Audit)).remove(0).unwrap();
    assert_eq!(audit, hand(&song(), Hand::Audited), "the draft as it is");
    assert!(view(&s).unwrap().audited);
    fail_write(&mut s);
    assert!(!view(&s).unwrap().audited && !view(&s).unwrap().unsaved);
    assert_eq!(saves(&act(&mut s, EditAct::Audit)), [Some(audit)]);
}

/// The worker's answers for the song's write in flight: kept, then `l`,
/// the record read back.
fn land(s: &mut State, l: &Lyrics) {
    if let Some(serial) = writing_serial(s) {
        let kept = crate::work::lyrics::WriteAck::Kept(serial);
        update(s, Action::LyricsWritten(path(), kept));
    }
    let answer = crate::work::lyrics::Answer::Found {
        lyrics: l.clone(),
        timed: Some(l.clone()),
        found: Some(Box::new(song())),
    };
    update(s, Action::Lyrics(path(), answer));
}

/// A Save that brings the lines last audited back (audit, edit and Save,
/// undo, Save) is answered audited, as the record has it: the write lands,
/// never left unconfirmed, and the song is shown audited.
#[test]
fn a_save_back_to_the_audited_lines_is_audited_again() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let a = saves(&act(&mut s, EditAct::Audit)).remove(0).unwrap();
    land(&mut s, &a);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.));
    let b = saves(&act(&mut s, EditAct::Save)).remove(0).unwrap();
    assert!(b.timing.origin.audit_kept(), "the audit kept beside");
    land(&mut s, &b);
    op(&mut s, Op::Undo);
    let c = saves(&act(&mut s, EditAct::Save)).remove(0).unwrap();
    assert_eq!(c.timing.origin.hand(), Some(Hand::Saved));
    assert_eq!(c.confirmed(), a.confirmed());
    let mut record = c.clone();
    record.timing.origin = c.timing.origin.confirmed(Hand::Audited);
    land(&mut s, &record);
    assert!(s.karaoke.written.is_empty(), "landed");
    let shown = view(&s).unwrap();
    assert!(shown.audited && !shown.pending && shown.audit_kept);
    assert_eq!(
        (shown.current, shown.primary),
        (
            Current::Take(crate::core::karaoke::TakeName::Audited),
            Primary::Audited
        )
    );
}
/// The song timed by aligner `version`: its first word a second earlier.
pub(super) fn take(version: u32) -> Lyrics {
    let mut l = song();
    l.lines[0].words[0].start = Some(9.0);
    l.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc", version));
    l
}

/// The names in the versions' list open.
fn versions_listed(s: &State) -> Vec<String> {
    let list = crate::view::choices::versions(s).expect("the list open");
    list.entries.into_iter().map(|e| e.name).collect()
}

/// The band's list of versions: the draft first, then every take the song
/// has (said while they are read), the one shown marked; its keys move
/// through it, `enter` shows a take in the draft's place, read only
/// (nothing saved, the history as it was), and the draft again; `esc`
/// closes it, Edit Mode still on.
#[test]
fn the_versions_list_shows_the_draft_or_a_take_read_only() {
    use crate::core::karaoke::TakeName;
    use crate::view::choices::{versions, Mark};
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    act(&mut s, EditAct::Versions);
    assert!(listing(&s));
    assert_eq!(crate::core::keymap::contexts(&s)[0], Context::ChoiceList);
    let draft = edit(&s).draft_name();
    assert_eq!(versions_listed(&s), [draft.as_str()]);
    assert!(versions(&s).unwrap().note.is_some(), "the takes read said");
    let (v12, v24) = (take(12), take(24));
    let id = reading(&s);
    let takes = vec![Arc::new(v12), Arc::new(v24.clone())];
    read(&mut s, id, Ok(takes), Some(vec![]));
    assert_eq!(
        versions_listed(&s),
        [draft.as_str(), "Aligner v12", "Aligner v24"]
    );
    let list = versions(&s).unwrap();
    assert!(list.note.is_none());
    assert!(list.entries[0].mark == Mark::Chosen && list.entries[0].selected);
    let before = depth(&s);
    op(&mut s, Op::Down);
    op(&mut s, Op::Down);
    assert!(saves(&op(&mut s, Op::Open)).is_empty());
    assert!(!listing(&s));
    assert_eq!(*shown_lyrics(&s), v24);
    assert_eq!(view(&s).unwrap().take, Some(TakeName::Aligner(24)));
    assert_eq!(depth(&s), before);
    act(&mut s, EditAct::Versions);
    let list = versions(&s).unwrap();
    assert!(list.entries[2].mark == Mark::Chosen && list.entries[2].selected);
    op(&mut s, Op::Back);
    assert!(!listing(&s) && on(&s), "esc closes the list, not Edit Mode");
    act(&mut s, EditAct::Show(Showing::Draft));
    assert_eq!(*shown_lyrics(&s), song());
    assert_eq!(view(&s).unwrap().take, None);
}

/// Use this makes the take shown the draft and shows it: one step (undone,
/// the draft as it was; redone, the take again), not saved until Save,
/// which keeps it as the song's timing, confirmed by hand; the run is not
/// sung whole.
#[test]
fn use_this_makes_the_take_shown_the_draft_in_one_step_kept_by_save() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let v12 = take(12);
    let id = reading(&s);
    read(&mut s, id, Ok(vec![Arc::new(v12.clone())]), Some(vec![]));
    act(&mut s, EditAct::Show(Showing::Take(0)));
    let (back, _) = depth(&s);
    assert!(saves(&act(&mut s, EditAct::UseTake)).is_empty());
    assert_eq!(edit(&s).showing(), Showing::Draft);
    assert_eq!((&edit(&s).editor.lyrics, &*shown_lyrics(&s)), (&v12, &v12));
    assert!(edit(&s).unsaved());
    assert_eq!(view(&s).unwrap().primary, Primary::Save);
    assert_eq!(depth(&s), (back + 1, 0));
    op(&mut s, Op::Undo);
    assert_eq!(edit(&s).editor.lyrics, song());
    assert!(!edit(&s).unsaved());
    op(&mut s, Op::Redo);
    assert_eq!(edit(&s).editor.lyrics, v12);
    let saved = saves(&act(&mut s, EditAct::Save)).remove(0);
    assert_eq!(saved, Some(hand(&v12, Hand::Saved)));
    assert!(s.karaoke.run_edited);
}

/// The versions' list waits for Edit Mode as its other buttons do: it does
/// not open while a question is asked and closes as a word is held; no
/// version is shown and no take used meanwhile.
#[test]
fn the_versions_list_waits_while_anything_is_held_written_or_asked() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    read(&mut s, id, Ok(vec![Arc::new(take(12))]), Some(vec![]));
    act(&mut s, EditAct::Versions);
    hold(&mut s, (0, 1), Part::Middle);
    assert!(!listing(&s), "closed as a word is held");
    act(&mut s, EditAct::Show(Showing::Take(0)));
    assert_eq!(edit(&s).showing(), Showing::Draft);
    act(&mut s, EditAct::Drop);
    ask_revert(&mut s);
    act(&mut s, EditAct::Versions);
    assert!(!listing(&s), "not opened while asked");
    act(&mut s, EditAct::Stay);
    act(&mut s, EditAct::Show(Showing::Take(0)));
    let draft = edit(&s).editor.lyrics.clone();
    edit_mut(&mut s).unwrap().doing = Doing::Asking(Ask::Leave);
    act(&mut s, EditAct::UseTake);
    assert_eq!(edit(&s).editor.lyrics, draft);
    assert_eq!(edit(&s).showing(), Showing::Take(0));
}
/// The song's path.
pub(super) fn path() -> PathBuf {
    PathBuf::from("/m/a.flac")
}

/// "one two three / four five", each word a second from 10 s, half a
/// second long.
pub(super) fn song() -> Lyrics {
    let mut l = Lyrics::parse_text("one two three\nfour five\n", Source::Lrclib);
    for (k, w) in l.lines.iter_mut().flat_map(|l| &mut l.words).enumerate() {
        (w.start, w.end, w.confidence) = (Some(10.0 + k as f64), Some(10.5 + k as f64), 0.9);
    }
    l
}

/// Karaoke mode on a queue of one song, "one two three / four five" on
/// it, its text as found at hand, its notes made from a melody on C4 (but
/// "two" on E4), the song paused in its first line.
pub(super) fn state() -> State {
    let mut s = State::new("/m".into(), Config::default());
    s.side = Side::Karaoke;
    s.screen = Screen::Karaoke;
    s.queue.paths = vec![path()];
    s.karaoke.lyrics_wanted = vec![path()];
    s.karaoke.held = Some(0);
    let l = Arc::new(song());
    s.karaoke.lyrics.insert(
        path(),
        SongLyrics::Found {
            lyrics: Arc::clone(&l),
            found: Some(Arc::clone(&l)),
            shown: Arc::clone(&l),
        },
    );
    let mut m = Melody {
        cents: vec![6000; 1600],
        sure: vec![255; 1600],
    };
    for c in &mut m.cents[1100..1150] {
        *c = 6400;
    }
    let waveform = crate::core::singing::melodic(&m);
    s.karaoke.singing.prepare(&path(), &l, &waveform);
    s
}

pub(super) fn op(s: &mut State, op: Op) -> Vec<Effect> {
    update(s, Action::Op(op))
}

pub(super) fn act(s: &mut State, what: EditAct) -> Vec<Effect> {
    update(s, Action::KaraokeEdit(what))
}

#[test]
fn audition_respects_word_voice_overrides() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    s.config.karaoke_voice = 0;
    let mut w = song().lines[0].words[1].clone();
    assert_eq!(
        crate::core::stems::lanes_for(&s, Some(&w)),
        [1., 1., 0., 1.]
    );
    w.edit.voice_db = Some(0.);
    assert_eq!(crate::core::stems::lanes_for(&s, Some(&w)), [1.; 4]);
}

/// The excerpt of the second word of the first line, `span`, as asked
/// with `showing` shown, `hear` heard.
fn word_clip(showing: Showing, span: std::ops::Range<f64>, hear: Hear) -> Audition {
    Audition {
        showing,
        of: Excerpt::Word {
            at: WordAt { line: 0, word: 1 },
            text: song().lines[0].words[1].text.clone(),
        },
        span,
        hear,
    }
}

#[test]
fn audition_stops_on_take_or_interval_change_but_follows_gain() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let e = edit_mut(&mut s).unwrap();
    let clip = word_clip(Showing::Draft, 11.0..11.5, Hear::Mix);
    e.takes = Takes::Read(vec![Arc::new(song())]);
    e.showing = Showing::Take(0);
    assert!(e.heard(&clip).is_none());
    e.showing = Showing::Draft;
    e.editor.lyrics.lines[0].words[1].edit.voice_db = Some(-6.);
    assert!(e.heard(&clip).is_some_and(|h| h.word.is_some()));
    e.editor.lyrics.lines[0].words[1].start = Some(11.25);
    assert!(e.heard(&clip).is_none());
}

#[test]
fn empty_click_keeps_the_view_when_the_edited_song_is_not_seekable() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    edit_mut(&mut s).unwrap().inspector.view.hold(12.);
    for mode in [PlayState::Stopped, PlayState::Paused] {
        s.playing.state = mode;
        let fx = act(&mut s, EditAct::Inspect(inspect::Act::Jump(17.)));
        assert!(!fx
            .iter()
            .any(|e| matches!(e, Effect::Engine(Command::Seek(_)))));
        assert_eq!(edit(&s).inspector.lane_zoom().focus(0.), 12.);
    }
}

#[test]
fn right_click_follows_transport_and_the_visible_take() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let before = edit(&s).editor.clone();
    for mode in [PlayState::Paused, PlayState::Stopped] {
        s.playing.state = mode;
        let fx = act(&mut s, EditAct::Listen(Clip::Word(0, 1), Hear::Mix));
        let clip = word_clip(Showing::Draft, 11.0..11.5, Hear::Mix);
        assert!(fx.contains(&Effect::Audition(path(), clip)));
        assert!(!fx
            .iter()
            .any(|e| matches!(e, Effect::Engine(Command::Seek(_)))));
        assert_eq!(s.playing.state, mode);
    }
    let mut b = song();
    b.lines[0].words[1].start = Some(11.25);
    let e = edit_mut(&mut s).unwrap();
    e.takes = Takes::Read(vec![Arc::new(b)]);
    e.showing = Showing::Take(0);
    assert!(
        act(&mut s, EditAct::Listen(Clip::Word(0, 1), Hear::Voice)).contains(&Effect::Audition(
            path(),
            word_clip(Showing::Take(0), 11.25..11.5, Hear::Voice)
        ))
    );
    s.playing.state = PlayState::Playing;
    assert!(!act(&mut s, EditAct::Listen(Clip::Word(0, 1), Hear::Mix))
        .iter()
        .any(|e| matches!(e, Effect::Engine(Command::Seek(_)))));
    s.karaoke.held = None;
    let fx = act(&mut s, EditAct::Listen(Clip::Word(0, 1), Hear::Mix));
    assert!(!fx
        .iter()
        .any(|e| matches!(e, Effect::Engine(Command::Seek(_)))));
    assert!(!fx
        .iter()
        .any(|e| matches!(e, Effect::Audition(..) | Effect::Engine(Command::Pause))));
    assert_eq!(edit(&s).editor, before);
}

pub(super) fn edit(s: &State) -> &EditMode {
    edit_mode(s).expect("Edit Mode on")
}

/// The song's lyrics as it shows them.
pub(super) fn shown_lyrics(s: &State) -> Arc<Lyrics> {
    match s.karaoke.lyrics.get(&path()) {
        Some(SongLyrics::Found { shown, .. }) => Arc::clone(shown),
        _ => panic!("no lyrics"),
    }
}

/// The lyrics written, by every save among `fx`.
fn saves(fx: &[Effect]) -> Vec<Option<Lyrics>> {
    written(fx)
        .into_iter()
        .map(|w| w.map(|w| w.lyrics))
        .collect()
}

/// What every save among `fx` writes.
fn written(fx: &[Effect]) -> Vec<Option<crate::work::lyrics::edits::HandWork>> {
    fx.iter()
        .filter_map(|e| match e {
            Effect::SaveLyricEdits(_, write) => Some(match write {
                EditsWrite::Keep(work) => Some(work.clone()),
                EditsWrite::Forget { .. } => None,
            }),
            _ => None,
        })
        .collect()
}

/// The number of the background read Edit Mode waits for.
pub(super) fn reading(s: &State) -> u64 {
    match edit(s).takes {
        Takes::Reading(id) => id,
        Takes::Read(_) => panic!("nothing read"),
    }
}

/// The background read `id` of the song answered: `takes`, and the record's
/// labels `labels`; the song as detected, as it is shown ([`song`]).
pub(super) fn read(
    s: &mut State,
    id: u64,
    takes: Result<Vec<Arc<Lyrics>>, String>,
    labels: Option<Vec<labels::Label>>,
) -> Vec<Effect> {
    read_detected(s, id, (takes, labels), Ok(Arc::new(song())))
}

/// What a background read brings: the takes, the record's labels.
type Brought = (Result<Vec<Arc<Lyrics>>, String>, Option<Vec<labels::Label>>);

/// [`read`], the song as detected `detected` (or why it could not be
/// read).
fn read_detected(
    s: &mut State,
    id: u64,
    (takes, labels): Brought,
    detected: Result<Arc<Lyrics>, String>,
) -> Vec<Effect> {
    let read = takes::Read {
        path: path(),
        id,
        takes,
        labels,
        detected,
    };
    update(s, Action::EditRead(Box::new(read)))
}

/// Every Inspect row there is, hidden or not.
fn all_rows(s: &State) -> Vec<inspect::Track> {
    crate::view::karaoke::inspect::rows(s)
}

/// Inspect's rows shown.
fn rows_shown(s: &State) -> Vec<inspect::Track> {
    crate::view::karaoke::inspect::shown(s, &all_rows(s))
}

/// The vocal tracks read `id` of the song answered.
fn evidence(s: &mut State, id: u64, result: Result<Arc<inspect::Evidence>, NoTracks>) {
    update(s, Action::InspectRead(path(), id, result));
}

fn hold(s: &mut State, (line, word): (usize, usize), part: Part) {
    act(s, EditAct::Hold { line, word, part });
}

/// `cents` as a share of the lane at the word `(line, word)` (its first
/// note's scale), as the pointer's drag gives it.
fn up(s: &State, (line, word): (usize, usize), cents: f64) -> f64 {
    let notes = &s.karaoke.singing.notes;
    let k = (notes.lines[line].notes.iter()).position(|n| n.word == word);
    cents / notes.lane_reach(line, k.unwrap()).unwrap()
}

/// A drag of the word at `at` by `secs` across or `cents` up, let go of.
fn drag(s: &mut State, at: (usize, usize), part: Part, (secs, cents): (f64, f64)) {
    hold(s, at, part);
    let across = secs != 0.0;
    let up = up(s, at, cents);
    act(s, EditAct::Drag { secs, up, across });
    act(s, EditAct::Drop);
}

/// Whether `pin` is set within a hair of `want`.
fn pinned(pin: Option<(f64, f64)>, want: (f64, f64)) -> bool {
    pin.is_some_and(|(a, b)| (a - want.0).abs() < 1e-6 && (b - want.1).abs() < 1e-6)
}

fn word(s: &State, line: usize, word: usize) -> jodel_lyrics::Word {
    edit(s).editor.lyrics.lines[line].words[word].clone()
}

/// The undo and redo there are of the song.
pub(super) fn depth(s: &State) -> (usize, usize) {
    s.history.depth(Scope::lyrics(&path()))
}

/// Reset and follow change only their own part of the editor view.
#[test]
fn editor_zoom_reset_and_follow_are_independent() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let press = |s: &mut State, c| {
        let Some(Meaning::Op(key)) = lookup(s, Key::ch(c)) else {
            panic!("no binding for {c}")
        };
        assert!(!op(s, key).iter().any(|e| matches!(e, Effect::Engine(_))));
    };
    let before = edit(&s).editor.clone();
    for inspect in [false, true] {
        if inspect {
            act(&mut s, EditAct::Inspect(inspect::Act::Toggle));
        }
        let i = &mut edit_mut(&mut s).unwrap().inspector;
        i.view.hold(12.);
        i.zoom = 2.;
        press(&mut s, 'z');
        assert_eq!(edit(&s).inspector.magnification(), 1.);
        assert_eq!(edit(&s).inspector.lane_zoom().focus(5.), 12.);
        act(&mut s, EditAct::Inspect(inspect::Act::Zoom(8.)));
        press(&mut s, '.');
        assert_eq!(edit(&s).inspector.lane_zoom().focus(5.), 5.);
        assert_eq!(edit(&s).inspector.magnification(), 2.);
    }
    assert_eq!(edit(&s).editor, before);
}

/// `E` (or `home`, where the keyboard has one) turns Edit Mode on, a song
/// playing going on (no transport command either way), its keys in force
/// before the mode's; `E` again turns it off; it comes and goes over
/// [`SLIDE_MS`].
#[test]
fn shift_e_turns_edit_mode_on_and_off_and_leaves_the_song_playing() {
    let mut s = state();
    s.playing.state = PlayState::Playing;
    for key in [Key::ch('E'), Key::plain(KeyCode::Home)] {
        assert_eq!(lookup(&s, key), Some(Meaning::Op(Op::KaraokeEdit)));
    }
    let transport = |fx: &[Effect]| {
        fx.iter().any(|e| {
            matches!(
                e,
                Effect::Engine(
                    Command::Pause
                        | Command::Resume
                        | Command::Stop
                        | Command::Seek(_)
                        | Command::Play(_)
                        | Command::PlayIn { .. }
                        | Command::PlayAt { .. }
                )
            )
        })
    };
    let fx = op(&mut s, Op::KaraokeEdit);
    assert!(!transport(&fx), "{fx:?}");
    assert!(on(&s));
    let ctx = crate::core::keymap::contexts(&s);
    assert_eq!(ctx[..2], [Context::KaraokeEdit, Context::KaraokeMode]);
    assert_eq!(Scope::shown(&s), Some(Scope::lyrics(&path())));
    // Sliding in.
    s.drawn_ms = Some(s.now_ms + SLIDE_MS / 2);
    assert!(shown(&s) > 0.0 && shown(&s) < 1.0 && moving(&s));
    s.drawn_ms = Some(s.now_ms + SLIDE_MS);
    assert_eq!(shown(&s), 1.0);
    let fx = op(&mut s, Op::KaraokeEdit);
    assert!(!transport(&fx), "{fx:?}");
    assert!(!on(&s) && view(&s).is_some_and(|v| !v.on), "going");
    assert_eq!(Scope::shown(&s), None);
}

/// Edit Mode is for listening: coming on it drops a game pause's count-in,
/// a pause in it (`space`) sets none, and none is left after it.
#[test]
fn edit_mode_leaves_no_count_in_on_resume() {
    let mut s = state();
    s.karaoke.count_in_on_resume = true;
    op(&mut s, Op::KaraokeEdit);
    assert!(!s.karaoke.count_in_on_resume, "dropped as it comes on");
    // The engine's word of a pause in Edit Mode.
    s.playing.state = PlayState::Playing;
    update(
        &mut s,
        Action::Engine(jodel_playback::Event::State(PlayState::Paused)),
    );
    assert!(!s.karaoke.count_in_on_resume, "a pause in it sets none");
    op(&mut s, Op::KaraokeEdit);
    assert!(!on(&s));
    assert!(!s.karaoke.count_in_on_resume, "none after it");
}

/// In Edit Mode `enter` (and Next's other keys) starts no song, with or
/// without a question; `N` and `P` wait for it to be left, a question open
/// or not; undo and redo with a question open only call it off.
#[test]
fn edit_mode_keeps_the_keys_that_would_start_or_change_the_song() {
    let mut s = state();
    s.queue.paths.push(PathBuf::from("/m/b.flac"));
    op(&mut s, Op::KaraokeEdit);
    for key in [Op::Accept, Op::KaraokeNext, Op::Open] {
        let fx = op(&mut s, key);
        assert!(fx.is_empty() && s.karaoke.countdown.is_none(), "{key:?}");
        assert_eq!(s.karaoke.held, Some(0));
    }
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    op(&mut s, Op::KaraokeEdit);
    assert_eq!(edit(&s).asking(), Some(Ask::Leave));
    for key in [Op::Skip, Op::Previous] {
        op(&mut s, key);
        assert_eq!(s.karaoke.held, Some(0), "{key:?}");
        assert!(on(&s));
    }
    // Undo with the question open: called off, the draft as it was.
    let draft = edit(&s).editor.lyrics.clone();
    op(&mut s, Op::Undo);
    assert_eq!(edit(&s).doing, Doing::Idle);
    assert_eq!(edit(&s).editor.lyrics, draft);
    assert_eq!(depth(&s), (1, 0));
}

/// A run Edit Mode was on in is never sung whole: not once the scoring
/// starts over (the notes made anew by an edit, a seek back), only a new
/// run (another song, Next from the start) forgets it.
#[test]
fn a_run_edit_mode_was_on_in_is_not_sung_whole() {
    use crate::core::karaoke::result::{Before, SongResult};
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    op(&mut s, Op::KaraokeEdit);
    act(&mut s, EditAct::Save);
    assert!(!on(&s));
    // The scoring started over as the edits came: still edited.
    let lyrics = shown_lyrics(&s);
    let m = Melody {
        cents: vec![6000; 1600],
        sure: vec![255; 1600],
    };
    s.karaoke
        .singing
        .prepare(&path(), &lyrics, &crate::core::singing::melodic(&m));
    s.karaoke.singing.restart();
    assert!(s.karaoke.run_edited);
    let mut tally = crate::core::singing::Tally::default();
    (tally.hit_words, tally.scored_words, tally.score) = (5, 5, 500);
    let result =
        |edited| SongResult::new("a".into(), (&tally, edited), Vec::new(), 5, Before::First);
    assert!(!result(s.karaoke.run_edited).whole);
    assert!(result(false).whole);
    crate::core::karaoke::new_run(&mut s);
    assert!(!s.karaoke.run_edited);
}

/// A word dragged by its middle across moves in time, set by hand; by an
/// end across, that end; up or down by its middle, its whole pitch by
/// whole semitones from its notes'; by an end, that end onto a semitone, a
/// slide, the other end as it was; each drag one step once let go of,
/// shown at once, nothing saved.
#[test]
fn a_word_is_moved_made_longer_and_its_pitch_set_by_dragging() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    assert!(pinned(word(&s, 0, 1).edit.pin, (11.2, 11.7)));
    assert_eq!(
        edit(&s).editor.selected_word(),
        Some(WordAt { line: 0, word: 1 })
    );
    drag(&mut s, (0, 2), Part::End, (0.3, 0.0));
    assert!(pinned(word(&s, 0, 2).edit.pin, (12.0, 12.8)));
    // "two" on E4 (its notes'), up three semitones and a little.
    let fx = act(
        &mut s,
        EditAct::Hold {
            line: 0,
            word: 1,
            part: Part::Middle,
        },
    );
    assert!(fx.is_empty());
    let (a, b) = (up(&s, (0, 1), 310.0), up(&s, (0, 1), 290.0));
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.0,
            up: a,
            across: false,
        },
    );
    // Once it went up, across moves it no more.
    act(
        &mut s,
        EditAct::Drag {
            secs: 1.0,
            up: b,
            across: true,
        },
    );
    act(&mut s, EditAct::Drop);
    assert_eq!(word(&s, 0, 1).edit.pitch, Some((6700.0, 6700.0)));
    assert!(pinned(word(&s, 0, 1).edit.pin, (11.2, 11.7)));
    // Its end down two: a slide from G4 to F4.
    drag(&mut s, (0, 1), Part::End, (0.0, -200.0));
    assert_eq!(word(&s, 0, 1).edit.pitch, Some((6700.0, 6500.0)));
    // "one" (C4 from its notes, not set by hand): its start up a little
    // more than a tone, onto D4; its end where it was.
    drag(&mut s, (0, 0), Part::Start, (0.0, 230.0));
    assert_eq!(word(&s, 0, 0).edit.pitch, Some((6200.0, 6000.0)));
    // Shown as edited, a step each, nothing saved.
    assert_eq!(*shown_lyrics(&s), edit(&s).editor.lyrics);
    assert_eq!(depth(&s), (5, 0));
    assert!(edit(&s).editor.unsaved());
}

/// While a word is dragged its notes follow it, the scoring kept (nothing
/// of the run starts over); let go of, the lyrics as edited are the notes'
/// and the scoring starts over once.
#[test]
fn a_drag_moves_the_notes_without_starting_the_scoring_over() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let starts = s.karaoke.singing.starts();
    hold(&mut s, (0, 1), Part::Middle);
    assert!(holding(&s));
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.3,
            up: 0.0,
            across: true,
        },
    );
    let lyrics = shown_lyrics(&s);
    s.karaoke.singing.renote(&lyrics);
    let two = (s.karaoke.singing.notes.lines[0].notes.iter()).find(|n| n.word == 1);
    assert!(
        two.is_some_and(|n| (n.start - 11.3).abs() < 1e-6),
        "{two:?}"
    );
    assert_eq!(s.karaoke.singing.starts(), starts);
    act(&mut s, EditAct::Drop);
    assert!(!holding(&s));
}

/// A word with no pitch scale on the lane (its notes not the song's) is
/// still moved across; up and down does nothing to it.
#[test]
fn a_word_without_a_pitch_scale_still_moves_in_time() {
    let mut s = state();
    s.karaoke.singing = crate::core::singing::Singing::default();
    op(&mut s, Op::KaraokeEdit);
    hold(&mut s, (0, 1), Part::Middle);
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.0,
            up: 0.5,
            across: false,
        },
    );
    act(&mut s, EditAct::Drop);
    assert_eq!(word(&s, 0, 1).edit.pitch, None);
    hold(&mut s, (0, 1), Part::Middle);
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.2,
            up: 0.0,
            across: true,
        },
    );
    act(&mut s, EditAct::Drop);
    assert!(pinned(word(&s, 0, 1).edit.pin, (11.2, 11.7)));
}

/// A click selects a word; `delete` takes it out (and with nothing
/// selected does nothing); a double click writes it, kept with enter, left
/// as it was with esc; a double click on a line writes the line (words
/// put in among it); a press elsewhere while writing keeps the text.
#[test]
fn words_are_selected_taken_out_and_written_and_lines_written() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::KaraokeEditDelete);
    assert_eq!(edit(&s).editor.lyrics, song(), "nothing selected");
    let click = |s: &mut State, at: (usize, usize)| {
        hold(s, at, Part::Middle);
        act(s, EditAct::Drop);
    };
    click(&mut s, (1, 0));
    op(&mut s, Op::KaraokeEditDelete);
    assert_eq!(edit(&s).editor.lyrics.lines[1].text(), "five");
    // Written: a double click (the second soon after).
    s.now_ms += DOUBLE_CLICK_MS * 2;
    click(&mut s, (0, 0));
    s.now_ms += DOUBLE_CLICK_MS / 2;
    click(&mut s, (0, 0));
    assert!(writing(&s));
    assert_eq!(
        lookup(&s, Key::plain(KeyCode::Enter)),
        Some(Meaning::Op(Op::Accept))
    );
    // `E` is a letter of the text, not leaving.
    for c in ['z', '.', 'E'] {
        assert!(!matches!(
            lookup(&s, Key::ch(c)),
            Some(Meaning::Op(
                Op::KaraokeEditZoomReset | Op::KaraokeEditFollow | Op::KaraokeEdit
            ))
        ));
    }
    act(&mut s, EditAct::Draft("won".into()));
    op(&mut s, Op::Accept);
    assert!(!writing(&s));
    assert_eq!(edit(&s).editor.lyrics.lines[0].text(), "won two three");
    // Left as it was with esc.
    s.now_ms += DOUBLE_CLICK_MS * 2;
    click(&mut s, (0, 1));
    click(&mut s, (0, 1));
    act(&mut s, EditAct::Draft("to".into()));
    op(&mut s, Op::Back);
    assert!(!writing(&s) && on(&s), "esc left the text, not Edit Mode");
    assert_eq!(edit(&s).editor.lyrics.lines[0].text(), "won two three");
    // A line: its backing words, a word put in; kept by a press elsewhere.
    s.now_ms += DOUBLE_CLICK_MS * 2;
    act(&mut s, EditAct::PressLine(1));
    act(&mut s, EditAct::PressLine(1));
    assert_eq!(
        edit(&s).writing(),
        Some(&Writing::of(Target::Line(1), "five".into()))
    );
    act(&mut s, EditAct::Draft("(oh) five alive".into()));
    hold(&mut s, (0, 0), Part::Middle);
    act(&mut s, EditAct::Drop);
    let line = &edit(&s).editor.lyrics.lines[1];
    assert_eq!(line.text(), "(oh) five alive");
    assert!(line.words[0].backing);
    // Every change one step; nothing saved; the song shows the draft.
    assert_eq!(depth(&s), (3, 0));
    assert_eq!(shown_lyrics(&s).lines[1].text(), "(oh) five alive");
}

/// Save writes the complete draft once. A late timing cannot replace it.
#[test]
fn save_keeps_the_whole_draft_even_if_a_stale_timing_arrives() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    let fx = act(&mut s, EditAct::Save);
    let saved = saves(&fx);
    assert_eq!(saved.len(), 1);
    let edits = saved[0].clone().expect("edits");
    assert!(pinned(edits.lines[0].words[1].edit.pin, (11.2, 11.7)));
    assert!(!edit(&s).editor.unsaved() && on(&s));
    assert!(saves(&act(&mut s, EditAct::Save)).is_empty());
    assert_eq!(edits, edit(&s).editor.lyrics);
    // Saved, not audited: the user's work, never timed again.
    assert_eq!(edits.timing.origin.hand(), Some(Hand::Saved));
    assert!(!view(&s).unwrap().audited);
    // A stale calculation for the same words cannot overwrite a save.
    let mut timed = edit(&s).editor.lyrics.clone();
    timed.lines[0].words[2].start = Some(11.75);
    let answer = crate::work::lyrics::Answer::Found {
        lyrics: edits.clone(),
        timed: Some(timed.clone()),
        found: Some(Box::new(song())),
    };
    update(&mut s, Action::Lyrics(path(), answer));
    assert_eq!(edit(&s).editor.lyrics, edits);
    assert_eq!(*shown_lyrics(&s), edits);
    assert!(!edit(&s).editor.unsaved());
    // A timing of other words (the song's as found) while a draft is under
    // way: the draft stays what the song shows.
    drag(&mut s, (1, 0), Part::Middle, (-0.2, 0.0));
    let draft = edit(&s).editor.lyrics.clone();
    let answer = crate::work::lyrics::Answer::Found {
        lyrics: song(),
        timed: Some(song()),
        found: Some(Box::new(song())),
    };
    update(&mut s, Action::Lyrics(path(), answer));
    assert_eq!(*shown_lyrics(&s), draft);
}

#[test]
fn a_stale_read_cannot_replace_the_reopened_editors_takes() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::KaraokeEdit);
    let retry = reading(&s);
    assert_ne!(retry, id);
    let mut b = song();
    b.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc", 27));
    update(
        &mut s,
        Action::Lyrics(
            path(),
            crate::work::lyrics::Answer::Found {
                lyrics: song(),
                timed: Some(b.clone()),
                found: Some(Box::new(song())),
            },
        ),
    );
    assert!(read(&mut s, id, Err("old read".into()), None).is_empty());
    assert_eq!(reading(&s), retry);
    read(&mut s, retry, Ok(vec![Arc::new(b.clone())]), Some(vec![]));
    act(&mut s, EditAct::Show(Showing::Take(0)));
    assert_eq!(*shown_lyrics(&s), b);
}

#[test]
fn inspector_tracks_take_escape_before_editor_shortcuts() {
    use inspect::Act::*;
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.));
    let before = edit(&s).editor.clone();
    act(&mut s, EditAct::Inspect(Toggle));
    act(&mut s, EditAct::Inspect(Tracks));
    for key in [Op::KaraokeEditDelete, Op::Undo, Op::Redo, Op::Back] {
        op(&mut s, key);
    }
    assert_eq!(edit(&s).editor, before);
    assert!(!edit(&s).inspector.tracks);
    assert!(edit(&s).asking().is_none());
}
#[test]
fn inspector_zoom_is_continuous_bounded_and_shared_across_takes() {
    use inspect::Act::*;
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    act(&mut s, EditAct::Inspect(Toggle));
    let before = edit(&s).editor.clone();
    for (lines, want) in [
        (0.5, 2f64.powf(0.5 / 8.)),
        (-0.5, 1.),
        (1000., 16.),
        (-1000., 0.25),
    ] {
        assert!(act(&mut s, EditAct::Inspect(Zoom(lines))).is_empty());
        assert_eq!(edit(&s).inspector.magnification(), want);
    }
    assert_eq!(edit(&s).editor, before);
}

#[test]
fn inspector_is_read_only_and_rejects_stale_voice_results() {
    use inspect::Act::*;
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    let mut old = song();
    old.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc", 27));
    old.lines[0].words[0].raw = Some((2., 3.));
    let fx = act(&mut s, EditAct::Inspect(Toggle));
    read(&mut s, id, Ok(vec![Arc::new(old)]), Some(vec![]));
    let kinds = |s: &State| rows_shown(s).iter().map(|r| r.kind).collect::<Vec<_>>();
    assert_eq!(kinds(&s), [TrackKind::Aligner(27)]);
    let before = edit(&s).editor.clone();
    act(&mut s, EditAct::Show(Showing::Take(0)));
    assert_eq!(rows_shown(&s)[0].kind, TrackKind::RawCtc);
    assert_eq!(rows_shown(&s)[0].marks[0].start, 2.);
    act(&mut s, EditAct::Inspect(Row(TrackKind::RawCtc)));
    assert_eq!(kinds(&s), [TrackKind::Aligner(27)]);
    assert!(act(&mut s, EditAct::Inspect(Toggle)).is_empty());
    assert!(act(&mut s, EditAct::Inspect(Toggle)).is_empty());
    let [Effect::InspectVoice(p, serial)] = fx.as_slice() else {
        panic!()
    };

    assert_eq!(p, &path());
    evidence(&mut s, serial + 1, Err(NoTracks::Unavailable("old".into())));
    assert_eq!(edit(&s).inspector.read.pending(), Some(*serial));
    act(&mut s, EditAct::Show(Showing::Draft));
    assert_eq!(edit(&s).editor, before);
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::KaraokeEdit);
    act(&mut s, EditAct::Inspect(Toggle));
    assert!(edit(&s).inspector.read.pending().is_some());
    evidence(&mut s, *serial, Err(NoTracks::Unavailable("old".into())));
    assert!(edit(&s).inspector.read.pending().is_some());
    assert!(!matches!(
        edit(&s).inspector.read,
        inspect::Read::Unavailable
    ));
    assert!(s.karaoke.written.is_empty());
}

/// Inspect on a song not prepared says so on its panel (not as news), and
/// reads the tracks again once its preparation tells they are kept, also
/// when told while a read is under way (its answer then dropped); a read
/// that fails is news; another song's preparation asks nothing.
#[test]
fn a_song_not_prepared_is_read_again_once_prepared() {
    use crate::work::lyrics::evidence::Standing;
    use crate::work::lyrics::tracks::NotPrepared;
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let fx = act(&mut s, EditAct::Inspect(inspect::Act::Toggle));
    let [Effect::InspectVoice(_, id)] = fx.as_slice() else {
        panic!("{fx:?}")
    };
    let why = NotPrepared::Evidence(Standing::Missing);
    let not_prepared = || NoTracks::NotPrepared {
        why: why.clone(),
        gave_up: None,
    };
    // Told while the read is under way: read again, the first one dropped.
    let prepared = |s: &mut State, path: PathBuf| update(s, Action::TracksPrepared(path, Ok(())));
    let fx = prepared(&mut s, path());
    let [Effect::InspectVoice(_, second)] = fx.as_slice() else {
        panic!("{fx:?}")
    };
    assert_ne!(second, id);
    evidence(&mut s, *id, Err(not_prepared()));
    assert_eq!(edit(&s).inspector.read.pending(), Some(*second), "dropped");
    evidence(&mut s, *second, Err(not_prepared()));
    let shown = inspect::Read::NotPrepared {
        why: why.clone(),
        gave_up: None,
    };
    assert_eq!(edit(&s).inspector.read, shown);
    assert!(s.message.is_none(), "not news");
    // Given up on this run: said where it shows, nothing read.
    let gave_up = Action::TracksPrepared(path(), Err("no speech model is here".into()));
    assert!(update(&mut s, gave_up).is_empty());
    let said = inspect::Read::NotPrepared {
        why: why.clone(),
        gave_up: Some("no speech model is here".into()),
    };
    assert_eq!(edit(&s).inspector.read, said);
    assert!(prepared(&mut s, PathBuf::from("another.flac")).is_empty());
    let fx = prepared(&mut s, path());
    let [Effect::InspectVoice(p, again)] = fx.as_slice() else {
        panic!("{fx:?}")
    };
    assert_eq!(
        (p, edit(&s).inspector.read.pending()),
        (&path(), Some(*again))
    );
    evidence(&mut s, *again, Err(NoTracks::Unavailable("gone".into())));
    assert_eq!(edit(&s).inspector.read, inspect::Read::Unavailable);
    assert!(s.message.is_some(), "news");
}
#[test]
fn comparing_is_read_only_and_returns_to_the_exact_draft() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let mut old = song();
    old.lines[0].words[0].start = Some(2.);
    old.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc", 12));
    let mut new = old.clone();
    new.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc", 24));
    let id = reading(&s);
    read(&mut s, id + 1, Ok(vec![]), Some(vec![]));
    assert_eq!(reading(&s), id);
    let takes = vec![Arc::new(old.clone()), Arc::new(new.clone())];
    read(&mut s, id, Ok(takes), Some(vec![]));
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.));
    let draft = (*shown_lyrics(&s)).clone();
    let before = depth(&s);
    assert!(saves(&act(&mut s, EditAct::Show(Showing::Take(0)))).is_empty());
    assert_eq!(*shown_lyrics(&s), old);
    assert!(saves(&act(&mut s, EditAct::Save)).is_empty());
    op(&mut s, Op::Undo);
    assert_eq!(depth(&s), before);
    act(&mut s, EditAct::Show(Showing::Take(1)));
    assert_eq!(*shown_lyrics(&s), new);
    act(&mut s, EditAct::Show(Showing::Draft));
    assert_eq!(*shown_lyrics(&s), draft);
    assert!(edit(&s).editor.unsaved());
    act(&mut s, EditAct::Show(Showing::Take(0)));
    act(&mut s, EditAct::Toggle);
    assert_eq!(*shown_lyrics(&s), draft);
    assert_eq!(edit(&s).asking(), Some(Ask::Leave));
}

#[test]
fn inspector_restores_the_mix_and_discards_preview_evidence() {
    use inspect::Act::*;
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let mix = crate::core::stems::lanes_due(&s);
    let id = reading(&s);
    let mut old = song();
    old.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc", 27));
    old.lines[0].words[0].raw = Some((2., 3.));
    read(&mut s, id, Ok(vec![Arc::new(old)]), Some(vec![]));
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.));
    let draft = edit(&s).editor.clone();
    act(&mut s, EditAct::Inspect(Toggle));
    use crate::core::desk::StripKind;
    act(&mut s, EditAct::Inspect(Solo));
    assert!(!edit(&s).inspector.solo);
    let path = s.queue.paths[0].clone();
    s.facts.entry(path).or_default().stems = Some(true);
    for k in [StripKind::Vocals, StripKind::Bass] {
        let strip = &mut s.desk.strips[k.index()];
        strip.mute = k == StripKind::Vocals;
        strip.solo = k == StripKind::Bass;
        act(&mut s, EditAct::Inspect(Solo));
        assert!(!edit(&s).inspector.solo);
        s.desk.strips[k.index()] = Default::default();
    }
    act(&mut s, EditAct::Inspect(Solo));
    assert_eq!(crate::core::stems::lanes_due(&s), [0., 0., 1., 0.]);
    let raw = |s: &State| rows_shown(s).iter().any(|r| r.kind == TrackKind::RawCtc);
    act(&mut s, EditAct::Show(Showing::Take(0)));
    assert!(raw(&s));
    act(&mut s, EditAct::Toggle);
    act(&mut s, EditAct::Stay);
    assert!(!raw(&s));
    act(&mut s, EditAct::Inspect(Toggle));
    assert_eq!(crate::core::stems::lanes_due(&s), mix);
    assert_eq!(edit(&s).editor, draft);
}

/// The vocal tracks read while a word is held show at once (the rows are
/// made from the state as they are drawn), the word still held.
#[test]
fn vocal_tracks_arriving_during_a_drag_show_at_once() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    act(&mut s, EditAct::Inspect(inspect::Act::Toggle));
    let id = edit(&s).inspector.read.pending().unwrap();
    hold(&mut s, (0, 1), Part::Middle);
    let ev = inspect::Evidence::of(crate::work::lyrics::tracks::VocalTracks {
        spectrum: crate::work::lyrics::tracks::Spectrum(vec![[0; 64]; 32]),
        ..Default::default()
    });
    evidence(&mut s, id, Ok(Arc::new(ev)));
    assert!(rows_shown(&s)[0].spectrum.is_some());
    assert!(holding(&s));
}

#[test]
fn inspector_audit_stays_fixed_during_a_drag() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    act(&mut s, EditAct::Inspect(inspect::Act::Toggle));
    act(&mut s, EditAct::Audit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.));
    let rows = rows_shown(&s);
    let audit = rows.iter().find(|r| r.kind == TrackKind::Audit).unwrap();
    assert_eq!(audit.marks[1].start, 11.);
    assert_ne!(edit(&s).waveform.lines[0].words[1].start, Some(11.));
}

#[test]
fn confirm_without_changes_freezes_the_displayed_timing() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let fx = act(&mut s, EditAct::Audit);
    let snapshot = saves(&fx).remove(0).unwrap();
    assert_eq!(snapshot.timing.origin.hand(), Some(Hand::Audited));
    assert_eq!(snapshot, hand(&song(), Hand::Audited));
    assert!(view(&s).unwrap().audited);
    assert!(!edit(&s).editor.unsaved());
}

/// Leaving with edits not saved asks: Keep editing stays; Discard puts the
/// lyrics as saved back (shown at once; undone, the draft comes back) and
/// leaves; Save saves and leaves. Without edits it leaves at once.
#[test]
fn leaving_with_edits_not_saved_asks_save_discard_or_keep_editing() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    op(&mut s, Op::KaraokeEdit);
    assert_eq!(edit(&s).asking(), Some(Ask::Leave));
    // Esc (or E) again: Keep editing.
    op(&mut s, Op::Back);
    assert_eq!(edit(&s).asking(), None);
    assert!(on(&s));
    op(&mut s, Op::KaraokeEdit);
    act(&mut s, EditAct::Discard);
    assert!(!on(&s));
    assert_eq!(*shown_lyrics(&s), song());
    // Back on, the edits undone back: a draft again.
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::Undo);
    assert!(pinned(word(&s, 0, 1).edit.pin, (11.2, 11.7)));
    assert!(edit(&s).editor.unsaved());
    // Asked, enter: Save, and out.
    op(&mut s, Op::KaraokeEdit);
    let fx = op(&mut s, Op::Accept);
    assert_eq!(saves(&fx).len(), 1);
    assert!(!on(&s));
    // Nothing unsaved: out at once.
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::KaraokeEdit);
    assert!(!on(&s));
}

/// Undo and redo in Edit Mode: each change put back as a draft, the word
/// it changed selected; not saved; another song's steps are not its.
#[test]
fn undo_and_redo_put_the_draft_back_a_gesture_at_a_time() {
    let mut s = state();
    // Another song's step, from before.
    let other = Scope::lyrics(std::path::Path::new("/m/b.flac"));
    assert_ne!(other, Scope::lyrics(&path()));
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    drag(&mut s, (1, 1), Part::Start, (-0.1, 0.0));
    assert_eq!(depth(&s), (2, 0));
    assert_eq!(s.history.depth(other), (0, 0));
    assert_eq!(
        view(&s).unwrap().steps,
        Steps {
            undo: true,
            redo: false
        }
    );
    let fx = op(&mut s, Op::Undo);
    assert!(saves(&fx).is_empty());
    assert_eq!(word(&s, 1, 1).edit.pin, None);
    assert_eq!(
        edit(&s).editor.selected_word(),
        Some(WordAt { line: 1, word: 1 })
    );
    op(&mut s, Op::Undo);
    assert_eq!(edit(&s).editor.lyrics, song());
    assert_eq!(*shown_lyrics(&s), song());
    op(&mut s, Op::Redo);
    assert!(pinned(word(&s, 0, 1).edit.pin, (11.2, 11.7)));
    assert_eq!(depth(&s), (1, 1));
    // Out of Edit Mode undo is none of its.
    act(&mut s, EditAct::Save);
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::Undo);
    assert_eq!(depth(&s), (1, 1));
}

/// Revert asks first; answered, every edit of the song is forgotten at
/// once: the song as detected in the draft's place (and no labels), saved
/// so (no edits written: the record set aside), nothing timed; Edit Mode,
/// Inspect and its zoom as they were; undone, the edits come back as a
/// draft. Called off, nothing.
#[test]
fn revert_asks_then_shows_the_song_as_detected_in_edit_mode() {
    use labels::LabelKind::*;
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    let mut detected = song();
    detected.lines[0].words[0].start = Some(9.5);
    let detected = Arc::new(detected);
    read_detected(&mut s, id, (Ok(vec![]), Some(vec![])), Ok(detected.clone()));
    act(&mut s, EditAct::Inspect(inspect::Act::Toggle));
    act(&mut s, EditAct::Inspect(inspect::Act::Zoom(2.0)));
    let zoom = edit(&s).inspector.lane_zoom();
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    place(&mut s, Breath, (12.0, 13.0));
    act(&mut s, EditAct::Save);
    let fx = ask_revert(&mut s);
    assert_eq!(edit(&s).asking(), Some(Ask::Revert));
    assert!(detected_asked(&fx).is_some(), "read again");
    act(&mut s, EditAct::Stay);
    assert_eq!(edit(&s).asking(), None);
    ask_revert(&mut s);
    let fx = op(&mut s, Op::Accept);
    assert_eq!(saves(&fx), [None], "the record set aside");
    assert!(!fx.iter().any(|e| matches!(e, Effect::LyricVersions(..))));
    assert!(on(&s) && edit(&s).asking().is_none());
    assert!(edit(&s).inspector.open, "Inspect stays open");
    assert_eq!(edit(&s).inspector.lane_zoom(), zoom, "at its zoom");
    assert_eq!(edit(&s).editor.lyrics, *detected);
    assert_eq!(shown_lyrics(&s), detected);
    assert!(edit(&s).labels.list().is_empty());
    assert!(!edit(&s).unsaved());
    // The record set aside, answered: nothing waits, nothing is asked.
    assert!(matches!(
        s.karaoke.written.get(&path()),
        Some(Written::Reverted {
            lands: Lands::ByAck,
            ..
        })
    ));
    // A look-up's answer from before Revert (the text found, untimed):
    // dropped, nothing asked.
    let stale = crate::work::lyrics::Answer::Found {
        lyrics: song(),
        timed: None,
        found: Some(Box::new(song())),
    };
    let fx = update(&mut s, Action::Lyrics(path(), stale));
    assert!(fx.is_empty(), "{fx:?}");
    assert_eq!(shown_lyrics(&s), detected);
    assert_eq!(edit(&s).editor.lyrics, *detected);
    let serial = waiting_serial(&s);
    let fx = update(
        &mut s,
        Action::LyricsWritten(path(), WriteAck::Reverted(serial)),
    );
    // Nothing but the song checked again (what is kept changed).
    let checked = |e: &Effect| matches!(e, Effect::VerifyUrgent(_));
    assert!(
        !s.karaoke.written.contains_key(&path()) && fx.iter().all(checked),
        "{fx:?}"
    );
    assert_eq!(edit(&s).editor.lyrics, *detected, "the draft as it was");
    // Undone: the edits as a draft again, not saved.
    op(&mut s, Op::Undo);
    assert!(pinned(word(&s, 0, 1).edit.pin, (11.2, 11.7)));
    assert_eq!(edit(&s).labels.list(), [label(Breath, 12.0, 13.0)]);
    assert!(edit(&s).unsaved());
}

/// Without the song's timing as detected (not read yet, or none kept),
/// Revert is still offered: the words as found take the edits' place, the
/// record is set aside and the song looked up again, its words timed again
/// (said); its own answer does not land it, the first answer of the words
/// timed again does, and Edit Mode takes their timing.
#[test]
fn revert_without_the_song_as_detected_times_the_words_as_found_again() {
    use crate::work::lyrics::Answer;
    for detected in [
        None,
        Some(Err("no detected timing is kept for it".to_owned())),
    ] {
        let mut s = state();
        let edits = hand(&song(), Hand::Saved);
        if let Some(SongLyrics::Found { lyrics, shown, .. }) = s.karaoke.lyrics.get_mut(&path()) {
            *lyrics = Arc::new(edits.clone());
            *shown = lyrics.clone();
        }
        op(&mut s, Op::KaraokeEdit);
        let id = reading(&s);
        if let Some(detected) = detected.clone() {
            read_detected(&mut s, id, (Ok(vec![]), Some(vec![])), detected);
        }
        ask_revert(&mut s);
        assert_eq!(edit(&s).asking(), Some(Ask::Revert), "{detected:?}");
        let fx = act(&mut s, EditAct::Revert);
        let forget = EditsWrite::Forget {
            serial: waiting_serial(&s),
            detected: None,
        };
        assert!(
            fx.contains(&Effect::SaveLyricEdits(path(), forget)),
            "{fx:?}"
        );
        assert_eq!(edit(&s).editor.lyrics, song(), "the words as found");
        let said = s.message.as_ref().map(|m| m.text.clone());
        assert!(said.unwrap_or_default().contains("timed again"));
        // Its own answer: still waiting for the words timed again.
        let serial = waiting_serial(&s);
        update(
            &mut s,
            Action::LyricsWritten(path(), WriteAck::Reverted(serial)),
        );
        assert!(s.karaoke.written.contains_key(&path()));
        // The words as found, timed again: Revert landed, taken.
        let mut timed = song();
        timed.lines[0].words[0].start = Some(9.25);
        let answer = Answer::Found {
            lyrics: song(),
            timed: Some(timed.clone()),
            found: Some(Box::new(song())),
        };
        update(&mut s, Action::Lyrics(path(), answer));
        assert!(!s.karaoke.written.contains_key(&path()), "{detected:?}");
        assert_eq!(edit(&s).editor.lyrics, timed);
        assert!(!edit(&s).unsaved());
    }
}

/// Left any other way than its own (Karaoke mode left round its keys, the
/// song gone on to the next), Edit Mode goes and its edits not saved are
/// saved, and said; with nothing unsaved, nothing is written.
#[test]
fn edit_mode_left_another_way_saves_its_edits() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    let draft = edit(&s).editor.lyrics.clone();
    let fx = update(&mut s, Action::ShowSide(Side::Karaoke));
    assert!(s.karaoke.edit.is_none());
    assert_eq!(saves(&fx).len(), 1);
    assert_eq!(*shown_lyrics(&s), hand(&draft, Hand::Saved));
    assert!(s
        .message
        .as_ref()
        .is_some_and(|m| m.text.contains("Saving")));
    let mut s = state();
    s.queue.paths.push(PathBuf::from("/m/b.flac"));
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    s.karaoke.held = Some(1);
    let now = s.now_ms + 1;
    let fx = update(&mut s, Action::Tick(now));
    assert_eq!(saves(&fx).len(), 1);
    assert!(!on(&s));
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let fx = update(&mut s, Action::ShowSide(Side::Karaoke));
    assert!(saves(&fx).is_empty() && s.karaoke.edit.is_none());
}

/// What Edit Mode shows: the word selected and held, as the stage counts
/// them (lines with words), the text written.
#[test]
fn the_view_counts_words_as_the_stage_does() {
    let mut s = state();
    let mut gap = song();
    gap.lines.insert(1, jodel_lyrics::Line::default());
    let gap = Arc::new(gap);
    if let Some(SongLyrics::Found { shown, .. }) = s.karaoke.lyrics.get_mut(&path()) {
        *shown = gap;
    }
    op(&mut s, Op::KaraokeEdit);
    hold(&mut s, (1, 1), Part::End);
    let v = view(&s).unwrap();
    let five = SungWord { line: 1, word: 1 };
    assert_eq!(v.selected, Some(five));
    assert_eq!(
        v.held,
        Some(HeldShown {
            word: five,
            part: Part::End
        })
    );
    act(&mut s, EditAct::Drop);
    act(&mut s, EditAct::PressLine(1));
    act(&mut s, EditAct::PressLine(1));
    let writing = view(&s).unwrap().writing.unwrap();
    assert_eq!((writing.line, writing.word), (1, None));
    assert_eq!(writing.text, "four five");
}

/// A drag up or down by less than half a semitone (a wobble of the hand)
/// changes nothing: no pitch set, no step to undo, the song as it was.
#[test]
fn a_wobble_short_of_a_semitone_changes_nothing() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let before = edit(&s).editor.lyrics.clone();
    for part in [Part::Middle, Part::Start, Part::End] {
        drag(&mut s, (0, 1), part, (0.0, 40.0));
        assert_eq!(edit(&s).editor.lyrics, before, "{part:?}");
        assert_eq!(word(&s, 0, 1).edit.pitch, None, "{part:?}");
    }
    assert_eq!(depth(&s), (0, 0), "no step to undo");
    // Up two semitones and back down, in one drag: nothing either.
    hold(&mut s, (0, 1), Part::Middle);
    let two = up(&s, (0, 1), 200.0);
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.0,
            up: two,
            across: false,
        },
    );
    assert_ne!(edit(&s).editor.lyrics, before);
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.0,
            up: two / 8.0,
            across: false,
        },
    );
    assert_eq!(edit(&s).editor.lyrics, before);
    act(&mut s, EditAct::Drop);
    assert_eq!(depth(&s), (0, 0));
}

/// A word held: `del` does not take it out (nor spoils its drag); `E`
/// lets it go first, so its drag is one step to undo (asked to save, as
/// any edit), and leaving another way saves it.
#[test]
fn keys_while_a_word_is_held_let_it_go_first() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    hold(&mut s, (0, 1), Part::Middle);
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.25,
            up: 0.0,
            across: true,
        },
    );
    let dragged = edit(&s).editor.lyrics.clone();
    op(&mut s, Op::KaraokeEditDelete);
    assert_eq!(edit(&s).editor.lyrics, dragged, "the word held stays");
    assert!(holding(&s));
    // E: let go (one step), then asked about the edit.
    op(&mut s, Op::KaraokeEdit);
    assert!(!holding(&s));
    assert_eq!(depth(&s), (1, 0));
    assert_eq!(edit(&s).asking(), Some(Ask::Leave));
    act(&mut s, EditAct::Stay);
    // Held again and the mode left round its keys: saved, the drag in it.
    hold(&mut s, (0, 2), Part::Middle);
    act(
        &mut s,
        EditAct::Drag {
            secs: 0.25,
            up: 0.0,
            across: true,
        },
    );
    s.screen = Screen::Main;
    let fx = update(&mut s, Action::Tick(1));
    assert_eq!(saves(&fx).len(), 1, "{fx:?}");
    assert_eq!(depth(&s), (2, 0));
}

/// Edit Mode on the song, its takes and its record's `labels` read, and
/// Inspect open.
fn labelling(labels: Vec<labels::Label>) -> State {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    read(&mut s, id, Ok(vec![]), Some(labels));
    act(&mut s, EditAct::Inspect(inspect::Act::Toggle));
    s
}

/// A label of `kind` from `start` to `end`.
fn label(kind: labels::LabelKind, start: f64, end: f64) -> labels::Label {
    labels::Label { kind, start, end }
}

/// A press at `time` on the `label`th label, by `part` of it (as the stage
/// finds it), dragged to each of `to`, let go of.
fn on_lane(s: &mut State, (time, (label, part)): (f64, (usize, Part)), to: &[f64]) {
    let lane = |s: &mut State, a| act(s, EditAct::Label(a));
    use labels::LabelAct;
    lane(s, LabelAct::Press { time, label, part });
    for &t in to {
        lane(s, LabelAct::Drag(t));
    }
    act(s, EditAct::Drop);
}

/// A chip of `kind` carried from the palette, as the frame shows it: over
/// the pill box where it would land at `over`, else off it.
fn carry(s: &mut State, kind: labels::LabelKind, over: Option<(f64, f64)>) {
    update(s, Action::LabelsSeen(labels::Seen::Carry { kind, over }));
}

/// A chip of `kind` carried from the palette over the pill box and let go
/// of there, from `start` to `end`.
fn place(s: &mut State, kind: labels::LabelKind, (start, end): (f64, f64)) -> Vec<Effect> {
    carry(s, kind, None);
    carry(s, kind, Some((start, end)));
    act(s, EditAct::Label(labels::LabelAct::Place))
}

/// The labels' rows.
fn rows(s: &State) -> Vec<usize> {
    edit(s)
        .labels
        .laid()
        .map(|l| l.rows().collect())
        .unwrap_or_default()
}

/// Labels come only from the palette: a chip carried over the pill box is
/// shown where it would land, nothing changed (none while carried off it,
/// none placed let go of there); let go of over the pill box it is placed
/// there. A press on a label's body moves it, on an edge makes it longer
/// or shorter; `delete` takes the one selected out; a right-click hears its
/// stretch (shift held, the voice alone), changing nothing. Each change is
/// one step to undo and redo, nothing saved until Save; the number keys
/// pick nothing.
#[test]
fn labels_are_placed_moved_resized_and_taken_out_a_step_each() {
    use labels::{LabelAct, LabelKind::*};
    let mut s = labelling(vec![]);
    let list = |s: &State| edit(s).labels.list().to_vec();
    assert!(
        lookup(&s, Key::ch('3')).is_none(),
        "no kind picked by a key"
    );
    carry(&mut s, Spoken, None);
    assert_eq!(view(&s).unwrap().labels.carrying, Some(Spoken));
    assert_eq!(edit(&s).carried(), None);
    carry(&mut s, Spoken, Some((12.0, 13.0)));
    assert_eq!(edit(&s).carried(), Some((label(Spoken, 12.0, 13.0), 0)));
    assert_eq!(edit(&s).held_span(), Some((12.0, 13.0)), "its guides");
    carry(&mut s, Spoken, None);
    act(&mut s, EditAct::Label(LabelAct::Place));
    assert!(list(&s).is_empty() && edit(&s).carrying().is_none());
    assert_eq!(depth(&s), (0, 0));
    place(&mut s, ExtraSinging, (12.0, 13.0));
    place(&mut s, Breath, (12.2, 12.8));
    assert_eq!(edit(&s).carrying(), None);
    assert_eq!(
        list(&s),
        [label(ExtraSinging, 12.0, 13.0), label(Breath, 12.2, 12.8)]
    );
    assert_eq!(depth(&s), (2, 0));
    assert!(edit(&s).unsaved() && view(&s).unwrap().primary == Primary::Save);
    // The body moved, then the start and the end.
    on_lane(&mut s, (12.5, (0, Part::Middle)), &[14.5]);
    assert_eq!(list(&s)[0], label(ExtraSinging, 14.0, 15.0));
    on_lane(&mut s, (14.0, (0, Part::Start)), &[13.5]);
    on_lane(&mut s, (15.0, (0, Part::End)), &[16.0]);
    assert_eq!(list(&s)[0], label(ExtraSinging, 13.5, 16.0));
    assert_eq!(depth(&s), (5, 0));
    // A right-click hears it, the mix or the voice alone, and changes
    // nothing.
    for hear in [Hear::Mix, Hear::Voice] {
        let fx = act(&mut s, EditAct::Listen(Clip::Label(0), hear));
        let clip = Audition {
            showing: Showing::Draft,
            of: Excerpt::Label(label(ExtraSinging, 13.5, 16.0)),
            span: 13.5..16.0,
            hear,
        };
        assert!(fx.contains(&Effect::Audition(path(), clip)), "{fx:?}");
    }
    assert_eq!(depth(&s), (5, 0));
    // Selected by a press, taken out by `delete`, one and then the other.
    on_lane(&mut s, (12.5, (1, Part::Middle)), &[]);
    op(&mut s, Op::KaraokeEditDelete);
    assert_eq!(list(&s), [label(ExtraSinging, 13.5, 16.0)]);
    on_lane(&mut s, (15.0, (0, Part::Middle)), &[]);
    op(&mut s, Op::KaraokeEditDelete);
    assert!(list(&s).is_empty());
    assert_eq!(edit(&s).editor.lyrics, song(), "the words untouched");
    op(&mut s, Op::Undo);
    op(&mut s, Op::Undo);
    assert_eq!(
        list(&s),
        [label(ExtraSinging, 13.5, 16.0), label(Breath, 12.2, 12.8)]
    );
    op(&mut s, Op::Redo);
    assert_eq!(list(&s), [label(ExtraSinging, 13.5, 16.0)]);
    assert!(written(&op(&mut s, Op::Redo)).is_empty());
}

/// Save writes the labels with the lyrics (only labels changed, it still
/// saves); Edit Mode on again takes the labels written over a read of the
/// record that overtook the write; Discard puts the labels saved back.
#[test]
fn labels_save_with_the_lyrics_and_come_back() {
    use labels::LabelKind::*;
    let kept = vec![label(Unclear, 1.0, 2.0)];
    let mut s = labelling(kept.clone());
    place(&mut s, Breath, (12.0, 13.0));
    let work = written(&act(&mut s, EditAct::Save)).remove(0).unwrap();
    let labels = vec![label(Unclear, 1.0, 2.0), label(Breath, 12.0, 13.0)];
    assert_eq!(work.labels.as_ref(), Some(&labels));
    assert_eq!(work.lyrics.timing.origin.hand(), Some(Hand::Saved));
    assert!(!edit(&s).unsaved());
    op(&mut s, Op::KaraokeEdit);
    assert!(!on(&s));
    // Back on: the record as read before the write landed.
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    read(&mut s, id, Ok(vec![]), Some(kept.clone()));
    assert_eq!(edit(&s).labels.list(), &labels[..]);
    // A label placed, then discarded on leaving: as saved again.
    act(&mut s, EditAct::Inspect(inspect::Act::Toggle));
    place(&mut s, Breath, (30.0, 31.0));
    op(&mut s, Op::KaraokeEdit);
    assert_eq!(edit(&s).asking(), Some(Ask::Leave));
    act(&mut s, EditAct::Discard);
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    read(&mut s, id, Ok(vec![]), Some(kept));
    assert_eq!(edit(&s).labels.list(), &labels[..]);
}

/// Labels whose record cannot be read are not changed (the lane takes no
/// press), and a save keeps the record's as they are; while a take is
/// shown in the draft's place, none change either.
#[test]
fn labels_not_read_are_left_as_the_record_has_them() {
    use labels::LabelKind::*;
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    read(&mut s, id, Ok(vec![Arc::new(song())]), None);
    act(&mut s, EditAct::Inspect(inspect::Act::Toggle));
    place(&mut s, Breath, (12.0, 13.0));
    assert!(edit(&s).labels.list().is_empty() && !edit(&s).unsaved());
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    let work = written(&act(&mut s, EditAct::Save)).remove(0).unwrap();
    assert_eq!(work.labels, None);
    let mut s = labelling(vec![]);
    if let Some(e) = edit_mut(&mut s) {
        e.takes = Takes::Read(vec![Arc::new(song())]);
    }
    act(&mut s, EditAct::Show(Showing::Take(0)));
    place(&mut s, Breath, (12.0, 13.0));
    assert!(edit(&s).labels.list().is_empty());
}
/// Next rows pages round the rows shown on a window too short for them
/// all, by as many as showed; a row hidden or shown again starts from the
/// first.
#[test]
fn next_rows_pages_round_the_rows_shown() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let mut take = song();
    take.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc", 27));
    let id = reading(&s);
    read(&mut s, id, Ok(vec![Arc::new(take)]), Some(vec![]));
    act(&mut s, EditAct::Inspect(inspect::Act::Toggle));
    let id = edit(&s).inspector.read.pending().unwrap();
    let ev = inspect::Evidence::of(crate::work::lyrics::tracks::VocalTracks {
        spectrum: crate::work::lyrics::tracks::Spectrum(vec![[0; 64]; 32]),
        ..Default::default()
    });
    evidence(&mut s, id, Ok(Arc::new(ev)));
    let first = |s: &State| rows_shown(s)[0].kind;
    let kinds: Vec<_> = rows_shown(&s).iter().map(|r| r.kind).collect();
    assert!(kinds.len() >= 2, "{kinds:?}");
    act(&mut s, EditAct::Inspect(inspect::Act::Page(1)));
    assert_eq!(first(&s), kinds[1]);
    act(
        &mut s,
        EditAct::Inspect(inspect::Act::Page(kinds.len() - 1)),
    );
    assert_eq!(first(&s), kinds[0], "round");
    act(&mut s, EditAct::Inspect(inspect::Act::Page(1)));
    act(&mut s, EditAct::Inspect(inspect::Act::Row(kinds[0])));
    assert_eq!(first(&s), kinds[1]);
    assert_eq!(rows_shown(&s).len(), kinds.len() - 1);
}

/// A word heard on its own plays its stems at its levels where the song's
/// are kept or the GPU separates them; while the GPU is still looked for
/// and none are kept, the whole mix at unity, whatever the levels (never
/// refused).
#[test]
fn audition_plays_the_whole_mix_without_stems() {
    use jodel_playback::MakeStems;
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    s.config.karaoke_voice = 0;
    let w = song().lines[0].words[1].clone();
    s.gpu = crate::core::Gpu::Looking;
    let mix = Heard {
        word: Some(&w),
        hear: Hear::Mix,
    };
    let voice = Heard {
        word: None,
        hear: Hear::Voice,
    };
    assert_eq!(
        crate::core::stems::excerpt(&s, &mix),
        (MakeStems::Never, [1.0; 4])
    );
    assert_eq!(
        crate::core::stems::excerpt(&s, &voice),
        (MakeStems::Never, [1.0; 4]),
        "no voice stem: the mix"
    );
    let path = s.queue.paths[0].clone();
    s.facts.entry(path).or_default().stems = Some(true);
    let (make, gains) = crate::core::stems::excerpt(&s, &mix);
    assert_eq!(make, MakeStems::Kept);
    assert_eq!(gains, crate::core::stems::lanes_for(&s, Some(&w)));
    assert_ne!(gains, [1.0; 4]);
    // The voice alone: the vocals' lane only, as Solo vocals plays it.
    let (make, gains) = crate::core::stems::excerpt(&s, &voice);
    assert_eq!(make, MakeStems::Kept);
    assert_eq!(gains, [0., 0., 1., 0.]);
}

/// A label held (made longer, or moved): `delete` and a right-click on a
/// label do nothing until it is let go of (nothing else is done while
/// something is held), the label then as dragged, one step; with a take
/// shown in the draft's place, `delete` does nothing either.
#[test]
fn delete_and_listen_wait_while_a_label_is_held() {
    use labels::{LabelAct, LabelKind::*};
    let mut s = labelling(vec![label(Unclear, 20.0, 21.0)]);
    let list = |s: &State| edit(s).labels.list().to_vec();
    let lane = |s: &mut State, a| act(s, EditAct::Label(a));
    let heard = |s: &mut State| {
        let fx = act(s, EditAct::Listen(Clip::Label(0), Hear::Mix));
        fx.iter().any(|e| matches!(e, Effect::Audition(..)))
    };
    // One placed from 12 s, held by its end and made longer.
    place(&mut s, Breath, (12.0, 12.5));
    let press = |time, label, part| LabelAct::Press { time, label, part };
    lane(&mut s, press(12.5, 1, Part::End));
    lane(&mut s, LabelAct::Drag(13.0));
    op(&mut s, Op::KaraokeEditDelete);
    assert!(!heard(&mut s));
    act(&mut s, EditAct::Drop);
    assert_eq!(
        list(&s),
        [label(Unclear, 20.0, 21.0), label(Breath, 12.0, 13.0)]
    );
    assert_eq!(depth(&s), (2, 0));
    // Moving the first, its body by a second.
    lane(&mut s, press(20.5, 0, Part::Middle));
    lane(&mut s, LabelAct::Drag(21.5));
    op(&mut s, Op::KaraokeEditDelete);
    assert!(!heard(&mut s));
    act(&mut s, EditAct::Drop);
    assert!(heard(&mut s), "let go of, it is heard");
    assert_eq!(
        list(&s),
        [label(Unclear, 21.0, 22.0), label(Breath, 12.0, 13.0)]
    );
    assert_eq!(depth(&s), (3, 0));
    // Selected (the one moved), a take shown in the draft's place:
    // `delete` does nothing; the draft again, it takes the label out.
    if let Some(e) = edit_mut(&mut s) {
        e.takes = Takes::Read(vec![Arc::new(song())]);
    }
    act(&mut s, EditAct::Show(Showing::Take(0)));
    op(&mut s, Op::KaraokeEditDelete);
    assert_eq!(list(&s).len(), 2);
    act(&mut s, EditAct::Show(Showing::Draft));
    op(&mut s, Op::KaraokeEditDelete);
    assert_eq!(list(&s), [label(Breath, 12.0, 13.0)]);
}

/// A save of labels alone that fails leaves them not saved (leaving asks,
/// Save writes them again, never "Nothing to save"), kept with the failed
/// write: Edit Mode on again has them, not saved.
#[test]
fn a_failed_save_of_labels_keeps_them_to_save_again() {
    use labels::LabelKind::*;
    let mut s = labelling(vec![]);
    place(&mut s, Breath, (12.0, 13.0));
    let placed = vec![label(Breath, 12.0, 13.0)];
    let first = written(&act(&mut s, EditAct::Save)).remove(0).unwrap();
    assert_eq!(first.labels.as_ref(), Some(&placed));
    fail_write(&mut s);
    assert!(edit(&s).unsaved(), "not saved");
    let again = written(&act(&mut s, EditAct::Save)).remove(0).unwrap();
    assert_eq!(again.labels.as_ref(), Some(&placed));
    fail_write(&mut s);
    op(&mut s, Op::KaraokeEdit);
    assert_eq!(edit(&s).asking(), Some(Ask::Leave));
    act(&mut s, EditAct::Discard);
    assert!(matches!(
        s.karaoke.written.get(&path()),
        Some(Written::Failed(w)) if w.labels.as_ref() == Some(&placed)
    ));
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    read(&mut s, id, Ok(vec![]), Some(vec![]));
    assert_eq!(edit(&s).labels.list(), &placed[..]);
    assert!(edit(&s).unsaved());
}

/// What Edit Mode knows of the labels before its read comes is never lost
/// to that read: after Revert (none, the record set aside: a read of the
/// old record left aside), a write in flight (its labels, a Save before the
/// read carrying them), an undo (the labels it put back, saved over the
/// record's).
#[test]
fn labels_known_before_the_read_outlast_it() {
    use labels::LabelKind::*;
    let old = vec![label(Unclear, 1.0, 2.0)];
    // Revert, then a stale read of the record set aside.
    let mut s = labelling(old.clone());
    ask_revert(&mut s);
    act(&mut s, EditAct::Revert);
    assert!(on(&s), "Revert stays in Edit Mode");
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    read(&mut s, id, Ok(vec![]), Some(old.clone()));
    assert!(edit(&s).labels.list().is_empty() && !edit(&s).unsaved());
    // A Save in flight: on again, a Save before the read carries its labels.
    let mut s = labelling(vec![]);
    place(&mut s, Breath, (12.0, 13.0));
    let placed = vec![label(Breath, 12.0, 13.0)];
    act(&mut s, EditAct::Save);
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::KaraokeEdit);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    let work = written(&act(&mut s, EditAct::Save)).remove(0).unwrap();
    assert_eq!(work.labels.as_ref(), Some(&placed));
    let id = reading(&s);
    read(&mut s, id, Ok(vec![]), Some(old.clone()));
    assert_eq!(edit(&s).labels.list(), &placed[..]);
    // An undo before the read: the labels it put back, not saved.
    let mut s = labelling(old.clone());
    place(&mut s, Breath, (12.0, 13.0));
    act(&mut s, EditAct::Save);
    s.karaoke.written.clear();
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::Undo);
    assert_eq!(edit(&s).labels.list(), &old[..]);
    let id = reading(&s);
    let both = vec![label(Unclear, 1.0, 2.0), label(Breath, 12.0, 13.0)];
    read(&mut s, id, Ok(vec![]), Some(both));
    assert_eq!(edit(&s).labels.list(), &old[..]);
    assert!(edit(&s).unsaved());
    let work = written(&act(&mut s, EditAct::Save)).remove(0).unwrap();
    assert_eq!(work.labels, Some(old));
}

/// A labels-only save made while an earlier save is in flight is not
/// landed by the earlier one's answers (the same words): Edit Mode on again
/// has its labels, never the record's read from before it was written.
#[test]
fn an_earlier_write_s_answer_does_not_land_a_later_one() {
    use labels::LabelKind::*;
    let mut s = labelling(vec![]);
    place(&mut s, Breath, (12.0, 13.0));
    let a = vec![label(Breath, 12.0, 13.0)];
    let first = written(&act(&mut s, EditAct::Save)).remove(0).unwrap();
    place(&mut s, Breath, (20.0, 21.0));
    let b = vec![label(Breath, 12.0, 13.0), label(Breath, 20.0, 21.0)];
    let second = written(&act(&mut s, EditAct::Save)).remove(0).unwrap();
    assert_eq!(second.labels.as_ref(), Some(&b));
    assert_ne!(first.serial, second.serial);
    // The first write's answers: kept, then the record with its words.
    let kept = crate::work::lyrics::WriteAck::Kept(first.serial);
    update(&mut s, Action::LyricsWritten(path(), kept));
    let answer = crate::work::lyrics::Answer::Found {
        lyrics: first.lyrics.clone(),
        timed: Some(first.lyrics.clone()),
        found: Some(Box::new(song())),
    };
    update(&mut s, Action::Lyrics(path(), answer));
    assert_eq!(writing_serial(&s), Some(second.serial), "still in flight");
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    read(&mut s, id, Ok(vec![]), Some(a));
    assert_eq!(edit(&s).labels.list(), &b[..]);
    assert!(!edit(&s).unsaved());
}

/// A chip let go of over the pill box places its label there, as carried
/// (never before the song's start: moved later whole), selected, one step
/// each, in the row it was shown in: under every label it overlaps, of any
/// kind; let go of off it, none.
#[test]
fn a_kind_dropped_from_the_palette_places_a_label_there() {
    use labels::{LabelAct, LabelKind::*};
    let mut s = labelling(vec![label(Unclear, 4.5, 6.0)]);
    carry(&mut s, Spoken, Some((5.0, 6.0)));
    let shown = edit(&s).carried();
    assert_eq!(shown, Some((label(Spoken, 5.0, 6.0), 1)), "where it lands");
    act(&mut s, EditAct::Label(LabelAct::Place));
    place(&mut s, Breath, (-1.0, 0.0));
    let list = edit(&s).labels.list().to_vec();
    assert_eq!(
        list,
        [
            label(Unclear, 4.5, 6.0),
            label(Spoken, 5.0, 6.0),
            label(Breath, 0.0, 1.0)
        ]
    );
    assert_eq!(rows(&s), [0, 1, 0]);
    assert_eq!(edit(&s).editor.selected, Some(Selected::Label(2)));
    assert_eq!(depth(&s), (2, 0));
    op(&mut s, Op::Undo);
    assert_eq!(edit(&s).labels.list().len(), 2);
    assert_eq!(rows(&s), [0, 1], "the others in their rows");
}

/// Each label of the song gets its row once, as the song is opened (in
/// the order they start, the first row where it fits), and keeps it: a
/// label moved by its body looks for its own (the lowest free under every
/// label it overlaps, the top row once clear), a label made longer or
/// shorter keeps its row while it fits there, and no other label ever
/// moves for either; undone, each still there keeps its row.
#[test]
fn rows_are_given_once_and_only_the_label_moved_looks_for_another() {
    use labels::LabelKind::*;
    let mut s = labelling(vec![
        label(Unclear, 3.0, 5.0),
        label(Breath, 1.0, 3.0),
        label(Spoken, 2.0, 4.0),
    ]);
    let list = |s: &State| edit(s).labels.list().to_vec();
    // By start: Breath 1-3, Spoken 2-4, Unclear 3-5.
    assert_eq!(rows(&s), [0, 1, 0]);
    // Spoken moved clear of them: the top row; the others as they were.
    on_lane(&mut s, (3.0, (1, Part::Middle)), &[6.0, 9.0]);
    assert_eq!(list(&s)[1], label(Spoken, 8.0, 10.0));
    assert_eq!(rows(&s), [0, 0, 0]);
    // Breath moved onto Unclear: under it; Unclear stays.
    let mut seen = Vec::new();
    for (to, row) in [(2.0, 0), (3.0, 1), (4.5, 1), (6.0, 0)] {
        act(
            &mut s,
            EditAct::Label(labels::LabelAct::Press {
                time: 2.0,
                label: 0,
                part: Part::Middle,
            }),
        );
        act(&mut s, EditAct::Label(labels::LabelAct::Drag(to)));
        seen.push((rows(&s)[0], rows(&s)[2]));
        assert_eq!(rows(&s)[0], row, "Breath dragged by {}", to - 2.0);
        act(&mut s, EditAct::Drop);
        if to != 2.0 {
            op(&mut s, Op::Undo);
        }
    }
    assert!(seen.iter().all(|&(_, unclear)| unclear == 0), "{seen:?}");
    // Breath back where it was, made longer: in its row while it fits;
    // into Unclear's there, it goes under it. Unclear never moves.
    assert_eq!(list(&s)[0], label(Breath, 1.0, 3.0));
    on_lane(&mut s, (3.0, (0, Part::End)), &[2.8]);
    assert_eq!(
        (list(&s)[0], rows(&s)[0]),
        (label(Breath, 1.0, 2.8), 0),
        "fits"
    );
    on_lane(&mut s, (2.8, (0, Part::End)), &[4.0]);
    assert_eq!(rows(&s), [1, 0, 0], "into Unclear's: under it");
    // Unclear made shorter at its start, clear of Breath: it keeps its row.
    on_lane(&mut s, (3.0, (2, Part::Start)), &[4.2]);
    assert_eq!(rows(&s), [1, 0, 0]);
    op(&mut s, Op::Undo);
    op(&mut s, Op::Undo);
    assert_eq!(rows(&s), [0, 0, 0], "undone: the rows as they were");
}

/// What is held lies where Inspect's guides go ([`EditMode::held_span`]):
/// a label as it is dragged, one carried over the pill box where it would
/// land, a word as it is moved; nothing once let go of.
#[test]
fn the_span_held_follows_the_pill_held() {
    use labels::{LabelAct, LabelKind::*};
    let mut s = labelling(vec![label(Breath, 2.0, 3.5)]);
    let span = |s: &State| edit(s).held_span();
    assert_eq!(span(&s), None);
    carry(&mut s, Spoken, Some((5.0, 6.0)));
    assert_eq!(span(&s), Some((5.0, 6.0)));
    carry(&mut s, Spoken, None);
    act(&mut s, EditAct::Label(LabelAct::Place));
    assert_eq!(span(&s), None);
    let press = LabelAct::Press {
        time: 2.5,
        label: 0,
        part: Part::Middle,
    };
    act(&mut s, EditAct::Label(press));
    act(&mut s, EditAct::Label(LabelAct::Drag(3.0)));
    assert_eq!(span(&s), Some((2.5, 4.0)));
    act(&mut s, EditAct::Drop);
    assert_eq!(span(&s), None);
    act(
        &mut s,
        EditAct::Hold {
            line: 0,
            word: 1,
            part: Part::Middle,
        },
    );
    let word = &edit(&s).editor.lyrics.lines[0].words[1];
    assert_eq!(span(&s), word.start.zip(word.end));
    assert!(span(&s).is_some());
}

/// The order labels were placed in is no edit: a label placed before an
/// older one's start, saved (the record by start), Edit Mode left and on
/// again (the labels known from the write), undone and redone back to the
/// order placed: saved still, nothing to save.
#[test]
fn the_order_placed_is_not_unsaved() {
    use labels::LabelKind::*;
    let mut s = labelling(vec![label(Unclear, 1.0, 2.0)]);
    place(&mut s, Spoken, (0.5, 1.5));
    let work = written(&act(&mut s, EditAct::Save)).remove(0).unwrap();
    let by_start = vec![label(Spoken, 0.5, 1.5), label(Unclear, 1.0, 2.0)];
    assert_eq!(work.labels.as_ref(), Some(&by_start));
    assert!(!edit(&s).unsaved());
    op(&mut s, Op::KaraokeEdit);
    op(&mut s, Op::KaraokeEdit);
    assert_eq!(edit(&s).labels.list(), &by_start[..]);
    op(&mut s, Op::Undo);
    assert!(edit(&s).labels.unsaved());
    op(&mut s, Op::Redo);
    assert_eq!(
        edit(&s).labels.list(),
        [label(Unclear, 1.0, 2.0), label(Spoken, 0.5, 1.5)]
    );
    assert!(!edit(&s).labels.unsaved(), "the same labels, placed so");
}

/// A label's edge or body moves by as far as the pointer goes from the
/// press (an edge grabbed a little off it does not jump there), never
/// before the song's start.
#[test]
fn a_label_drag_goes_by_the_pointer_s_move_and_stops_at_the_start() {
    use labels::LabelKind::*;
    let mut s = labelling(vec![label(Breath, 1.0, 2.0)]);
    let list = |s: &State| edit(s).labels.list().to_vec();
    on_lane(&mut s, (1.125, (0, Part::Start)), &[1.375]);
    assert_eq!(list(&s), [label(Breath, 1.25, 2.0)]);
    on_lane(&mut s, (1.25, (0, Part::Start)), &[-3.0]);
    assert_eq!(list(&s), [label(Breath, 0.0, 2.0)]);
    on_lane(&mut s, (1.0, (0, Part::Middle)), &[-5.0]);
    assert_eq!(list(&s), [label(Breath, 0.0, 2.0)]);
    on_lane(&mut s, (1.875, (0, Part::End)), &[1.0]);
    assert_eq!(list(&s), [label(Breath, 0.0, 1.125)]);
}

/// The pill box's rows scroll by the wheel, a row a step, within what
/// there is (as many showing as the stage said); the row of the label let
/// go of or placed last is kept in view until they are scrolled, the scroll
/// starting from where they show then; taken out, the view stays where it
/// showed them, never past the last row.
#[test]
fn the_rows_scroll_and_keep_the_label_let_go_of() {
    use labels::{LabelAct, LabelKind::*};
    let mut s = labelling(vec![label(Breath, 1.0, 2.0)]);
    let lact = |s: &mut State, a| {
        act(s, EditAct::Label(a));
    };
    let first = |s: &State| view(s).unwrap().labels.first;
    update(&mut s, Action::LabelsSeen(labels::Seen::Rows(2)));
    for k in 0..3 {
        place(&mut s, Spoken, (1.0 + 0.1 * f64::from(k), 2.0));
    }
    assert_eq!(rows(&s), [0, 1, 2, 3]);
    assert_eq!(first(&s), 2, "the label placed last in view");
    lact(&mut s, LabelAct::Scroll(-1));
    assert_eq!(first(&s), 1, "from where they showed");
    lact(&mut s, LabelAct::Scroll(-5));
    assert_eq!(first(&s), 0, "no further up");
    lact(&mut s, LabelAct::Scroll(9));
    assert_eq!(first(&s), 2, "no further than there is");
    // One more under them all, in view; taken out, the view where it was,
    // within what is left.
    place(&mut s, Unclear, (1.0, 2.0));
    assert_eq!(first(&s), 3);
    op(&mut s, Op::KaraokeEditDelete);
    assert_eq!(edit(&s).labels.kept(), None);
    assert_eq!(first(&s), 2, "never past the last row");
}

/// Writes are told apart by their numbers: a save's failure that comes
/// after a Revert took its place is no failed Revert; a Revert's answer
/// that comes after a save took its place lands nothing of the save; a
/// Revert's answer after a later Revert lands only the later.
#[test]
fn write_answers_land_only_their_own_write() {
    let detected_read = |s: &mut State| {
        let id = reading(s);
        read(s, id, Ok(vec![]), Some(vec![]));
    };
    // Save, then Revert: the save's failure says so, the Revert waits on.
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    detected_read(&mut s);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    act(&mut s, EditAct::Save);
    let save = waiting_serial(&s);
    ask_revert(&mut s);
    act(&mut s, EditAct::Revert);
    let revert = waiting_serial(&s);
    assert_ne!(save, revert);
    update(&mut s, not_saved(save));
    assert_eq!(waiting_serial(&s), revert, "the Revert waits on");
    assert!(!edit(&s).unsaved(), "no failed Revert");
    update(
        &mut s,
        Action::LyricsWritten(path(), WriteAck::Reverted(revert)),
    );
    assert!(!s.karaoke.written.contains_key(&path()));
    // Revert, then Save: the Revert's answers land nothing of the save.
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    detected_read(&mut s);
    ask_revert(&mut s);
    act(&mut s, EditAct::Revert);
    let revert = waiting_serial(&s);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    act(&mut s, EditAct::Save);
    let save = waiting_serial(&s);
    update(
        &mut s,
        Action::LyricsWritten(path(), WriteAck::Reverted(revert)),
    );
    assert_eq!(writing_serial(&s), Some(save), "the save waits on");
    update(&mut s, not_saved(revert));
    assert_eq!(writing_serial(&s), Some(save), "not failed");
    assert!(failed(&s).is_none());
    // Revert, undo, Revert: the first's answer lands nothing of the second.
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    detected_read(&mut s);
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    ask_revert(&mut s);
    act(&mut s, EditAct::Revert);
    let first = waiting_serial(&s);
    op(&mut s, Op::Undo);
    ask_revert(&mut s);
    act(&mut s, EditAct::Revert);
    let second = waiting_serial(&s);
    assert_ne!(first, second);
    update(
        &mut s,
        Action::LyricsWritten(path(), WriteAck::Reverted(first)),
    );
    assert_eq!(waiting_serial(&s), second);
    update(
        &mut s,
        Action::LyricsWritten(path(), WriteAck::Reverted(second)),
    );
    assert!(!s.karaoke.written.contains_key(&path()));
}
/// A carried kind is let go of whatever comes of the drop, before any of
/// Edit Mode's gates: with a take shown in the draft's place nothing is
/// carried at all (nor placed).
#[test]
fn carrying_is_let_go_of_whatever_the_gates() {
    use labels::{LabelAct, LabelKind::*};
    let mut s = labelling(vec![]);
    let over = Some((1.0, 2.0));
    carry(&mut s, Spoken, over);
    assert!(edit(&s).carried().is_some());
    if let Some(e) = edit_mut(&mut s) {
        e.takes = Takes::Read(vec![Arc::new(song())]);
    }
    act(&mut s, EditAct::Show(Showing::Take(0)));
    act(&mut s, EditAct::Label(LabelAct::Place));
    assert!(edit(&s).carrying().is_none(), "let go of");
    assert!(
        edit(&s).labels.list().is_empty(),
        "nothing placed on a take"
    );
    carry(&mut s, Spoken, over);
    assert!(edit(&s).carrying().is_none(), "nothing carried on a take");
    // A carried kind too short is placed as long as it may be at least.
    act(&mut s, EditAct::Show(Showing::Draft));
    carry(&mut s, Breath, Some((3.0, 3.01)));
    act(&mut s, EditAct::Label(LabelAct::Place));
    assert_eq!(
        edit(&s).labels.list(),
        [label(Breath, 3.0, 3.0 + labels::SHORTEST)]
    );
}

/// Revert's write that fails puts the song back as it was before it (its
/// edits as answered), Edit Mode told what it had saved, the lyrics and
/// the labels: its draft (the song as detected, no labels) to save or
/// undo. A save that had failed before Revert is the song's draft to save
/// again once more.
#[test]
fn a_failed_revert_tells_edit_mode_nothing_was_written() {
    use labels::LabelKind::*;
    for save_failed in [false, true] {
        let mut s = state();
        op(&mut s, Op::KaraokeEdit);
        let id = reading(&s);
        let mut detected = song();
        detected.lines[0].words[0].start = Some(9.5);
        let detected = Arc::new(detected);
        read_detected(&mut s, id, (Ok(vec![]), Some(vec![])), Ok(detected.clone()));
        drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
        place(&mut s, Breath, (12.0, 13.0));
        act(&mut s, EditAct::Save);
        let failed_work = save_failed.then(|| {
            fail_write(&mut s);
            failed(&s).cloned().expect("the save failed")
        });
        // Saved again, it is what was saved.
        if !save_failed {
            let serial = waiting_serial(&s);
            update(
                &mut s,
                Action::LyricsWritten(path(), WriteAck::Kept(serial)),
            );
        }
        let saved = edit(&s).editor.saved.clone();
        let labels_saved = edit(&s).labels.saved();
        ask_revert(&mut s);
        act(&mut s, EditAct::Revert);
        assert!(!edit(&s).unsaved());
        fail_write(&mut s);
        assert_eq!(failed(&s).cloned(), failed_work, "a save failed before");
        assert_eq!(edit(&s).editor.saved, saved, "what was saved before");
        assert_eq!(edit(&s).labels.saved(), labels_saved, "its labels too");
        assert_eq!(
            edit(&s).editor.lyrics,
            *detected,
            "the draft as Revert left it"
        );
        assert!(edit(&s).labels.list().is_empty());
        assert!(edit(&s).unsaved());
        assert_eq!(shown_lyrics(&s), detected, "the song shows the draft");
        let said = s
            .message
            .as_ref()
            .map(|m| m.text.clone())
            .unwrap_or_default();
        assert!(said.contains("Revert failed"), "{said}");
    }
}

/// Revert asked reads the song's timing as detected again: one kept since
/// Edit Mode came on is the one it shows.
#[test]
fn revert_reads_the_song_as_detected_again_as_it_is_asked() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    let none = Err("no detected timing is kept for it".to_owned());
    read_detected(&mut s, id, (Ok(vec![]), Some(vec![])), none);
    let fx = act(&mut s, EditAct::AskRevert);
    let asked = detected_asked(&fx).expect("read again");
    assert!(edit(&s).detected.is_none(), "the read decides");
    let mut detected = song();
    detected.lines[0].words[0].start = Some(9.5);
    let detected = Arc::new(detected);
    update(
        &mut s,
        Action::DetectedRead(path(), asked, Ok(detected.clone())),
    );
    // An older read answering late is dropped.
    let late = Err("no detected timing is kept for it".to_owned());
    update(&mut s, Action::DetectedRead(path(), id, late));
    let fx = act(&mut s, EditAct::Revert);
    let serial = waiting_serial(&s);
    let forget = EditsWrite::Forget {
        serial,
        detected: Some(detected.clone()),
    };
    assert!(fx.contains(&Effect::SaveLyricEdits(path(), forget)));
    assert_eq!(edit(&s).editor.lyrics, *detected);
}

/// A Revert without the song's timing as detected waits, past its own
/// answer, for the song looked up after it: any answer not confirmed by
/// hand lands it, none found and a failure alike, and no write is left
/// waiting.
#[test]
fn a_revert_by_answer_lands_on_none_found_and_on_a_failure() {
    use crate::work::lyrics::Answer;
    for answer in [Answer::NotFound, Answer::Failed("offline".into())] {
        let mut s = state();
        op(&mut s, Op::KaraokeEdit);
        let id = reading(&s);
        let none = Err("no detected timing is kept for it".to_owned());
        read_detected(&mut s, id, (Ok(vec![]), Some(vec![])), none);
        ask_revert(&mut s);
        act(&mut s, EditAct::Revert);
        assert!(matches!(
            s.karaoke.written.get(&path()),
            Some(Written::Reverted {
                lands: Lands::ByAnswer,
                ..
            })
        ));
        let serial = waiting_serial(&s);
        update(
            &mut s,
            Action::LyricsWritten(path(), WriteAck::Reverted(serial)),
        );
        assert!(
            s.karaoke.written.contains_key(&path()),
            "waits for the answer"
        );
        update(&mut s, Action::Lyrics(path(), answer.clone()));
        assert!(!s.karaoke.written.contains_key(&path()), "{answer:?}");
    }
}

/// A Revert over a save not yet kept: the record holds what was answered
/// last (not the save), and where Revert's write fails, the save is the
/// song's draft to save again.
#[test]
fn a_revert_over_a_save_not_yet_kept_puts_it_back_where_it_fails() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    let mut detected = song();
    detected.lines[0].words[0].start = Some(9.5);
    read_detected(
        &mut s,
        id,
        (Ok(vec![]), Some(vec![])),
        Ok(Arc::new(detected)),
    );
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    let draft = saves(&act(&mut s, EditAct::Save)).remove(0).unwrap();
    // No answer to the save yet: Revert.
    ask_revert(&mut s);
    act(&mut s, EditAct::Revert);
    fail_write(&mut s);
    assert_eq!(failed(&s), Some(&draft), "the save to save again");
    assert_eq!(edit(&s).editor.saved, song(), "what was answered last");
    assert_eq!(edit(&s).labels.saved(), None, "its labels not known");
}

/// Edit Mode on the song with its timing as detected read (`detected`),
/// a word moved and saved, the save kept and answered.
fn saved_with_detected(detected: &Lyrics) -> State {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    let read = (Ok(vec![]), Some(vec![]));
    read_detected(&mut s, id, read, Ok(Arc::new(detected.clone())));
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    act(&mut s, EditAct::Save);
    let serial = waiting_serial(&s);
    update(
        &mut s,
        Action::LyricsWritten(path(), WriteAck::Kept(serial)),
    );
    s
}

/// Two Reverts in a row, the second failing: where the first was never
/// written (taken over by the second), the song is as before both; where
/// the first landed meanwhile, as the first left it.
#[test]
fn a_second_revert_failing_puts_back_what_was_before_it() {
    let mut detected = song();
    detected.lines[0].words[0].start = Some(9.5);
    for first_landed in [false, true] {
        let mut s = saved_with_detected(&detected);
        let saved = edit(&s).editor.saved.clone();
        ask_revert(&mut s);
        act(&mut s, EditAct::Revert);
        let first = waiting_serial(&s);
        ask_revert(&mut s);
        act(&mut s, EditAct::Revert);
        if first_landed {
            update(
                &mut s,
                Action::LyricsWritten(path(), WriteAck::Reverted(first)),
            );
        }
        fail_write(&mut s);
        assert!(!s.karaoke.written.contains_key(&path()));
        let (want, labels) = match first_landed {
            true => (detected.clone(), Some(vec![])),
            false => (saved.clone(), Some(vec![])),
        };
        assert_eq!(edit(&s).editor.saved, want, "first landed: {first_landed}");
        assert_eq!(edit(&s).labels.saved(), labels);
    }
}

/// A save kept while a Revert that took its place waits: where that
/// Revert fails, the record holds the save (nothing to save again), and
/// Edit Mode was saved so.
#[test]
fn a_save_kept_while_a_revert_waits_is_what_a_failed_revert_puts_back() {
    let mut s = state();
    op(&mut s, Op::KaraokeEdit);
    let id = reading(&s);
    let mut detected = song();
    detected.lines[0].words[0].start = Some(9.5);
    let read = (Ok(vec![]), Some(vec![]));
    read_detected(&mut s, id, read, Ok(Arc::new(detected)));
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.0));
    let draft = saves(&act(&mut s, EditAct::Save)).remove(0).unwrap();
    let save = waiting_serial(&s);
    ask_revert(&mut s);
    act(&mut s, EditAct::Revert);
    update(&mut s, Action::LyricsWritten(path(), WriteAck::Kept(save)));
    fail_write(&mut s);
    assert_eq!(failed(&s), None, "nothing to save again");
    assert_eq!(edit(&s).editor.saved, draft, "the record holds the save");
    match s.karaoke.lyrics.get(&path()) {
        Some(SongLyrics::Found { lyrics, .. }) => assert_eq!(**lyrics, draft),
        other => panic!("{other:?}"),
    }
}

/// Only words settled or saved have the shine's yardstick read and asked
/// for: the song clean, with or without Edit Mode on it, and any other
/// song, yes; a word held, a take shown in the draft's place, a draft not
/// saved, a write in flight, or one that failed (kept to save again), no.
#[test]
fn only_words_settled_or_saved_are_landed_for_the_shine() {
    let other = std::path::Path::new("/m/other.flac");
    let mut s = state();
    assert!(shows_landed(&s, &path()), "clean");
    op(&mut s, Op::KaraokeEdit);
    assert!(shows_landed(&s, &path()), "Edit Mode, nothing unsaved");
    hold(&mut s, (0, 1), Part::Middle);
    assert!(!shows_landed(&s, &path()), "a word held");
    assert!(shows_landed(&s, other), "another song");
    act(&mut s, EditAct::Drop);
    let e = edit_mut(&mut s).unwrap();
    e.takes = Takes::Read(vec![Arc::new(song())]);
    e.showing = Showing::Take(0);
    assert!(!shows_landed(&s, &path()), "a take shown");
    edit_mut(&mut s).unwrap().showing = Showing::Draft;
    drag(&mut s, (0, 1), Part::Middle, (0.2, 0.));
    assert!(edit(&s).editor.unsaved());
    assert!(!shows_landed(&s, &path()), "a draft not saved");
    assert!(shows_landed(&s, other), "another song");
    act(&mut s, EditAct::Save);
    assert!(writing_serial(&s).is_some());
    assert!(!shows_landed(&s, &path()), "a write in flight");
    fail_write(&mut s);
    assert!(failed(&s).is_some());
    assert!(!shows_landed(&s, &path()), "a write that failed");
}

/// Edit Mode open on a loaded, seekable song paused at `position` seconds,
/// after its entry slide has finished.
fn seekable_edit(position: f64) -> State {
    use crate::core::NowTrack;
    use jodel_output::{SampleFormat, StreamFormat, StreamInfo};
    use jodel_playback::{choose_route, Codec, Container, FileFacts, Settings, TrackInfo};
    let mut s = state();
    let info = TrackInfo {
        path: path(),
        container: Container::Flac,
        codec: Codec::Flac,
        rate: 48_000,
        channels: 2,
        bits: 24,
        float: false,
        bitrate: None,
        frames: Some(48_000 * 120),
        tags: Default::default(),
        cover: None,
    };
    let format = StreamFormat::new(info.rate, 2, SampleFormat::S24In32);
    let route = choose_route(&FileFacts::from(&info), format, &Settings::default()).unwrap();
    let output = StreamInfo {
        format,
        backend: "null",
        device_buffer_frames: 4_096,
        ring_frames: 65_536,
        realtime: true,
    };
    s.karaoke.held = None;
    s.playing.track = Some(NowTrack {
        index: 0,
        info: Arc::new(info),
        route,
        output,
        device: String::new(),
    });
    s.playing.state = PlayState::Paused;
    s.playing.position = position;
    op(&mut s, Op::KaraokeEdit);
    update(&mut s, Action::Tick(SLIDE_MS + 1000));
    s
}

/// Right-clicking in Edit Mode seeks playback immediately while easing the
/// displayed focus over `EASE_MS` (both paused and playing), tracks live
/// playback seamlessly into the end of the ease, retargets smoothly on a
/// second jump, and cancels cleanly on pan, zoom, seek, or leaving.
#[test]
fn right_click_jump_eases_retargets_and_cancels() {
    use crate::core::timeview::EASE_MS;
    use jodel_playback::Event;
    let mut s = seekable_edit(10.0);
    let t0 = s.now_ms;
    assert!(!moving(&s) && s.active_ease_due().is_none());

    // Paused right-click jump: seeks immediately and eases over EASE_MS.
    let fx = act(&mut s, EditAct::Inspect(inspect::Act::Jump(20.0)));
    assert!(fx.contains(&Effect::Engine(Command::Seek(20.0))));
    assert!(moving(&s), "scheduler stays active while paused");
    assert_eq!(s.active_ease_due(), Some(t0 + EASE_MS));
    let focus_of = |s: &State| view(s).unwrap().zoom.unwrap().focus(s.heard());
    assert!((focus_of(&s) - 10.0).abs() < 1e-9, "starts at old focus");

    // Engine confirming the seek does not cancel the ease.
    update(
        &mut s,
        Action::Engine(Event::Seeked {
            index: 0,
            seconds: 20.0,
        }),
    );
    assert!(moving(&s));

    // Halfway: cubic ease-out is 1 - 0.5^3 = 0.875.
    update(&mut s, Action::Tick(t0 + EASE_MS / 2));
    assert!(moving(&s));
    assert!((focus_of(&s) - 18.75).abs() < 1e-9);

    // At EASE_MS: completes seamlessly and stops animating.
    update(&mut s, Action::Tick(t0 + EASE_MS));
    assert!(!moving(&s));
    assert_eq!(s.active_ease_due(), None);
    assert!((focus_of(&s) - 20.0).abs() < 1e-9);

    // Playing right-click jump: tracks live playback so it lands with no jump.
    s.playing.state = PlayState::Playing;
    let t1 = t0 + 1000;
    update(&mut s, Action::Tick(t1));
    let fx = act(&mut s, EditAct::Inspect(inspect::Act::Jump(30.0)));
    assert!(fx.contains(&Effect::Engine(Command::Seek(30.0))));
    update(
        &mut s,
        Action::Engine(Event::Seeked {
            index: 0,
            seconds: 30.0,
        }),
    );
    s.playing.position = 30.15;
    update(&mut s, Action::Tick(t1 + EASE_MS / 2));
    let expected = 20.0 + 0.875 * (30.15 - 20.0);
    assert!((focus_of(&s) - expected).abs() < 1e-9);
    s.playing.position = 30.30;
    update(&mut s, Action::Tick(t1 + EASE_MS));
    assert!(!moving(&s));
    assert!((focus_of(&s) - 30.30).abs() < 1e-9);

    // Retargeting mid-animation (including PanStart -> PanEnd -> Jump as the
    // pointer sends on a right-click): starts from the current animated focus.
    // A paused right-click on a word mid-ease (PanStart -> PanEnd -> Listen)
    // auditions without detaching Following.
    s.playing.state = PlayState::Paused;
    let t2 = t1 + 1000;
    update(&mut s, Action::Tick(t2));
    act(&mut s, EditAct::Inspect(inspect::Act::Jump(40.0)));
    update(&mut s, Action::Tick(t2 + EASE_MS / 2));
    let mid = focus_of(&s);
    assert!(mid > 35.0 && mid < 40.0);
    act(&mut s, EditAct::Inspect(inspect::Act::PanStart));
    act(&mut s, EditAct::Inspect(inspect::Act::PanEnd));
    act(&mut s, EditAct::Listen(Clip::Word(0, 1), Hear::Mix));
    assert!(
        edit(&s).inspector.view.is_following(),
        "paused word audition mid-ease keeps Following"
    );
    let t3 = t2 + EASE_MS / 2 + 20;
    update(&mut s, Action::Tick(t3));
    let before_retarget = focus_of(&s);
    act(&mut s, EditAct::Inspect(inspect::Act::Jump(50.0)));
    assert!(
        (focus_of(&s) - before_retarget).abs() < 1e-9,
        "retargets from live animated focus"
    );
    update(&mut s, Action::Tick(t3 + EASE_MS / 2));
    let retarget_mid = before_retarget + 0.875 * (50.0 - before_retarget);
    assert!((focus_of(&s) - retarget_mid).abs() < 1e-9);

    // Actual pan drag (PanStart -> PanTo) cancels ease cleanly.
    act(&mut s, EditAct::Inspect(inspect::Act::PanStart));
    act(&mut s, EditAct::Inspect(inspect::Act::PanTo(retarget_mid)));
    assert!(!moving(&s), "PanTo cancels ease and holds dragged focus");
    assert!((focus_of(&s) - retarget_mid).abs() < 1e-9);
    act(&mut s, EditAct::Inspect(inspect::Act::PanEnd));
    act(&mut s, EditAct::Inspect(inspect::Act::Jump(50.0)));

    // Cancellation on zoom.
    act(&mut s, EditAct::Inspect(inspect::Act::Zoom(4.0)));
    assert!(!moving(&s));
    assert!((focus_of(&s) - 50.0).abs() < 1e-9);

    // Cancellation on external seek (SeekTo).
    let t4 = t3 + 1000;
    update(&mut s, Action::Tick(t4));
    act(&mut s, EditAct::Inspect(inspect::Act::Jump(60.0)));
    assert!(moving(&s));
    update(&mut s, Action::SeekTo(0.25));
    assert!(!moving(&s));
    assert!((focus_of(&s) - 30.0).abs() < 1e-9);

    // Right-clicking a word while playing also seeks immediately and eases.
    s.playing.state = PlayState::Playing;
    let t5 = t4 + 1000;
    update(&mut s, Action::Tick(t5));
    let fx = act(&mut s, EditAct::Listen(Clip::Word(0, 1), Hear::Mix));
    assert!(fx.contains(&Effect::Engine(Command::Seek(11.0))));
    assert!(moving(&s));
    assert!((focus_of(&s) - 30.0).abs() < 1e-9);
    update(&mut s, Action::Tick(t5 + EASE_MS / 2));
    assert!((focus_of(&s) - (30.0 + 0.875 * (11.0 - 30.0))).abs() < 1e-9);
}
