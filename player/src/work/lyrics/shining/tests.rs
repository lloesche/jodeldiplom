//! The shine's yardsticks' preparation: which songs wait, in which lane,
//! for which words; its thread measuring and keeping each for the words
//! given, again only for other words (a Save's, the karaoke's), and
//! telling the karaoke; a draft saved through the real record shines as
//! shown after the Save; the lyrics' worker asked by the karaoke and by
//! the analysis.

use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use jodel_lyrics::{Hand, Origin, Source};
use jodel_rhythm::waveform::Waveform;

use super::*;
use crate::work::shine::tests::{sung_song, SungSong};

/// How long a measuring is waited for.
const MEASURED: Duration = Duration::from_secs(60);

/// An answer settled with `timed` as its words' timing.
fn timed(timed: &Lyrics) -> Answer {
    Answer::Found {
        lyrics: timed.clone(),
        timed: Some(timed.clone()),
        found: None,
    }
}

/// Words timed word by word, one line of `text`.
fn words(text: &str) -> Arc<Lyrics> {
    let mut l = Lyrics::parse_text(text, Source::Lrclib);
    l.timing.detail = Detail::Words;
    Arc::new(l)
}

/// Words timed line by line, one line of `text`.
fn lines(text: &str) -> Arc<Lyrics> {
    Arc::new(Lyrics::parse_text(text, Source::Lrclib))
}

/// A song settled with every word timed waits to be measured for its words
/// as shown, in the lane it is wanted in, once; one settled again (a
/// Save's words) waits for the new words, hurried where wanted; untimed
/// words or none are forgotten.
#[test]
fn songs_settled_timed_wait_for_their_words_in_their_lane() {
    let p = |s: &str| PathBuf::from(s);
    let mut s = Shining::default();
    s.settled(&p("ahead"), &timed(&words("la la")), false);
    s.settled(&p("sung"), &timed(&words("la la")), true);
    s.settled(&p("lines"), &timed(&lines("la")), true);
    s.settled(&p("none"), &Answer::NotFound, true);
    assert_eq!(s.waiting(), [p("sung"), p("ahead")]);
    // A Save of the song ahead, now wanted: its new words, hurried, once.
    s.settled(&p("ahead"), &timed(&words("la di")), true);
    assert_eq!(s.waiting(), [p("sung"), p("ahead")]);
    assert_eq!(s.lanes.lane(Ask::Now).len(), 2);
    let (first, _) = s.next().unwrap();
    assert_eq!(first, p("sung"));
    let (second, w) = s.next().unwrap();
    assert_eq!(second, p("ahead"));
    assert_eq!(w.lyrics.lines[0].words[1].text, "di", "the words as saved");
    assert!(s.words.is_empty(), "taken: held no more");
    // Untimed since: forgotten, never measured.
    s.settled(&p("sung"), &timed(&lines("la")), true);
    s.analysed(&p("sung"), true);
    assert!(s.waiting().is_empty());
}

/// The karaoke's ask carries the words it shows and their melody: measured
/// for those, before what waits ahead, in place of those waiting, whether
/// the song settled this run or not, while it is measured too; never words
/// timed line by line. Words that could not be measured yet wait for the
/// song's analysis; measured or found standing, they are held no more and
/// the analysis asks nothing. Songs no longer wanted wait ahead, those no
/// longer in the queue are let go of.
#[test]
fn the_karaoke_asks_for_the_words_it_shows_and_the_analysis_for_those_waiting() {
    let p = |s: &str| PathBuf::from(s);
    let melody = Arc::new(Waveform::default());
    let mut s = Shining::default();
    s.settled(&p("a"), &timed(&words("la")), false);
    s.settled(&p("b"), &timed(&words("la")), false);
    let shown = words("la di");
    s.now(&p("b"), Arc::clone(&shown), Arc::clone(&melody));
    s.now(&p("never settled"), words("da"), Arc::clone(&melody));
    s.now(&p("lines"), lines("da"), Arc::clone(&melody));
    assert_eq!(s.waiting(), [p("b"), p("never settled"), p("a")]);
    let (b, w) = s.next().unwrap();
    assert_eq!(b, p("b"));
    assert!(
        Arc::ptr_eq(&w.lyrics, &shown) && w.asked(),
        "the karaoke's own"
    );
    assert!(std::ptr::eq(w.shown().unwrap(), &*melody), "on its melody");
    // Asked again while measured: waits again, for the words asked.
    s.now(&b, Arc::clone(&shown), Arc::clone(&melody));
    assert!(s.waiting().contains(&b));
    s.done(&b, w, Outcome::NotYet);
    assert!(s.words[&b].asked(), "the newer words, not those measured");
    // Not measured yet (its analysis not kept): held for the analysis.
    let (never, w) = s.next().unwrap();
    let w_never = Arc::clone(&w.lyrics);
    let (b2, w2) = s.next().unwrap();
    s.done(&b2, w2, Outcome::Stands);
    s.done(&never, w, Outcome::NotYet);
    s.analysed(&never, true);
    assert!(
        Arc::ptr_eq(&s.words[&never].lyrics, &w_never),
        "held, asked"
    );
    // Standing: held no more; the analysis kept anew looks at its latest
    // words again, on the melody kept.
    assert!(!s.words.contains_key(&b2));
    s.analysed(&b2, true);
    assert!(Arc::ptr_eq(&s.words[&b2].lyrics, &shown));
    assert!(!s.words[&b2].asked(), "on the melody kept");
    assert_eq!(s.waiting(), [never.clone(), b2, p("a")]);
    s.want(&[]);
    assert!(s.lanes.lane(Ask::Now).is_empty());
    assert_eq!(s.waiting().len(), 3, "waits ahead");
    s.prepare(&HashMap::new(), &[]);
    assert!(s.waiting().is_empty());
    s.analysed(&p("a"), false);
    assert!(s.waiting().is_empty(), "its words let go of");
}

/// Words the karaoke asked for are never replaced by words settled after
/// them (it shows the former): they are the next measured, asked.
#[test]
fn an_ask_is_never_replaced_by_words_settled_after_it() {
    let p = PathBuf::from("song");
    let mut s = Shining::default();
    let shown = words("la di");
    s.now(&p, Arc::clone(&shown), Arc::new(Waveform::default()));
    s.settled(&p, &timed(&words("la da")), true);
    s.settled(&p, &timed(&lines("la")), true);
    let (_, w) = s.next().unwrap();
    assert!(Arc::ptr_eq(&w.lyrics, &shown) && w.asked());
}

/// Words taken to be measured and forgotten (the song let go of) or
/// replaced meanwhile are never held again when they could not be
/// measured: only a song's latest words are.
#[test]
fn words_forgotten_or_replaced_while_measured_are_not_held_again() {
    let p = PathBuf::from("song");
    let mut s = Shining::default();
    s.settled(&p, &timed(&words("la")), true);
    let (_, w) = s.next().unwrap();
    s.prepare(&HashMap::new(), &[]);
    s.done(&p, w, Outcome::NotYet);
    assert!(s.words.is_empty(), "forgotten stays forgotten");
    s.analysed(&p, true);
    assert!(s.waiting().is_empty());
    s.settled(&p, &timed(&words("la")), true);
    let (_, old) = s.next().unwrap();
    s.settled(&p, &timed(&words("la di")), true);
    s.done(&p, old, Outcome::NotYet);
    let (_, w) = s.next().unwrap();
    assert_eq!(w.lyrics.lines[0].words.len(), 2, "the newer words");
    assert!(s.next().is_none());
}

/// The same words settled again are not looked at again this run (the
/// record settling again after a Save, while the karaoke shows the draft it
/// asked for, measured last); other words settled are.
#[test]
fn words_settled_again_are_not_looked_at_again_this_run() {
    let p = PathBuf::from("song");
    let mut s = Shining::default();
    let record = words("la da");
    s.settled(&p, &timed(&record), true);
    s.now(&p, words("la di"), Arc::new(Waveform::default()));
    let (_, w) = s.next().unwrap();
    assert!(w.asked(), "the draft the karaoke shows");
    s.done(&p, w, Outcome::Stands);
    s.settled(&p, &timed(&record), true);
    assert!(s.waiting().is_empty(), "the record: settled already");
    s.settled(&p, &timed(&words("la do")), true);
    assert_eq!(s.waiting(), [p]);
}

/// The song's analysis kept anew has its latest words (the karaoke's last,
/// else those settled) looked at again on the melody kept, once each time,
/// even after they stood; a song with none is not.
#[test]
fn an_analysis_kept_anew_has_the_latest_words_looked_at_again() {
    let p = PathBuf::from("song");
    let mut s = Shining::default();
    s.analysed(&p, false);
    assert!(s.waiting().is_empty(), "no words");
    let settled = words("la da");
    s.settled(&p, &timed(&settled), false);
    let (_, w) = s.next().unwrap();
    s.done(&p, w, Outcome::Stands);
    s.analysed(&p, false);
    s.analysed(&p, false);
    assert_eq!(s.waiting(), std::slice::from_ref(&p), "once");
    let (_, w) = s.next().unwrap();
    assert!(*w.lyrics == *settled && !w.asked(), "the words settled");
    s.done(&p, w, Outcome::Stands);
    let shown = words("la di");
    s.now(&p, Arc::clone(&shown), Arc::new(Waveform::default()));
    let (_, w) = s.next().unwrap();
    s.done(&p, w, Outcome::Stands);
    s.analysed(&p, true);
    let (_, w) = s.next().unwrap();
    assert!(
        Arc::ptr_eq(&w.lyrics, &shown) && !w.asked(),
        "the karaoke's last"
    );
}

/// Words cut short (Karaoke mode took the card) are first again, while
/// still the song's latest.
#[test]
fn words_cut_short_are_first_again() {
    let p = |s: &str| PathBuf::from(s);
    let mut s = Shining::default();
    s.settled(&p("a"), &timed(&words("la")), true);
    s.settled(&p("b"), &timed(&words("la")), true);
    let (a, w) = s.next().unwrap();
    s.put_back(&a, w);
    assert_eq!(s.waiting(), [p("a"), p("b")]);
    let (a, w) = s.next().unwrap();
    s.settled(&a, &timed(&words("la di")), true);
    s.put_back(&a, w);
    let (_, w) = s.next().unwrap();
    assert_eq!(w.lyrics.lines[0].words.len(), 1, "b, then the newer words");
}
/// Words settled while the karaoke's ask waits or is measured (a newer
/// Save) are the song's latest at once, and are held and queued in their
/// lane once the ask stands; its analysis then looks at them, never the
/// older draft asked for. An ask after them drops them.
#[test]
fn words_settled_while_an_ask_waits_come_after_it() {
    let p = PathBuf::from("song");
    let mut s = Shining::default();
    let draft = words("la di");
    let saved = words("la di da");
    s.now(&p, Arc::clone(&draft), Arc::new(Waveform::default()));
    s.settled(&p, &timed(&saved), false);
    assert_eq!(s.waiting(), std::slice::from_ref(&p), "the ask alone");
    let (_, w) = s.next().unwrap();
    assert!(Arc::ptr_eq(&w.lyrics, &draft) && w.asked());
    // Settled again while the ask is measured: still after it.
    s.settled(&p, &timed(&words("la di do")), false);
    s.done(&p, w, Outcome::Stands);
    assert_eq!(s.lanes.lane(Ask::Ahead).len(), 1, "in its lane");
    let (_, w) = s.next().unwrap();
    assert_eq!(w.lyrics.lines[0].words[2].text, "do", "the newest settled");
    assert!(!w.asked());
    s.done(&p, w, Outcome::Stands);
    s.analysed(&p, false);
    let (_, w) = s.next().unwrap();
    assert_eq!(w.lyrics.lines[0].words[2].text, "do", "not the draft");
    s.done(&p, w, Outcome::Stands);
    // Settled, then asked for: the ask drops them.
    s.now(&p, Arc::clone(&draft), Arc::new(Waveform::default()));
    s.settled(&p, &timed(&saved), false);
    s.now(&p, Arc::clone(&draft), Arc::new(Waveform::default()));
    let (_, w) = s.next().unwrap();
    s.done(&p, w, Outcome::Stands);
    assert!(s.next().is_none(), "dropped");
}

/// Settled words cut short go back to the front of the lane they came
/// from; the karaoke's to the front of what is wanted now.
#[test]
fn words_cut_short_go_back_to_their_lane() {
    let p = |s: &str| PathBuf::from(s);
    let mut s = Shining::default();
    s.settled(&p("a"), &timed(&words("la")), false);
    s.settled(&p("b"), &timed(&words("la")), false);
    let (a, w) = s.next().unwrap();
    s.put_back(&a, w);
    assert!(s.lanes.lane(Ask::Now).is_empty(), "not hurried");
    assert_eq!(s.waiting(), [p("a"), p("b")]);
    s.now(&p("c"), words("da"), Arc::new(Waveform::default()));
    s.settled(&p("d"), &timed(&words("la")), true);
    let (c, w) = s.next().unwrap();
    assert_eq!(c, p("c"));
    s.put_back(&c, w);
    assert_eq!(s.waiting(), [p("c"), p("d"), p("a"), p("b")]);
}
/// The preparation thread for `song` on its own queue, in `stages` (a
/// test's own), what it tells coming on the receiver.
fn preparing_in(song: &SungSong, stages: &Arc<Stages>) -> (Arc<Queue<Wanted>>, Receiver<PathBuf>) {
    let queue = Arc::new(Queue::new(Wanted::new(
        false,
        false,
        Some(Shining::default()),
    )));
    let (tx, told) = mpsc::channel();
    let (thread_queue, songs) = (Arc::clone(&queue), song.songs.clone());
    let stages = Arc::clone(stages);
    std::thread::spawn(move || {
        let shone = move |p: &Path| {
            let _ = tx.send(p.to_owned());
        };
        prepare_shines(&thread_queue, &songs, &shone, &|_, _, _| {}, &stages);
    });
    (queue, told)
}

/// [`preparing_in`] stages no song is sung in.
fn preparing(song: &SungSong) -> (Arc<Queue<Wanted>>, Receiver<PathBuf>) {
    preparing_in(song, &quiet())
}

/// Stages of a test's own, no planner.
fn quiet() -> Arc<Stages> {
    Arc::new(Stages::new(crate::clock::AppClock::default(), || None))
}

/// The preparation thread measures a song settled with its words timed,
/// once its stems and analysis are kept, and tells it kept; asked by the
/// karaoke for the same words, it measures nothing, writes nothing, and
/// tells they stand; with words saved otherwise (Edit Mode's Save), it
/// measures them again and keeps the yardstick for them, as saved.
#[test]
fn preparation_measures_each_songs_words_once_and_again_after_a_save() {
    let song = sung_song("shining-thread");
    let (queue, told) = preparing(&song);
    let path = song.track.clone();
    let settle = |lyrics: &Lyrics| {
        queue.change(|w| {
            w.wanted = vec![path.clone()];
            w.settled(&path, &timed(lyrics));
        });
        told.recv_timeout(MEASURED).expect("told in time")
    };
    let waveform = song.waveform();
    assert_eq!(settle(&song.lyrics), path, "measured and told");
    let key = crate::work::shine::key(&song.lyrics, &waveform);
    let standing = |key: &str| crate::work::shine::standing(&song.folder, key).unwrap();
    assert!(standing(&key).is_some());
    let manifest = song.shine_manifest();
    queue.change(|w| {
        let s = w.shining.as_mut().unwrap();
        s.now(&path, Arc::clone(&song.lyrics), Arc::clone(&waveform));
    });
    assert_eq!(told.recv_timeout(MEASURED), Ok(path.clone()), "they stand");
    assert_eq!(
        song.shine_manifest(),
        manifest,
        "nothing measured nor written"
    );
    let saved = song.saved_otherwise();
    assert_eq!(settle(&saved), path, "the words saved: measured again");
    assert!(standing(&crate::work::shine::key(&saved, &waveform)).is_some());
    queue.stop();
}

/// Nothing is measured while Karaoke mode holds the card: the karaoke's ask
/// waits, nothing kept nor told; once the mode lets go, it is measured
/// first.
#[test]
fn nothing_is_measured_while_the_mode_holds_the_card() {
    let song = sung_song("shining-sung");
    let stages = quiet();
    let (queue, told) = preparing_in(&song, &stages);
    let path = song.track.clone();
    let singing = stages.sing();
    queue.change(|w| {
        let s = w.shining.as_mut().unwrap();
        s.now(&path, Arc::clone(&song.lyrics), song.waveform());
    });
    assert!(
        told.recv_timeout(Duration::from_millis(500)).is_err(),
        "not while sung"
    );
    assert!(song.shine_manifest().is_none(), "nothing measured");
    drop(singing);
    assert_eq!(told.recv_timeout(MEASURED), Ok(path));
    assert!(song.shine_manifest().is_some());
    queue.stop();
}
/// A draft saved in Edit Mode through the real record (pinned, not sung,
/// with letters, one of them not finite, a word left out): the record read
/// back settles, and the karaoke, showing the draft as it landed (the
/// record's status on it), asks for what it shows; preparation keeps the
/// yardstick for those very words, which the karaoke's reader then finds.
#[test]
fn a_draft_saved_shines_as_the_karaoke_shows_it_after_the_save() {
    use super::super::edits::{keep_work, HandWork};
    let song = sung_song("shining-saved");
    let mut draft = Lyrics::clone(&song.lyrics);
    {
        let line = &mut draft.lines[0].words;
        line[0].start = Some(1.05);
        line[0].edit.pin = Some((1.05, 1.5));
        line[1].letters = vec![0.0, 0.2];
        line[2].backing = true;
        line[2].edit.not_sung = true;
        let line = &mut draft.lines[1].words;
        line[0].letters = vec![f32::NAN, 0.1];
        line[3].omitted = true;
        (line[3].start, line[3].end) = (None, None);
    }
    draft.timing.origin = Origin::Hand {
        status: Hand::Saved,
        corrected: None,
        audit_kept: false,
    };
    let work = HandWork {
        lyrics: draft.clone(),
        labels: None,
        serial: 1,
    };
    let record = keep_work(&song.folder, &work, Some(7.0), super::super::store::now())
        .unwrap()
        .lyrics();
    // As the karaoke shows it once the Save lands: the draft, the record's
    // status on it (`crate::core::karaoke::lyrics`).
    let mut shown = draft;
    shown.timing.origin = record.timing.origin.clone();
    let shown = Arc::new(shown);
    let (queue, told) = preparing(&song);
    let path = song.track.clone();
    queue.change(|w| {
        w.wanted = vec![path.clone()];
        w.settled(&path, &timed(&record));
    });
    let ask = |p: &Path, l: Arc<Lyrics>, m: Arc<Waveform>| {
        queue.change(|w| (w.shining.as_mut().unwrap()).now(p, l, m));
    };
    let waveform = song.waveform();
    let made = || crate::work::shine::Made {
        path: path.clone(),
        lyrics: Arc::clone(&shown),
        waveform: Arc::clone(&waveform),
        kept: 0,
    };
    let key = crate::work::shine::key(&shown, &waveform);
    let mut seen = crate::work::shine::reader::Seen::default();
    let _ = crate::work::shine::reader::read(
        Some(&song.songs),
        &ask,
        &crate::work::outbox::quiet(),
        made(),
        &mut seen,
    );
    let begun = Instant::now();
    while crate::work::shine::standing(&song.folder, &key)
        .unwrap()
        .is_none()
    {
        assert!(begun.elapsed() < MEASURED, "measured in time");
        told.recv_timeout(MEASURED).expect("told in time");
    }
    let read = crate::work::shine::reader::read(
        Some(&song.songs),
        &ask,
        &crate::work::outbox::quiet(),
        made(),
        &mut seen,
    );
    assert!(read.reference.is_some(), "the reader finds it");
    queue.stop();
}

/// Through the lyrics' worker itself: the karaoke's ask has a song
/// measured for the words it shows, told kept; a song whose analysis is
/// not kept yet waits for it, and is measured once the analysis is told
/// kept.
#[test]
fn the_lyrics_worker_measures_what_the_karaoke_and_the_analysis_ask_for() {
    let song = sung_song("shining-worker");
    let (tx, told) = mpsc::channel();
    let mut options = super::super::Options::new(false);
    options.songs = Some(song.songs.clone());
    // Stages of its own: no other test's Karaoke mode holds it up.
    let stages = Arc::new(Stages::new(crate::clock::AppClock::default(), || None));
    options.stages = Some(stages);
    options.shone = Some(Arc::new(move |p: &Path| {
        let _ = tx.send(p.to_owned());
    }));
    let worker = super::super::LyricsWorker::new(options, |_, _| {});
    let path = song.track.clone();
    let waveform = song.waveform();
    song.forget_analysis();
    (worker.shine_asker())(&path, Arc::clone(&song.lyrics), Arc::clone(&waveform));
    // Not measured yet: its words held for its analysis.
    let begun = Instant::now();
    loop {
        {
            let w = worker.queue().lock();
            let s = w.shining.as_ref().unwrap();
            if s.measuring.is_none() && s.words.contains_key(&path) && s.waiting().is_empty() {
                break;
            }
        }
        assert!(begun.elapsed() < MEASURED, "tried in time");
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(told.try_recv().is_err(), "nothing kept");
    song.keep_analysis();
    worker.analysed(&path);
    assert_eq!(told.recv_timeout(MEASURED), Ok(path.clone()));
    let key = crate::work::shine::key(&song.lyrics, &song.waveform());
    assert!(crate::work::shine::standing(&song.folder, &key)
        .unwrap()
        .is_some());
    // Asked again for other words shown: measured for those.
    let saved = song.saved_otherwise();
    (worker.shine_asker())(&path, Arc::clone(&saved), waveform);
    assert_eq!(told.recv_timeout(MEASURED), Ok(path));
    let key = crate::work::shine::key(&saved, &song.waveform());
    assert!(crate::work::shine::standing(&song.folder, &key)
        .unwrap()
        .is_some());
}
