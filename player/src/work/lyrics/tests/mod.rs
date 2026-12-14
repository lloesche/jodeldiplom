use std::sync::Mutex;
use std::thread;

use jodel_lyrics::prepare::Text;
use jodel_lyrics::{Found, LyricsSource, Source};

use super::store::{self, Kept};
use super::timer::asr_maker;
use super::web::{retry_after, Lrclib, Response, BUSY_WAIT, LONGEST_WAIT, SPACING, USER_AGENT};
use super::*;
use crate::store::song::Songs;
use jodel_lyrics::lines::transcript_lyrics;
use jodel_lyrics::prepare::fitting;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Instant;

/// `lyrics` with every word timed (a second each, in order), by `by`,
/// as our aligner would.
fn timed_by(lyrics: &Lyrics, by: &str) -> Lyrics {
    let mut timed = lyrics.clone();
    let mut t = 1.0;
    for word in timed.lines.iter_mut().flat_map(|l| &mut l.words) {
        word.start = Some(t);
        word.end = Some(t + 0.8);
        word.confidence = 0.9;
        t += 1.0;
    }
    timed.timing.detail = jodel_lyrics::Detail::Words;
    timed.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new(by, 1));
    timed
}

/// A timer that marks what it timed.
struct Marker;

impl WordTimer for Marker {
    fn ready(&self) -> bool {
        true
    }

    fn maker(&self) -> Maker {
        Maker::new("marker", 1)
    }

    fn time(&self, _: &Path, lyrics: &Lyrics, _: &Text) -> Result<Lyrics, String> {
        Ok(timed_by(lyrics, "marker"))
    }
}

/// A timer that also hears: two lines, from any voice.
struct Transcriber;

impl WordTimer for Transcriber {
    fn ready(&self) -> bool {
        true
    }

    fn maker(&self) -> Maker {
        Maker::new("marker", 1)
    }

    fn time(&self, _: &Path, lyrics: &Lyrics, _: &Text) -> Result<Lyrics, String> {
        Ok(timed_by(lyrics, "marker"))
    }

    fn transcribe(&self, _: &Path) -> Result<(Lyrics, Lyrics), String> {
        let heard = jodel_lyrics::asr::Transcript {
            parts: vec![jodel_lyrics::asr::Part {
                start: 0.0,
                end: 30.0,
                text: "Heard this line. And then another one".into(),
            }],
            ..Default::default()
        };
        let text = transcript_lyrics(&heard, asr_maker());
        let timed = timed_by(&text, "marker");
        Ok((text, timed))
    }
}

/// A track no source has lyrics for is heard from its voice instead:
/// marked as heard (no trusted source), timed, kept, and said settled
/// as heard.
#[test]
fn a_track_with_no_lyrics_found_is_heard_instead() {
    let dir = jodel_testkit::TempDir::new("lyrics-heard");
    let song = dir.join("song.flac");
    fs::write(&song, b"not audio").unwrap();
    let probe = |path: &Path| {
        Some(Track {
            path: path.to_owned(),
            ..Track::default()
        })
    };
    let settled = Arc::new(Mutex::new(Vec::new()));
    let told = Arc::clone(&settled);
    let options = Options {
        songs: Some(Songs::open(dir.join("cache"))),
        online: false,
        http: Arc::new(Web::new()),
        base: "http://lrclib.test".into(),
        probe: Arc::new(probe),
        timer: Some(Arc::new(Transcriber)),
        working: None,
        done: Some(Arc::new(move |_: &Path, facts| {
            told.lock().unwrap().push(facts.how)
        })),
        written: None,
        audited: None,
        told: None,
        prepared: None,
        shone: None,
        stages: None,
    };
    let (tx, rx) = mpsc::channel();
    let worker = LyricsWorker::new(options, move |path, answer| {
        let _ = tx.send((path, answer));
    });
    worker.want(vec![song.clone()]);
    let wait = Duration::from_secs(10);
    // Not "none found" first: the heard lyrics, timed.
    let (path, answer) = rx.recv_timeout(wait).unwrap();
    assert_eq!(path, song);
    let Answer::Found { lyrics, timed, .. } = &answer else {
        panic!("{answer:?}")
    };
    assert!(matches!(lyrics.source, Source::Transcribed(_)));
    let texts: Vec<String> = lyrics.lines.iter().map(|l| l.text()).collect();
    assert_eq!(texts, ["Heard this line.", "And then another one"]);
    assert!(timed.is_some());
    assert_eq!(*settled.lock().unwrap(), [crate::core::LyricsFacts::Heard]);
    // Kept: asked again, it comes from the cache at once, still marked.
    worker.want(vec![song.clone()]);
    let (_, again) = rx.recv_timeout(wait).unwrap();
    assert!(
        matches!(&again, Answer::Found { lyrics, timed: Some(_), .. } if matches!(lyrics.source, Source::Transcribed(_))),
        "{again:?}"
    );
    drop(worker);
}

/// A hearer that takes a while and fails, counting its hearings.
struct SlowFailing(Arc<std::sync::atomic::AtomicUsize>);

impl WordTimer for SlowFailing {
    fn ready(&self) -> bool {
        true
    }

    fn maker(&self) -> Maker {
        Maker::new("marker", 1)
    }

    fn time(&self, _: &Path, lyrics: &Lyrics, _: &Text) -> Result<Lyrics, String> {
        Ok(timed_by(lyrics, "marker"))
    }

    fn transcribe(&self, _: &Path) -> Result<(Lyrics, Lyrics), String> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        thread::sleep(Duration::from_millis(300));
        Err("the GPU failed".into())
    }
}

/// A track no source has lyrics for is heard once a run, however often the
/// queue is got ready again (or the song wanted) while it is heard or
/// after: a hearing that failed is not tried again, the song settled as
/// none found.
#[test]
fn a_track_with_no_lyrics_found_is_heard_once_a_run() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let dir = jodel_testkit::TempDir::new("lyrics-once");
    let song = dir.join("song.flac");
    fs::write(&song, b"not audio").unwrap();
    let probe = |path: &Path| {
        Some(Track {
            path: path.to_owned(),
            ..Track::default()
        })
    };
    let hearings = Arc::new(AtomicUsize::new(0));
    let (busy_tx, busy_rx) = mpsc::channel();
    let busy_tx = Mutex::new(busy_tx);
    let (done_tx, done_rx) = mpsc::channel();
    let done_tx = Mutex::new(done_tx);
    let options = Options {
        songs: Some(Songs::open(dir.join("cache"))),
        online: false,
        http: Arc::new(Web::new()),
        base: "http://lrclib.test".into(),
        probe: Arc::new(probe),
        timer: Some(Arc::new(SlowFailing(Arc::clone(&hearings)))),
        working: Some(Arc::new(move |_: &Path, on: bool| {
            let _ = busy_tx.lock().unwrap().send(on);
        })),
        done: Some(Arc::new(move |_: &Path, facts| {
            let _ = done_tx.lock().unwrap().send(facts.how);
        })),
        written: None,
        audited: None,
        told: None,
        prepared: None,
        shone: None,
        stages: None,
    };
    let (tx, rx) = mpsc::channel();
    let worker = LyricsWorker::new(options, move |path, answer| {
        let _ = tx.send((path, answer));
    });
    let wait = Duration::from_secs(10);
    worker.prepare(vec![song.clone()]);
    assert!(busy_rx.recv_timeout(wait).unwrap(), "heard");
    // Got ready again, and wanted, while it is heard.
    for _ in 0..3 {
        worker.prepare(vec![song.clone()]);
        thread::sleep(Duration::from_millis(20));
    }
    worker.want(vec![song.clone()]);
    let (_, answer) = rx.recv_timeout(wait).unwrap();
    assert_eq!(answer, Answer::NotFound);
    let none = crate::core::LyricsFacts::NotFound;
    assert_eq!(done_rx.recv_timeout(wait).unwrap(), none);
    // And after: settled at once, not heard again.
    worker.want(Vec::new());
    worker.prepare(vec![song.clone()]);
    assert_eq!(done_rx.recv_timeout(wait).unwrap(), none);
    worker.want(vec![song.clone()]);
    let (_, answer) = rx.recv_timeout(wait).unwrap();
    assert_eq!(answer, Answer::NotFound);
    thread::sleep(Duration::from_millis(500));
    assert_eq!(hearings.load(Ordering::SeqCst), 1);
    drop(worker);
}

/// A hearer that hears as [`Transcriber`] does, counting its hearings.
struct CountingHearer(Arc<std::sync::atomic::AtomicUsize>);

impl WordTimer for CountingHearer {
    fn ready(&self) -> bool {
        true
    }

    fn maker(&self) -> Maker {
        Transcriber.maker()
    }

    fn time(&self, path: &Path, lyrics: &Lyrics, text: &Text) -> Result<Lyrics, String> {
        Transcriber.time(path, lyrics, text)
    }

    fn transcribe(&self, path: &Path) -> Result<(Lyrics, Lyrics), String> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Transcriber.transcribe(path)
    }
}

/// A track heard and kept is not heard again after a restart: the next
/// run's worker, on the same cache, finds its heard text and timing there,
/// got ready ahead or wanted.
#[test]
fn a_track_heard_and_kept_is_not_heard_again_after_a_restart() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let dir = jodel_testkit::TempDir::new("lyrics-restart");
    let song = dir.join("song.flac");
    fs::write(&song, b"not audio").unwrap();
    let hearings = Arc::new(AtomicUsize::new(0));
    let run = |hearings: &Arc<AtomicUsize>| {
        let (done_tx, done_rx) = mpsc::channel();
        let done_tx = Mutex::new(done_tx);
        let options = Options {
            songs: Some(Songs::open(dir.join("cache"))),
            online: false,
            http: Arc::new(Web::new()),
            base: "http://lrclib.test".into(),
            probe: Arc::new(|path: &Path| {
                Some(Track {
                    path: path.to_owned(),
                    ..Track::default()
                })
            }),
            timer: Some(Arc::new(CountingHearer(Arc::clone(hearings)))),
            working: None,
            done: Some(Arc::new(move |_: &Path, facts| {
                let _ = done_tx.lock().unwrap().send(facts.how);
            })),
            written: None,
            audited: None,
            told: None,
            prepared: None,
            shone: None,
            stages: None,
        };
        let (tx, rx) = mpsc::channel();
        let worker = LyricsWorker::new(options, move |path, answer| {
            let _ = tx.send((path, answer));
        });
        (worker, done_rx, rx)
    };
    let wait = Duration::from_secs(10);
    let (worker, done, _) = run(&hearings);
    worker.prepare(vec![song.clone()]);
    let heard = crate::core::LyricsFacts::Heard;
    assert_eq!(done.recv_timeout(wait).unwrap(), heard);
    drop(worker);
    assert_eq!(hearings.load(Ordering::SeqCst), 1);
    // The next run.
    let (worker, done, answers) = run(&hearings);
    worker.prepare(vec![song.clone()]);
    assert_eq!(done.recv_timeout(wait).unwrap(), heard);
    worker.want(vec![song.clone()]);
    let (_, answer) = answers.recv_timeout(wait).unwrap();
    assert!(
        matches!(&answer, Answer::Found { lyrics, timed: Some(_), .. } if matches!(lyrics.source, Source::Transcribed(_))),
        "{answer:?}"
    );
    assert_eq!(hearings.load(Ordering::SeqCst), 1);
    drop(worker);
}

#[test]
fn lyrics_found_come_again_with_their_words_timed_and_kept() {
    let dir = jodel_testkit::TempDir::new("lyrics-timer");
    let song = dir.join("song.flac");
    fs::write(&song, b"not audio").unwrap();
    fs::write(dir.join("song.lrc"), "[00:01.00]One line\n").unwrap();
    let probe = |path: &Path| {
        Some(Track {
            path: path.to_owned(),
            ..Track::default()
        })
    };
    let options = Options {
        songs: Some(Songs::open(dir.join("cache"))),
        online: false,
        http: Arc::new(Web::new()),
        base: "http://lrclib.test".into(),
        probe: Arc::new(probe),
        timer: Some(Arc::new(Marker)),
        working: None,
        done: None,
        written: None,
        audited: None,
        told: None,
        prepared: None,
        shone: None,
        stages: None,
    };
    let (tx, rx) = mpsc::channel();
    let worker = LyricsWorker::new(options, move |path, answer| {
        let _ = tx.send((path, answer));
    });
    worker.want(vec![song.clone()]);
    let wait = Duration::from_secs(10);
    let timed = |a: &Answer| match a {
        Answer::Found { timed, .. } => timed
            .as_ref()
            .and_then(|t| t.timing.origin.aligner().cloned()),
        _ => None,
    };
    // First as found, then timed.
    let (_, first) = rx.recv_timeout(wait).unwrap();
    assert_eq!(timed(&first), None);
    let (path, second) = rx.recv_timeout(wait).unwrap();
    assert_eq!(path, song);
    assert_eq!(timed(&second), Some(jodel_lyrics::Maker::new("marker", 1)));
    // Kept: asked again, it comes timed at once.
    worker.want(vec![song.clone()]);
    let (_, again) = rx.recv_timeout(wait).unwrap();
    assert_eq!(timed(&again), Some(jodel_lyrics::Maker::new("marker", 1)));
    // A timing kept by an older aligner is passed over and made again.
    let key = Songs::open(dir.join("cache")).folder(&song).unwrap();
    let mut older = store::timed(&key).unwrap();
    older.timing.origin = jodel_lyrics::Origin::Aligner(Maker::new("marker", 0));
    let Answer::Found { lyrics: text, .. } = &first else {
        panic!("its text found");
    };
    store::store_timed(&key, text, &older).unwrap();
    worker.want(vec![song.clone()]);
    let (_, stale) = rx.recv_timeout(wait).unwrap();
    assert_eq!(timed(&stale), None);
    let (_, renewed) = rx.recv_timeout(wait).unwrap();
    assert_eq!(timed(&renewed), Some(Maker::new("marker", 1)));
    assert_eq!(
        store::timed(&key).unwrap().timing.origin.aligner().cloned(),
        Some(Maker::new("marker", 1))
    );
    drop(worker);
}

/// A timer that keeps the words set by hand where they were set (as the
/// aligner does), and says when it was asked to time a text as edited.
struct Keeper(Arc<Mutex<Vec<bool>>>);

impl WordTimer for Keeper {
    fn ready(&self) -> bool {
        true
    }

    fn maker(&self) -> Maker {
        Maker::new("marker", 1)
    }

    fn time(&self, _: &Path, lyrics: &Lyrics, text: &Text) -> Result<Lyrics, String> {
        let edited = matches!(text, Text::Edited);
        self.0.lock().unwrap().push(edited);
        let mut timed = timed_by(lyrics, "marker");
        for w in timed.lines.iter_mut().flat_map(|l| &mut l.words) {
            w.keep_pin();
        }
        Ok(timed)
    }
}

/// A song edited by an older player (its pin-only edits in its folder):
/// timed again as edited (only then delivered), its words set by hand
/// where they were set and its marks on; at the next start taken over as
/// a saved record, found so without timing it; saved again as it is (no
/// timing); its edits forgotten, its text as found again.
#[test]
fn an_older_players_edits_are_timed_then_taken_over_as_a_saved_record() {
    let dir = jodel_testkit::TempDir::new("lyrics-edited");
    let song = dir.join("song.flac");
    fs::write(&song, b"not audio").unwrap();
    fs::write(
        dir.join("song.lrc"),
        "[00:01.00]One line\n[00:03.00]Two here\n",
    )
    .unwrap();
    let probe = |path: &Path| {
        Some(Track {
            path: path.to_owned(),
            ..Track::default()
        })
    };
    let asked = Arc::new(Mutex::new(Vec::new()));
    // What came of the writes of the edits, apart from the answers.
    let (acks_to, acks) = mpsc::channel();
    let acks_to = Mutex::new(acks_to);
    let options = Options {
        songs: Some(Songs::open(dir.join("cache"))),
        timer: Some(Arc::new(Keeper(Arc::clone(&asked)))),
        probe: Arc::new(probe),
        written: Some(Arc::new(move |_, ack| {
            let _ = acks_to.lock().unwrap().send(ack);
        })),
        ..Options::new(false)
    };
    let start = || {
        let (tx, rx) = mpsc::channel();
        let worker = LyricsWorker::new(options.clone(), move |path, answer| {
            let _ = tx.send((path, answer));
        });
        worker.want(vec![song.clone()]);
        (worker, rx)
    };
    let wait = Duration::from_secs(10);
    let (worker, rx) = start();
    let _ = rx.recv_timeout(wait).unwrap();
    let Answer::Found { timed: Some(_), .. } = rx.recv_timeout(wait).unwrap().1 else {
        panic!("not timed");
    };
    drop(worker);
    // An older player's edits: "line" moved, "Two" not to be sung, "here"
    // written "there".
    let folder = Songs::open(dir.join("cache")).folder(&song).unwrap();
    let legacy = "jodeldiplom-cache lyric-edits 2 by jodeldiplom 0.0.9\nkey k\nsource sidecar\n\
                  line\nword - - - One\nword 2.200000 2.600000 - line\n\
                  line\nword - - not-sung Two\nword - - - there\n";
    durable::write_atomic(
        &folder.join(crate::store::song::LYRIC_EDITS),
        legacy.as_bytes(),
    )
    .unwrap();
    let Some(edits::Kept::Pins(edits)) = edits::load(&folder) else {
        panic!("not read")
    };
    let check = |answer: Answer| {
        let Answer::Found {
            lyrics,
            timed: Some(timed),
            ..
        } = answer
        else {
            panic!("not timed: {answer:?}");
        };
        let texts: Vec<String> = lyrics.lines.iter().map(|l| l.text()).collect();
        assert_eq!(texts, ["One line", "Two there"]);
        assert_eq!(timed.edits(), edits);
        assert_eq!(timed.lines[0].words[1].edit.pin, Some((2.2, 2.6)));
        assert!(timed.lines[1].words[0].edit.not_sung);
        assert!(timed.lines[1].words[1].is_timed());
        timed
    };
    let (worker, rx) = start();
    let _ = rx.recv_timeout(wait).unwrap();
    let timed = check(rx.recv_timeout(wait).unwrap().1);
    assert_eq!(timed.timing.origin.hand(), None, "timed around its pins");
    assert_eq!(*asked.lock().unwrap(), [false, true]);
    drop(worker);
    // A look-up never writes (the story's, on its own thread, among them):
    // only the lyrics' worker takes the edits over.
    let file = folder.join(crate::store::song::LYRIC_EDITS);
    let before = fs::read(&file).unwrap();
    let story = super::settled(&options, &song).unwrap().unwrap();
    assert_eq!(story.timing.origin.hand(), None);
    assert_eq!(fs::read(&file).unwrap(), before, "nothing written");
    // The next start: taken over as a saved record of that timing, as it
    // is, at once (no timing).
    let (worker, rx) = start();
    let saved = check(rx.recv_timeout(wait).unwrap().1);
    assert_eq!(saved.timing.origin.hand(), Some(jodel_lyrics::Hand::Saved));
    let words = |l: &Lyrics| -> Vec<(String, Option<f64>)> {
        let words = l.lines.iter().flat_map(|l| &l.words);
        words.map(|w| (w.text.clone(), w.start)).collect()
    };
    assert_eq!(words(&saved), words(&timed));
    assert_eq!(asked.lock().unwrap().len(), 2);
    assert!(matches!(
        edits::load(&folder),
        Some(edits::Kept::Record(r)) if r.status() == jodel_lyrics::Hand::Saved
    ));
    // The older player's file kept as it was, beside the record.
    let original = folder.join(edits::original(2));
    assert_eq!(fs::read_to_string(original).unwrap(), legacy);
    // Saved again with a word marked: kept as it is, not timed.
    let mut more = saved.clone();
    more.lines[0].words[0].edit.not_sung = true;
    worker.edited(song.clone(), edits::EditsWrite::Keep(more.clone().into()));
    let told = acks.recv_timeout(wait).unwrap();
    assert!(matches!(told, WriteAck::Kept(0)), "kept: {told:?}");
    let Answer::Found {
        timed: Some(kept), ..
    } = rx.recv_timeout(wait).unwrap().1
    else {
        panic!("not kept");
    };
    assert_eq!(kept, more);
    assert_eq!(asked.lock().unwrap().len(), 2);
    // Forgotten (Revert): the record set aside, nothing looked up nor
    // timed for it; its timing as detected still kept.
    let track = Track {
        path: song.clone(),
        ..Track::default()
    };
    let detected =
        std::sync::Arc::new(super::detected(&track, &folder).expect("the timing detected"));
    let forget = edits::EditsWrite::Forget {
        serial: 2,
        detected: Some(detected),
    };
    worker.edited(song.clone(), forget);
    assert_eq!(acks.recv_timeout(wait).unwrap(), WriteAck::Reverted(2));
    assert!(
        rx.recv_timeout(Duration::from_millis(300)).is_err(),
        "no look-up"
    );
    assert_eq!(asked.lock().unwrap().len(), 2);
    assert!(edits::load(&folder).is_none());
    let plain = super::detected(&track, &folder).expect("the timing detected");
    let texts: Vec<String> = plain.lines.iter().map(|l| l.text()).collect();
    assert_eq!(texts, ["One line", "Two here"]);
    assert!(plain
        .lines
        .iter()
        .flat_map(|l| &l.words)
        .all(|w| !w.edit.is_set()));
    drop(worker);
}

/// A Revert asked while a look-up of the same song runs: what that look-up
/// found (the edits it forgot) is neither timed, settled nor delivered,
/// before the Revert's answer or after it.
#[test]
fn a_revert_while_its_song_is_looked_up_drops_what_the_look_up_found() {
    let dir = jodel_testkit::TempDir::new("lyrics-revert-race");
    let song = dir.join("song.flac");
    fs::write(&song, b"not audio").unwrap();
    fs::write(dir.join("song.lrc"), "[00:01.00]One line\n").unwrap();
    // The look-up held as it begins, until the Revert is asked.
    let (began_to, began) = mpsc::channel();
    let (go_to, go) = mpsc::channel::<()>();
    let gate = Mutex::new(Some((began_to, go)));
    let probe = move |path: &Path| {
        if let Some((began_to, go)) = gate.lock().unwrap().take() {
            began_to.send(()).unwrap();
            go.recv().unwrap();
        }
        Some(Track {
            path: path.to_owned(),
            ..Track::default()
        })
    };
    let asked = Arc::new(Mutex::new(Vec::new()));
    let (acks_to, acks) = mpsc::channel();
    let acks_to = Mutex::new(acks_to);
    let (done_to, done) = mpsc::channel();
    let done_to = Mutex::new(done_to);
    let options = Options {
        songs: Some(Songs::open(dir.join("cache"))),
        timer: Some(Arc::new(Keeper(Arc::clone(&asked)))),
        probe: Arc::new(probe),
        written: Some(Arc::new(move |_, ack| {
            let _ = acks_to.lock().unwrap().send(ack);
        })),
        done: Some(Arc::new(move |_, settled| {
            let _ = done_to.lock().unwrap().send(settled);
        })),
        ..Options::new(false)
    };
    let (tx, rx) = mpsc::channel();
    let worker = LyricsWorker::new(options, move |path, answer| {
        let _ = tx.send((path, answer));
    });
    worker.want(vec![song.clone()]);
    let wait = Duration::from_secs(10);
    began.recv_timeout(wait).unwrap();
    let detected = timed_by(&Lyrics::parse_text("One line", Source::Lrclib), "detected");
    let forget = edits::EditsWrite::Forget {
        serial: 7,
        detected: Some(Arc::new(detected.clone())),
    };
    worker.edited(song.clone(), forget);
    go_to.send(()).unwrap();
    assert_eq!(acks.recv_timeout(wait).unwrap(), WriteAck::Reverted(7));
    let settled = done.recv_timeout(wait).unwrap();
    assert_eq!(settled.how, crate::core::LyricsFacts::Timed);
    let quiet = Duration::from_millis(500);
    assert!(rx.recv_timeout(quiet).is_err(), "nothing delivered");
    assert!(
        done.recv_timeout(quiet).is_err(),
        "settled once, as detected"
    );
    assert!(asked.lock().unwrap().is_empty(), "nothing timed");
    drop(worker);
}

/// A Revert without the song's timing as detected has the song looked up
/// after it, and is always answered: at once where nothing times its words
/// (the timer not ready), none found said so, and the words timed for a
/// song no longer wanted delivered all the same (owed to the write).
#[test]
fn a_revert_without_the_timing_detected_is_always_answered() {
    let dir = jodel_testkit::TempDir::new("lyrics-revert-answered");
    let song = dir.join("song.flac");
    let bare = dir.join("bare.flac");
    fs::write(&song, b"not audio").unwrap();
    fs::write(&bare, b"not audio").unwrap();
    fs::write(dir.join("song.lrc"), "[00:01.00]One line\n").unwrap();
    let probe = |path: &Path| {
        Some(Track {
            path: path.to_owned(),
            ..Track::default()
        })
    };
    let start = |timer: Option<Arc<dyn WordTimer>>| {
        let (tx, rx) = mpsc::channel();
        let options = Options {
            songs: Some(Songs::open(dir.join("cache"))),
            timer,
            probe: Arc::new(probe),
            ..Options::new(false)
        };
        let worker = LyricsWorker::new(options, move |path, answer| {
            let _ = tx.send((path, answer));
        });
        (worker, rx)
    };
    let forget = |serial| edits::EditsWrite::Forget {
        serial,
        detected: None,
    };
    let wait = Duration::from_secs(10);
    // Nothing times its words: the words as found, at once.
    let (worker, rx) = start(None);
    worker.edited(song.clone(), forget(1));
    let (path, answer) = rx.recv_timeout(wait).unwrap();
    assert_eq!(path, song);
    assert!(matches!(answer, Answer::Found { .. }), "{answer:?}");
    // None found: said so.
    worker.edited(bare.clone(), forget(2));
    let (path, answer) = rx.recv_timeout(wait).unwrap();
    assert_eq!(path, bare);
    assert!(matches!(answer, Answer::NotFound), "{answer:?}");
    drop(worker);
    // Timed, no song wanted: as found at once, then timed.
    let (worker, rx) = start(Some(Arc::new(Marker)));
    worker.edited(song.clone(), forget(3));
    let (_, first) = rx.recv_timeout(wait).unwrap();
    assert!(
        matches!(first, Answer::Found { timed: None, .. }),
        "{first:?}"
    );
    let (path, then) = rx.recv_timeout(wait).unwrap();
    assert_eq!(path, song);
    assert!(
        matches!(then, Answer::Found { timed: Some(_), .. }),
        "{then:?}"
    );
    drop(worker);
}

/// The song as detected is the timing kept of its text as found now, kept
/// or the file's own (beside it) alike: a timing of another text (the text
/// found again since, the file beside it changed, not timed yet) is none;
/// its source the text's.
#[test]
fn the_song_as_detected_is_of_its_text_as_found_now() {
    let dir = jodel_testkit::TempDir::new("lyrics-detected-text");
    let song = dir.join("song.flac");
    fs::write(&song, b"not audio").unwrap();
    let folder = Songs::open(dir.join("cache")).folder(&song).unwrap();
    let track = Track {
        path: song.clone(),
        ..Track::default()
    };
    let first = Lyrics::parse_text("One line", Source::Lrclib);
    store::store_text(&folder, &first).unwrap();
    store::store_timed(&folder, &first, &timed_by(&first, "marker")).unwrap();
    let detected = super::detected(&track, &folder).expect("of its text");
    assert_eq!(detected.source, Source::Lrclib);
    assert_eq!(detected.lines[0].text(), "One line");
    let again = Lyrics::parse_text("Another line altogether", Source::Lrclib);
    store::store_text(&folder, &again).unwrap();
    assert!(
        super::detected(&track, &folder).is_err(),
        "another text's timing"
    );
    // The file's own text, beside it: its timing stands while it does.
    fs::write(dir.join("song.lrc"), "[00:01.00]Beside it\n").unwrap();
    let Kept::Current(own) = super::finder::local_text(&track, Some(&folder)) else {
        panic!("the file beside it read");
    };
    store::store_timed(&folder, &own, &timed_by(&own, "marker")).unwrap();
    let detected = super::detected(&track, &folder).expect("of the file's own text");
    assert_eq!(detected.lines[0].text(), "Beside it");
    fs::write(dir.join("song.lrc"), "[00:01.00]Changed since\n").unwrap();
    assert!(
        super::detected(&track, &folder).is_err(),
        "the file changed"
    );
}

/// A hearer held until let go, saying when it begins.
struct HeldHearer(Mutex<Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>>);

impl WordTimer for HeldHearer {
    fn ready(&self) -> bool {
        true
    }

    fn maker(&self) -> Maker {
        Maker::new("marker", 1)
    }

    fn time(&self, _: &Path, lyrics: &Lyrics, _: &Text) -> Result<Lyrics, String> {
        Ok(timed_by(lyrics, "marker"))
    }

    fn transcribe(&self, path: &Path) -> Result<(Lyrics, Lyrics), String> {
        if let Some((began, go)) = self.0.lock().unwrap().take() {
            began.send(()).unwrap();
            go.recv().unwrap();
        }
        Transcriber.transcribe(path)
    }
}

/// A Revert (without the timing detected) asked while its song is heard:
/// the look-up after it asks the same hearing, and what it hears answers
/// the Revert (the hearing is taken by the last look-up that asked it, as
/// it ends).
#[test]
fn a_revert_while_its_song_is_heard_takes_the_hearing() {
    let dir = jodel_testkit::TempDir::new("lyrics-revert-heard");
    let song = dir.join("song.flac");
    fs::write(&song, b"not audio").unwrap();
    let (looked_to, looked) = mpsc::channel();
    let looked_to = Mutex::new(looked_to);
    let probe = move |path: &Path| {
        let _ = looked_to.lock().unwrap().send(());
        Some(Track {
            path: path.to_owned(),
            ..Track::default()
        })
    };
    let (began_to, began) = mpsc::channel();
    let (go_to, go) = mpsc::channel();
    let hearer = HeldHearer(Mutex::new(Some((began_to, go))));
    let (tx, rx) = mpsc::channel();
    let options = Options {
        songs: Some(Songs::open(dir.join("cache"))),
        timer: Some(Arc::new(hearer)),
        probe: Arc::new(probe),
        ..Options::new(false)
    };
    let worker = LyricsWorker::new(options, move |path, answer| {
        let _ = tx.send((path, answer));
    });
    let wait = Duration::from_secs(10);
    worker.want(vec![song.clone()]);
    began.recv_timeout(wait).unwrap();
    while looked.try_recv().is_ok() {}
    let forget = edits::EditsWrite::Forget {
        serial: 1,
        detected: None,
    };
    worker.edited(song.clone(), forget);
    // The look-up after the Revert, routed to the hearing under way.
    looked.recv_timeout(wait).unwrap();
    thread::sleep(Duration::from_millis(300));
    go_to.send(()).unwrap();
    let (path, answer) = rx.recv_timeout(wait).unwrap();
    assert_eq!(path, song);
    assert!(
        matches!(answer, Answer::Found { timed: Some(_), .. }),
        "{answer:?}"
    );
    drop(worker);
}

/// What the voice of the songs in these tests is heard to sing.
const HEARD: &str = "You search through the years and you wipe away the tears. You find \
    a woman, not a girl, but a feeling like the beginning of the world.";

/// A timer that hears [`HEARD`] and picks the text to time as the
/// speech timer does.
struct Hearer;

impl WordTimer for Hearer {
    fn ready(&self) -> bool {
        true
    }

    fn maker(&self) -> Maker {
        Maker::new("hearer", 1)
    }

    fn time(&self, _: &Path, lyrics: &Lyrics, text: &Text) -> Result<Lyrics, String> {
        let Text::Found(others) = text else {
            return Ok(timed_by(lyrics, "hearer"));
        };
        let (text, fit) = fitting(lyrics, HEARD, others);
        let mut timed = timed_by(&text, "hearer");
        timed.timing.fit = fit;
        Ok(timed)
    }
}

#[test]
fn a_fetched_text_that_does_not_fit_is_swapped_for_one_that_does() {
    let dir = jodel_testkit::TempDir::new("lyrics-fit");
    let song = dir.join("song.flac");
    fs::write(&song, b"not audio").unwrap();
    let record = |id: u32, text: &str| {
        format!(
            r#"{{"id":{id},"trackName":"Song","artistName":"Band","albumName":"LP",
            "duration":200,"instrumental":false,"plainLyrics":"{text}"}}"#
        )
    };
    let wrong = record(1, "Hello there\\nGeneral Kenobi\\nYou are a bold one");
    let right = record(
        2,
        "You search through the years\\nAnd you wipe away the tears\\n\
         You find a woman, not a girl\\nBut a feeling like the beginning of the world",
    );
    let search = format!("[{wrong},{right}]");
    let web = Stub::new(move |url, _| {
        if url.contains("/api/search") {
            ok(&search)
        } else {
            ok(&wrong)
        }
    });
    let probe = |path: &Path| {
        Some(Track {
            path: path.to_owned(),
            title: Some("Song".into()),
            artist: Some("Band".into()),
            album: Some("LP".into()),
            duration: Some(200.0),
            ..Track::default()
        })
    };
    let options = Options {
        songs: Some(Songs::open(dir.join("cache"))),
        online: true,
        http: web.clone(),
        base: "http://lrclib.test".into(),
        probe: Arc::new(probe),
        timer: Some(Arc::new(Hearer)),
        working: None,
        done: None,
        written: None,
        audited: None,
        told: None,
        prepared: None,
        shone: None,
        stages: None,
    };
    let (tx, rx) = mpsc::channel();
    let worker = LyricsWorker::new(options, move |path, answer| {
        let _ = tx.send((path, answer));
    });
    worker.want(vec![song.clone()]);
    let wait = Duration::from_secs(10);
    let first_line = |a: &Answer| match a {
        Answer::Found { lyrics, .. } => lyrics.lines[0].text(),
        other => panic!("{other:?}"),
    };
    // As found first (the wrong text), then the right one, timed.
    assert_eq!(first_line(&rx.recv_timeout(wait).unwrap().1), "Hello there");
    let (_, timed) = rx.recv_timeout(wait).unwrap();
    assert_eq!(first_line(&timed), "You search through the years");
    assert!(matches!(&timed, Answer::Found { timed: Some(t), .. }
        if t.lines[0].text() == "You search through the years"
            && t.timing.fit.is_some_and(|f| f.swapped && f.fits())));
    assert!(web.asked().iter().any(|u| u.contains("/api/search")));
    // Kept: the right text is the song's from now on.
    let key = Songs::open(dir.join("cache")).folder(&song).unwrap();
    let Kept::Current(kept) = store::text(&key) else {
        panic!("not kept");
    };
    assert_eq!(kept.lines[0].text(), "You search through the years");
    drop(worker);
}

/// A timer that finds the text fits and times it with its last line put
/// in again, as a repeat heard and left out of the text.
struct Repeater;

impl WordTimer for Repeater {
    fn ready(&self) -> bool {
        true
    }

    fn maker(&self) -> Maker {
        Maker::new("repeater", 1)
    }

    fn time(&self, _: &Path, lyrics: &Lyrics, _: &Text) -> Result<Lyrics, String> {
        let mut text = lyrics.clone();
        let last = text.lines.last().cloned().unwrap();
        text.lines.push(jodel_lyrics::Line {
            synced: None,
            ..last
        });
        let mut timed = timed_by(&text, "repeater");
        timed.timing.fit = Some(jodel_lyrics::Fit::new(0.8, false));
        Ok(timed)
    }
}

#[test]
fn a_fitting_text_timed_with_repeats_put_in_is_kept_as_found() {
    let dir = jodel_testkit::TempDir::new("lyrics-repeats");
    let song = dir.join("song.flac");
    fs::write(&song, b"not audio").unwrap();
    let record = r#"{"id":1,"trackName":"Song","artistName":"Band","albumName":"LP",
        "duration":200,"instrumental":false,"plainLyrics":"First line\nThe chorus"}"#;
    let web = Stub::new(move |_, _| ok(record));
    let probe = |path: &Path| {
        Some(Track {
            path: path.to_owned(),
            title: Some("Song".into()),
            artist: Some("Band".into()),
            album: Some("LP".into()),
            duration: Some(200.0),
            ..Track::default()
        })
    };
    let options = Options {
        songs: Some(Songs::open(dir.join("cache"))),
        online: true,
        http: web.clone(),
        base: "http://lrclib.test".into(),
        probe: Arc::new(probe),
        timer: Some(Arc::new(Repeater)),
        working: None,
        done: None,
        written: None,
        audited: None,
        told: None,
        prepared: None,
        shone: None,
        stages: None,
    };
    let (tx, rx) = mpsc::channel();
    let worker = LyricsWorker::new(options, move |path, answer| {
        let _ = tx.send((path, answer));
    });
    worker.want(vec![song.clone()]);
    let wait = Duration::from_secs(10);
    let texts = |l: &Lyrics| l.lines.iter().map(|l| l.text()).collect::<Vec<_>>();
    let _found = rx.recv_timeout(wait).unwrap();
    let (_, answer) = rx.recv_timeout(wait).unwrap();
    let Answer::Found {
        lyrics,
        timed: Some(timed),
        ..
    } = &answer
    else {
        panic!("{answer:?}");
    };
    // Shown with the repeat; the text stays as found, not taken for
    // another one, in the answer and in the cache.
    assert_eq!(texts(timed), ["First line", "The chorus", "The chorus"]);
    assert_eq!(texts(lyrics), ["First line", "The chorus"]);
    let key = Songs::open(dir.join("cache")).folder(&song).unwrap();
    let Kept::Current(kept) = store::text(&key) else {
        panic!("not kept");
    };
    assert_eq!(texts(&kept), ["First line", "The chorus"]);
    assert_eq!(store::timed(&key).unwrap().lines.len(), 3);
    drop(worker);
}

/// A song got ready ahead is timed into the cache without a word to
/// the app, but for its timing starting and ending; wanted then, it
/// comes timed at once.
#[test]
fn songs_got_ready_ahead_are_timed_into_the_cache_quietly() {
    let dir = jodel_testkit::TempDir::new("lyrics-ahead");
    let song = dir.join("song.flac");
    fs::write(&song, b"not audio").unwrap();
    fs::write(dir.join("song.lrc"), "[00:01.00]One line\n").unwrap();
    let probe = |path: &Path| {
        Some(Track {
            path: path.to_owned(),
            ..Track::default()
        })
    };
    let (busy_tx, busy_rx) = mpsc::channel();
    let busy_tx = Mutex::new(busy_tx);
    let (done_tx, done_rx) = mpsc::channel();
    let done_tx = Mutex::new(done_tx);
    let options = Options {
        songs: Some(Songs::open(dir.join("cache"))),
        online: false,
        http: Arc::new(Web::new()),
        base: "http://lrclib.test".into(),
        probe: Arc::new(probe),
        timer: Some(Arc::new(Marker)),
        working: Some(Arc::new(move |path: &Path, on: bool| {
            let _ = busy_tx.lock().unwrap().send((path.to_owned(), on));
        })),
        done: Some(Arc::new(move |path: &Path, facts| {
            let _ = done_tx.lock().unwrap().send((path.to_owned(), facts.how));
        })),
        written: None,
        audited: None,
        told: None,
        prepared: None,
        shone: None,
        stages: None,
    };
    let (tx, rx) = mpsc::channel();
    let worker = LyricsWorker::new(options, move |path, answer| {
        let _ = tx.send((path, answer));
    });
    worker.prepare(vec![song.clone()]);
    let wait = Duration::from_secs(10);
    assert_eq!(busy_rx.recv_timeout(wait).unwrap(), (song.clone(), true));
    assert_eq!(busy_rx.recv_timeout(wait).unwrap(), (song.clone(), false));
    // Done with once its timing is in the cache (the timing ends before).
    let timed = (song.clone(), crate::core::LyricsFacts::Timed);
    assert_eq!(done_rx.recv_timeout(wait).unwrap(), timed);
    assert!(rx.recv_timeout(Duration::from_millis(200)).is_err());
    worker.want(vec![song.clone()]);
    let (_, answer) = rx.recv_timeout(wait).unwrap();
    let by = match answer {
        Answer::Found { timed, .. } => timed.and_then(|t| t.timing.origin.aligner().cloned()),
        _ => None,
    };
    assert_eq!(by, Some(jodel_lyrics::Maker::new("marker", 1)));
    drop(worker);
}

/// A timer that times only once let go (until then each timing waits).
struct Gated(Arc<(Mutex<bool>, std::sync::Condvar)>);

impl WordTimer for Gated {
    fn ready(&self) -> bool {
        true
    }

    fn maker(&self) -> Maker {
        Maker::new("marker", 1)
    }

    fn time(&self, _: &Path, lyrics: &Lyrics, _: &Text) -> Result<Lyrics, String> {
        let (open, told) = &*self.0;
        let mut open = open.lock().unwrap();
        while !*open {
            open = told.wait(open).unwrap();
        }
        Ok(timed_by(lyrics, "marker"))
    }
}

/// The queue got ready again (the track playing changed) while songs'
/// words, found, wait to be timed: they are not looked up again, nor told
/// found again; each is timed once.
#[test]
fn songs_waiting_to_be_timed_are_not_found_again_when_the_queue_asks_anew() {
    let dir = jodel_testkit::TempDir::new("lyrics-anew");
    let songs: Vec<PathBuf> = (0..3)
        .map(|k| {
            let song = dir.join(format!("song{k}.flac"));
            fs::write(&song, b"not audio").unwrap();
            fs::write(dir.join(format!("song{k}.lrc")), "[00:01.00]One line\n").unwrap();
            song
        })
        .collect();
    let probe = |path: &Path| {
        Some(Track {
            path: path.to_owned(),
            ..Track::default()
        })
    };
    let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let found = Arc::new(Mutex::new(Vec::new()));
    let (done_tx, done_rx) = mpsc::channel();
    let done_tx = Mutex::new(done_tx);
    let options = Options {
        songs: Some(Songs::open(dir.join("cache"))),
        online: false,
        http: Arc::new(Web::new()),
        base: "http://lrclib.test".into(),
        probe: Arc::new(probe),
        timer: Some(Arc::new(Gated(Arc::clone(&gate)))),
        working: None,
        done: Some(Arc::new(move |path: &Path, _| {
            let _ = done_tx.lock().unwrap().send(path.to_owned());
        })),
        written: None,
        audited: None,
        told: Some(Arc::new({
            let found = Arc::clone(&found);
            move |path: &Path, words| {
                if matches!(words, Words::Found(_)) {
                    found.lock().unwrap().push(path.to_owned());
                }
            }
        })),
        prepared: None,
        shone: None,
        stages: None,
    };
    let worker = LyricsWorker::new(options, |_, _| {});
    worker.prepare(songs.clone());
    let until = Instant::now() + Duration::from_secs(10);
    while found.lock().unwrap().len() < songs.len() && Instant::now() < until {
        thread::sleep(Duration::from_millis(10));
    }
    // Asked anew, from another song on, twice, while the timer waits.
    let mut turned = songs.clone();
    turned.rotate_left(1);
    worker.prepare(turned);
    worker.prepare(songs.clone());
    thread::sleep(Duration::from_millis(300));
    *gate.0.lock().unwrap() = true;
    gate.1.notify_all();
    let mut done: Vec<PathBuf> = (0..songs.len())
        .map(|_| done_rx.recv_timeout(Duration::from_secs(10)).unwrap())
        .collect();
    done.sort();
    assert_eq!(done, songs, "each timed once");
    assert!(done_rx.recv_timeout(Duration::from_millis(300)).is_err());
    let mut told = found.lock().unwrap().clone();
    told.sort();
    assert_eq!(told, songs, "each told found once");
    drop(worker);
}

/// How a stub answers the `n`-th request, for `url`.
type Answering = dyn Fn(&str, usize) -> Result<Response, String> + Send + Sync;

/// A web that answers by a rule, and keeps what it was asked.
struct Stub {
    asked: Mutex<Vec<String>>,
    answer: Box<Answering>,
}

impl Stub {
    fn new(
        answer: impl Fn(&str, usize) -> Result<Response, String> + Send + Sync + 'static,
    ) -> Arc<Stub> {
        Arc::new(Stub {
            asked: Mutex::new(Vec::new()),
            answer: Box::new(answer),
        })
    }

    fn asked(&self) -> Vec<String> {
        self.asked.lock().unwrap().clone()
    }
}

impl Http for Stub {
    fn get(&self, url: &str) -> Result<Response, String> {
        let n = {
            let mut asked = self.asked.lock().unwrap();
            asked.push(url.to_owned());
            asked.len() - 1
        };
        (self.answer)(url, n)
    }
}

fn ok(body: &str) -> Result<Response, String> {
    Ok(Response {
        status: 200,
        body: body.into(),
        retry_after: None,
    })
}

fn status(status: u16) -> Result<Response, String> {
    Ok(Response {
        status,
        ..Response::default()
    })
}

const RECORD: &str = r#"{"id":7,"trackName":"Song","artistName":"Band","albumName":"LP",
    "duration":200,"instrumental":false,"plainLyrics":"Hello there\nGeneral Kenobi",
    "syncedLyrics":"[00:12.00]Hello there\n[00:15.50]General Kenobi"}"#;

/// A folder for one test, with a track file in it.
fn place(name: &str) -> (jodel_testkit::TempDir, std::path::PathBuf) {
    let dir = jodel_testkit::TempDir::new(&format!("lyrics-{name}"));
    let file = dir.join("song.flac");
    fs::write(&file, b"not really audio").unwrap();
    (dir, file)
}

fn track(file: &Path) -> Track {
    Track {
        path: file.to_owned(),
        title: Some("Song".into()),
        artist: Some("Band".into()),
        album: Some("LP".into()),
        duration: Some(200.4),
        ..Track::default()
    }
}

fn finder(dir: &Path, http: Arc<dyn Http>) -> Finder {
    Finder {
        songs: Some(Songs::open(dir.join("cache"))),
        online: true,
        lrclib: Lrclib::new(http, "http://lrclib.test"),
        timer: None,
    }
}

fn no_wait(_: Duration) -> bool {
    true
}

fn lines(answer: &Answer) -> Vec<String> {
    match answer {
        Answer::Found { lyrics, .. } => lyrics.lines.iter().map(|l| l.text()).collect(),
        other => panic!("no lyrics: {other:?}"),
    }
}

/// Every installed aligner's decode of the kept captures, against golden files.
mod golden;
mod lookup;
/// The lyrics' pieces: kept through manifests, taken over, never deleted on read.
mod pieces;

/// A timer that times by `marker`, counting its timings, and tells each
/// time a song's evidence is gathered (in a turn of the recogniser's on
/// the test's GPU stages, where it has them), a capture heard: kept, with
/// its vocal tracks, where it keeps them (`keep`). Each thread that asks
/// anything of it is noted; never the inspector's (it panics there).
struct Gathering {
    timed: std::sync::atomic::AtomicUsize,
    asked: Mutex<mpsc::Sender<PathBuf>>,
    stages: Option<&'static crate::work::stages::Stages>,
    keep: Option<Songs>,
    threads: Mutex<Vec<String>>,
    /// How many times it was asked to hear a song.
    heard: std::sync::atomic::AtomicUsize,
    /// The songs it was told are prepared for Inspect.
    prepared: Mutex<Vec<PathBuf>>,
    /// Why it was told preparation gave up on a song's tracks this run.
    gave_up: Mutex<Vec<String>>,
}

impl Gathering {
    /// The calling thread noted: never the inspector's.
    fn asked_on(&self) {
        let name = thread::current().name().unwrap_or("").to_owned();
        assert_ne!(
            name,
            super::worker::INSPECTOR,
            "a model asked for by the inspector"
        );
        self.threads.lock().unwrap().push(name);
    }
}

impl WordTimer for Gathering {
    fn ready(&self) -> bool {
        true
    }

    fn maker(&self) -> Maker {
        Maker::new("marker", 1)
    }

    fn time(&self, _: &Path, lyrics: &Lyrics, _: &Text) -> Result<Lyrics, String> {
        self.asked_on();
        (self.timed).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(timed_by(lyrics, "marker"))
    }

    fn transcribe(&self, _: &Path) -> Result<(Lyrics, Lyrics), String> {
        self.asked_on();
        (self.heard).fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Err("nothing heard".into())
    }

    fn evidence(&self, path: &Path) -> Result<evidence::KeptEvidence, String> {
        self.asked_on();
        let heard = || evidence::KeptEvidence {
            capture: super::tracks::tests::capture(),
            complete: true,
        };
        let kept = match self.stages {
            Some(stages) => stages.run(&[crate::work::stages::Stage::Hearing], "a test's", heard),
            None => heard(),
        };
        if let Some(song) = self.keep.as_ref().and_then(|s| s.folder(path)) {
            evidence::save(&song, &kept.capture, true).map_err(|e| e.to_string())?;
            super::tracks::keep(&song, &kept.capture);
        }
        let _ = self.asked.lock().unwrap().send(path.to_owned());
        Ok(kept)
    }
}

/// A worker for the song `song` (its lyrics beside it where `lyrics`)
/// timed by a [`Gathering`] (keeping what it gathers where `keep`); its
/// answers, and the songs whose evidence was gathered.
fn gathering(
    dir: &Path,
    song: &Path,
    (stages, lyrics, keep): (Option<&'static crate::work::stages::Stages>, bool, bool),
) -> (
    LyricsWorker,
    Arc<Gathering>,
    mpsc::Receiver<Answer>,
    mpsc::Receiver<PathBuf>,
) {
    durable::write_atomic(song, b"not audio").unwrap();
    if lyrics {
        durable::write_atomic(&song.with_extension("lrc"), b"[00:01.00]Some words\n").unwrap();
    }
    let songs = Songs::open(dir.join("cache"));
    let (asked, gathered) = mpsc::channel();
    let timer = Arc::new(Gathering {
        timed: Default::default(),
        asked: Mutex::new(asked),
        stages,
        keep: keep.then(|| songs.clone()),
        threads: Mutex::default(),
        heard: Default::default(),
        prepared: Mutex::default(),
        gave_up: Mutex::default(),
    });
    let told = Arc::clone(&timer);
    let options = Options {
        songs: Some(songs),
        timer: Some(Arc::clone(&timer) as Arc<dyn WordTimer>),
        prepared: Some(Arc::new(
            move |path: &Path, outcome: Result<(), String>| match outcome {
                Ok(()) => told.prepared.lock().unwrap().push(path.to_owned()),
                Err(why) => told.gave_up.lock().unwrap().push(why),
            },
        )),
        probe: Arc::new(|path: &Path| {
            Some(Track {
                path: path.to_owned(),
                ..Track::default()
            })
        }),
        ..Options::new(false)
    };
    let (tx, rx) = mpsc::channel();
    let worker = LyricsWorker::new(options, move |_, answer| {
        let _ = tx.send(answer);
    });
    (worker, timer, rx, gathered)
}
/// Aligners compared are extra work after the song's own timing, never a
/// condition for it: chosen, they leave its timing standing (asked again,
/// it comes from the cache, not timed again), and with no evidence kept of
/// the song's voice they are passed over, its evidence never gathered for
/// them (on the GPU, in the way of the songs' own timings): only the song's
/// preparation gathers it, once a run, however often it is asked for.
#[test]
fn comparisons_never_hold_up_a_songs_timing_nor_gather_its_evidence() {
    use std::sync::atomic::Ordering;
    let dir = jodel_testkit::TempDir::new("lyrics-compared");
    let song = dir.join("song.flac");
    let (worker, timer, rx, gathered) = gathering(&dir, &song, (None, true, false));
    worker.set_aligners(&[aligners::default().version(), 27]);
    let wait = Duration::from_secs(10);
    let timed = |answer: Answer| matches!(answer, Answer::Found { timed: Some(_), .. });
    worker.want(vec![song.clone()]);
    // Delivered as found while it is timed, then timed.
    while !timed(rx.recv_timeout(wait).unwrap()) {}
    for _ in 0..2 {
        worker.want(vec![song.clone()]);
        assert!(timed(rx.recv_timeout(wait).unwrap()));
    }
    worker.set_aligners(&[aligners::default().version(), 35]);
    worker.want(vec![song.clone()]);
    assert!(timed(rx.recv_timeout(wait).unwrap()));
    assert_eq!(
        gathered.recv_timeout(wait).unwrap(),
        song,
        "its preparation's"
    );
    assert!(gathered.recv_timeout(Duration::from_millis(300)).is_err());
    assert_eq!(timer.timed.load(Ordering::SeqCst), 1);
}

/// An aligner of the test's: each word a tenth of a second, or none (a
/// timing it does not stand by).
struct Tenths(u32);

impl jodel_lyrics::aligner::Aligner for Tenths {
    fn maker(&self) -> Maker {
        Maker::new("tenths", self.0)
    }

    fn name(&self) -> &str {
        "tenths"
    }

    fn decode(
        &self,
        _: &jodel_lyrics::aligner::Recording,
        text: &Lyrics,
        _: Option<jodel_lyrics::Fit>,
    ) -> Result<Lyrics, String> {
        if self.0 == 0 {
            return Err("nothing it stands by".into());
        }
        let mut timed = text.clone();
        let words = timed.lines.iter_mut().flat_map(|l| &mut l.words);
        for (k, w) in words.enumerate() {
            (w.start, w.end) = (Some(k as f64 / 10.), Some(k as f64 / 10. + 0.1));
        }
        timed.timing.origin = jodel_lyrics::Origin::Aligner(self.maker());
        Ok(timed)
    }
}

/// The aligners compared time a song's text on its voice's evidence as
/// kept: each one's take kept, one that fails passed over (said); none
/// asked again of an aligner whose take stands; none at all without
/// evidence kept.
#[test]
fn comparisons_take_the_kept_evidence() {
    static TAKES: [Tenths; 3] = [Tenths(27), Tenths(35), Tenths(0)];
    let aligners: Vec<&'static dyn jodel_lyrics::aligner::Aligner> =
        TAKES.iter().map(|a| a as _).collect();
    let dir = jodel_testkit::TempDir::new("lyrics-takes");
    let song = dir.join("0123456789abcdef0123456789abcdef");
    let text = Lyrics::parse_text("heard", Source::Lrclib);
    assert_eq!(timing::compare_on(&song, &text, &aligners), Ok(()));
    assert!(versions::standing(&song, &text).is_empty(), "no evidence");
    evidence::save(&song, &super::tracks::tests::capture(), true).unwrap();
    let failed = timing::compare_on(&song, &text, &aligners).unwrap_err();
    assert!(failed.contains("aligner 0"), "{failed}");
    let takes = versions::standing(&song, &text);
    let made: Vec<u32> = takes
        .iter()
        .map(|t| t.timing.origin.aligner().unwrap().version)
        .collect();
    assert_eq!(made, [27, 35]);
    assert_eq!(timing::compare_on(&song, &text, &aligners[..2]), Ok(()));
}

/// Inspect never computes: with nothing kept for the song, the inspector
/// answers at once that it is not prepared (even while Karaoke mode holds
/// the card, never waiting on the GPU), and asks its preparation, which
/// gathers its evidence on the timing thread once the card is free (never
/// for the song sung, never on the inspector's thread); asked again, the
/// inspector reads the tracks kept. Stages of the test's own, so no other
/// test's turns wait meanwhile.
#[test]
fn the_inspector_only_reads_and_asks_preparation_for_what_is_missing() {
    use crate::clock::AppClock;
    use jodel_gpu::memory::Budget;
    let budget = || {
        Some(Budget {
            budget: 1 << 33,
            usage: 0,
        })
    };
    let stages = crate::work::stages::Stages::planned(AppClock::default(), budget);
    let dir = jodel_testkit::TempDir::new("lyrics-inspected");
    let song = dir.join("song.flac");
    // No lyrics: looked up (known by its key), heard, nothing found, and so
    // nothing of its voice gathered by its preparation.
    let (worker, timer, answers, gathered) = gathering(&dir, &song, (Some(stages), false, true));
    let wait = Duration::from_secs(10);
    worker.want(vec![song.clone()]);
    assert_eq!(answers.recv_timeout(wait).unwrap(), Answer::NotFound);
    let inspect = || {
        let (tx, rx) = mpsc::channel();
        worker.inspect(song.clone(), move |tracks| {
            let _ = tx.send(tracks);
        });
        rx.recv_timeout(wait).unwrap()
    };
    let not_prepared = || {
        Err(super::tracks::NoTracks::NotPrepared {
            why: super::tracks::NotPrepared::Evidence(evidence::Standing::Missing),
            gave_up: None,
        })
    };
    let singing = stages.sing();
    assert_eq!(inspect(), not_prepared());
    // Its preparation waits for the card.
    assert!(gathered.recv_timeout(Duration::from_millis(500)).is_err());
    // Inspected again while that gather is in flight: not prepared yet,
    // its preparation asked again.
    assert_eq!(inspect(), not_prepared());
    drop(singing);
    assert_eq!(gathered.recv_timeout(wait).unwrap(), song);
    // Told prepared, so Edit Mode reads them again: by the gather that kept
    // them, and by the one after that finds them kept (gathering nothing).
    let told = Instant::now();
    while timer.prepared.lock().unwrap().len() < 2 {
        assert!(told.elapsed() < wait, "told prepared twice");
        thread::sleep(Duration::from_millis(10));
    }
    assert!(timer.prepared.lock().unwrap().iter().all(|p| *p == song));
    let tracks = inspect().unwrap();
    assert_eq!(
        tracks,
        super::tracks::VocalTracks::of(&super::tracks::tests::capture())
    );
    // Read again: nothing gathered again.
    assert_eq!(inspect().unwrap(), tracks);
    assert!(gathered.recv_timeout(Duration::from_millis(300)).is_err());
    let threads = timer.threads.lock().unwrap().clone();
    assert!(!threads.is_empty());
    assert!(
        threads.iter().all(|t| t != super::worker::INSPECTOR),
        "{threads:?}"
    );
}

/// A song whose evidence was kept incomplete (a pass of the recogniser's
/// failed) is said not prepared, why, and its preparation asked: gathered
/// again there, whole, then read.
#[test]
fn incomplete_evidence_is_not_prepared_and_gathered_again_by_preparation() {
    let dir = jodel_testkit::TempDir::new("lyrics-inspect-incomplete");
    let song = dir.join("song.flac");
    let (worker, _, answers, gathered) = gathering(&dir, &song, (None, false, true));
    let wait = Duration::from_secs(10);
    worker.want(vec![song.clone()]);
    assert_eq!(answers.recv_timeout(wait).unwrap(), Answer::NotFound);
    let folder = Songs::open(dir.join("cache")).folder(&song).unwrap();
    evidence::save(&folder, &super::tracks::tests::capture(), false).unwrap();
    let inspect = || {
        let (tx, rx) = mpsc::channel();
        worker.inspect(song.clone(), move |tracks| {
            let _ = tx.send(tracks);
        });
        rx.recv_timeout(wait).unwrap()
    };
    assert_eq!(
        inspect(),
        Err(super::tracks::NoTracks::NotPrepared {
            why: super::tracks::NotPrepared::Evidence(evidence::Standing::Incomplete),
            gave_up: None,
        })
    );
    assert_eq!(gathered.recv_timeout(wait).unwrap(), song);
    assert_eq!(
        evidence::standing(&folder).unwrap(),
        evidence::Standing::Complete
    );
    assert!(inspect().is_ok());
}
/// A timing's gather waiting (here for the song's stems being written)
/// never holds the song's lock meanwhile: another gather of the same song
/// (its preparation's), with the real timer, reads the evidence kept and
/// answers.
#[test]
fn a_waiting_gather_holds_no_other_gather_of_the_song_up() {
    use crate::store::stems;
    let dir = jodel_testkit::TempDir::new("lyrics-gather-lock");
    let songs = Songs::open(dir.join("cache"));
    let path = dir.join("song.flac");
    durable::write_atomic(&path, b"not audio").unwrap();
    let folder = songs.folder(&path).unwrap();
    let speech = dir.join("speech.safetensors");
    durable::write_atomic(&speech, b"not a model").unwrap();
    let timer = Arc::new(timer::SpeechTimer::new(
        models::Models::new(speech, dir.join("no-asr")),
        Some(songs),
        Default::default(),
    ));
    let mut writing = stems::Keeping::create(
        &stems::writing(&folder),
        &path,
        jodel_playback::stems::RATE,
        "test",
    )
    .unwrap();
    let (started, waiting) = mpsc::channel();
    let timing = {
        let (timer, path) = (Arc::clone(&timer), path.clone());
        thread::spawn(move || {
            started.send(()).unwrap();
            let text = Lyrics::parse_text("hello", Source::Lrclib);
            timer.time(&path, &text, &Text::Found(&Vec::new))
        })
    };
    waiting.recv_timeout(Duration::from_secs(10)).unwrap();
    // Into its wait for the stems (a moment; were it later, it would read
    // the evidence below, and wait for nothing).
    std::thread::sleep(Duration::from_millis(500));
    evidence::save(&folder, &super::tracks::tests::capture(), false).unwrap();
    let (tx, rx) = mpsc::channel();
    let inspector = {
        let (timer, path) = (Arc::clone(&timer), path.clone());
        thread::spawn(move || tx.send(timer.evidence(&path)).unwrap())
    };
    let kept = rx.recv_timeout(Duration::from_secs(10)).unwrap().unwrap();
    assert_eq!(kept.capture, super::tracks::tests::capture());
    inspector.join().unwrap();
    // The stems written: the timing goes on (its speech model no model).
    let silence = vec![0.0f32; 4800];
    let stem = [&silence[..], &silence[..]];
    writing
        .push(jodel_playback::stems::PerStem([stem; 4]))
        .unwrap();
    writing.finish().unwrap();
    assert!(timing.join().unwrap().is_err());
}

/// A song's record by hand, saved or audited, is never timed nor heard
/// again by anything: looked up, got ready, wanted with other aligners
/// chosen, saved again as it is, or with a timing or a hearing queued for
/// it before it was saved, it comes as the user left it (its record's
/// words where they were kept), and the timer never times it. Its
/// evidence is still prepared (that never touches its words).
#[test]
fn a_record_by_hand_is_never_timed_again() {
    use super::edits::{EditsWrite, HandWork};
    use super::timing::Job;
    use super::worker::ToTime;
    use crate::work::Lane;
    use jodel_lyrics::Hand;
    use std::sync::atomic::Ordering;
    for status in [Hand::Saved, Hand::Audited] {
        let dir = jodel_testkit::TempDir::new("lyrics-hand-kept");
        let song = dir.join("song.flac");
        let other = dir.join("other.flac");
        // Other bytes: another song (a song is known by its audio).
        durable::write_atomic(&other, b"other audio").unwrap();
        let (worker, timer, answers, _) = gathering(&dir, &song, (None, true, true));
        let folder = Songs::open(dir.join("cache")).folder(&song).unwrap();
        let mut hand = timed_by(&Lyrics::parse_text("Some words", Source::Lrclib), "aligner");
        hand.lines[0].words[1].pin_to(4.25, 4.75);
        hand.timing.origin = hand.timing.origin.confirmed(status);
        let record = edits::keep(&folder, &hand, None, 1).unwrap();
        let kept = record.lyrics();
        // What was saved is what is kept: every word where it was left.
        let times = |l: &Lyrics| -> Vec<_> { l.words().map(|(_, w)| (w.start, w.end)).collect() };
        assert_eq!(times(&kept), times(&hand), "{status:?}");
        let as_kept = |answer: Answer| match answer {
            Answer::Found { timed: Some(t), .. } => assert_eq!(t, kept, "{status:?}"),
            other => panic!("{status:?}: {other:?}"),
        };
        let wait = Duration::from_secs(10);
        worker.want(vec![song.clone()]);
        as_kept(answers.recv_timeout(wait).unwrap());
        worker.prepare(vec![song.clone()]);
        worker.set_aligners(&[27]);
        worker.want(vec![song.clone()]);
        as_kept(answers.recv_timeout(wait).unwrap());
        // Saved again as it is: kept as it is, never timed.
        let work = HandWork {
            lyrics: kept.clone(),
            labels: None,
            serial: 1,
        };
        worker.edited(song.clone(), EditsWrite::Keep(work));
        as_kept(answers.recv_timeout(wait).unwrap());
        // A timing and a hearing queued for it before it was saved, then
        // another song's timing: that one timed, this one never.
        let text = Lyrics::parse_text("Some words", Source::Lrclib);
        worker.queue().change(|w| {
            let to_time = |path: &Path, job| ToTime {
                path: path.to_owned(),
                job,
                generation: w.generation(path),
            };
            let found = to_time(&song, Job::Found(text.clone()));
            let edited = to_time(
                &song,
                Job::Edited {
                    edits: text.clone(),
                    found: None,
                },
            );
            let marker = to_time(&other, Job::Found(text.clone()));
            w.heard
                .insert(song.clone(), super::worker::Hearing::Coming(0));
            let heard = w.hearing.lane(Lane::Now);
            heard.extend([song.clone(), other.clone()]);
            let now = w.timing.lane(Lane::Now);
            now.extend([found, edited, marker]);
        });
        // The other song timed, then heard: what was queued before it done.
        let begun = Instant::now();
        while timer.heard.load(Ordering::SeqCst) == 0 {
            assert!(begun.elapsed() < wait, "{status:?}: the other song heard");
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            timer.timed.load(Ordering::SeqCst),
            1,
            "{status:?}: only the other"
        );
        assert_eq!(
            timer.heard.load(Ordering::SeqCst),
            1,
            "{status:?}: only the other"
        );
        assert_eq!(
            edits::checked(&folder).unwrap().map(|k| k.lyrics()),
            Some(kept.clone()),
            "{status:?}: the record as kept"
        );
        drop(worker);
    }
}

/// A timing that ends after the song was saved by hand neither keeps nor
/// shows its machine words for the song: no timing cached, no preview told,
/// nothing settled from it; the song comes as saved.
#[test]
fn a_timing_ending_after_a_save_keeps_and_shows_nothing() {
    use super::edits::{EditsWrite, HandWork};
    use jodel_lyrics::Hand;
    let dir = jodel_testkit::TempDir::new("lyrics-save-fence");
    let song = dir.join("song.flac");
    durable::write_atomic(&song, b"not audio").unwrap();
    durable::write_atomic(&song.with_extension("lrc"), b"[00:01.00]Some words\n").unwrap();
    let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let (busy, timing) = mpsc::channel();
    let busy = Mutex::new(busy);
    let previews = Arc::new(Mutex::new(0));
    let shown = Arc::clone(&previews);
    let options = Options {
        songs: Some(Songs::open(dir.join("cache"))),
        timer: Some(Arc::new(Gated(Arc::clone(&gate)))),
        probe: Arc::new(|path: &Path| {
            Some(Track {
                path: path.to_owned(),
                ..Track::default()
            })
        }),
        working: Some(Arc::new(move |_: &Path, on: bool| {
            let _ = busy.lock().unwrap().send(on);
        })),
        told: Some(Arc::new(move |_: &Path, words| {
            if matches!(words, Words::Timed(_)) {
                *shown.lock().unwrap() += 1;
            }
        })),
        ..Options::new(false)
    };
    let (tx, rx) = mpsc::channel();
    let worker = LyricsWorker::new(options, move |_, answer| {
        let _ = tx.send(answer);
    });
    let wait = Duration::from_secs(10);
    worker.want(vec![song.clone()]);
    while !timing.recv_timeout(wait).unwrap() {}
    // Delivered as found meanwhile.
    let found = rx.recv_timeout(wait).unwrap();
    assert!(
        matches!(found, Answer::Found { timed: None, .. }),
        "{found:?}"
    );
    // Saved by hand while it is timed.
    let mut hand = timed_by(&Lyrics::parse_text("Some words", Source::Lrclib), "aligner");
    hand.lines[0].words[0].pin_to(2.5, 3.0);
    hand.timing.origin = hand.timing.origin.confirmed(Hand::Saved);
    let work = HandWork {
        lyrics: hand.clone(),
        labels: None,
        serial: 1,
    };
    worker.edited(song.clone(), EditsWrite::Keep(work));
    let saved = rx.recv_timeout(wait).unwrap();
    let Answer::Found {
        timed: Some(saved), ..
    } = saved
    else {
        panic!("{saved:?}")
    };
    // The timing ends now.
    *gate.0.lock().unwrap() = true;
    gate.1.notify_all();
    assert!(!timing.recv_timeout(wait).unwrap(), "the timing ended");
    thread::sleep(Duration::from_millis(200));
    assert_eq!(
        *previews.lock().unwrap(),
        0,
        "no preview of the machine's words"
    );
    assert!(rx.try_recv().is_err(), "nothing settled from it");
    let folder = Songs::open(dir.join("cache")).folder(&song).unwrap();
    let text = Lyrics::parse_text("Some words", Source::Lrclib);
    assert!(
        store::timing(&folder, &text, false, None)
            .unwrap()
            .is_none(),
        "no timing cached"
    );
    worker.want(vec![song.clone()]);
    let again = rx.recv_timeout(wait).unwrap();
    assert!(matches!(again, Answer::Found { timed: Some(t), .. } if t == saved));
    drop(worker);
}

/// Where preparation gives up on a song's vocal tracks this run (here: its
/// evidence gathered, the tracks not kept), the inspector's ask is told why,
/// and the inspector says so next time without asking again.
#[test]
fn preparation_giving_up_is_told_and_not_asked_again() {
    let dir = jodel_testkit::TempDir::new("lyrics-gave-up");
    let song = dir.join("song.flac");
    let (worker, timer, answers, gathered) = gathering(&dir, &song, (None, false, false));
    let wait = Duration::from_secs(10);
    worker.want(vec![song.clone()]);
    assert_eq!(answers.recv_timeout(wait).unwrap(), Answer::NotFound);
    let inspect = || {
        let (tx, rx) = mpsc::channel();
        worker.inspect(song.clone(), move |tracks| {
            let _ = tx.send(tracks);
        });
        rx.recv_timeout(wait).unwrap()
    };
    let missing = super::tracks::NotPrepared::Evidence(evidence::Standing::Missing);
    let not_prepared = |gave_up: Option<&str>| {
        Err(super::tracks::NoTracks::NotPrepared {
            why: missing.clone(),
            gave_up: gave_up.map(str::to_owned),
        })
    };
    assert_eq!(inspect(), not_prepared(None));
    assert_eq!(gathered.recv_timeout(wait).unwrap(), song);
    let begun = Instant::now();
    while timer.gave_up.lock().unwrap().is_empty() {
        assert!(begun.elapsed() < wait, "told it gave up");
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(*timer.gave_up.lock().unwrap(), ["they were not kept"]);
    assert_eq!(inspect(), not_prepared(Some("they were not kept")));
    assert!(
        gathered.recv_timeout(Duration::from_millis(300)).is_err(),
        "not asked again"
    );
}

/// A hearer that hears only once let go, counting its hearings.
struct GatedHearer(Arc<(Mutex<bool>, std::sync::Condvar)>);

impl WordTimer for GatedHearer {
    fn ready(&self) -> bool {
        true
    }

    fn maker(&self) -> Maker {
        Transcriber.maker()
    }

    fn time(&self, path: &Path, lyrics: &Lyrics, text: &Text) -> Result<Lyrics, String> {
        Transcriber.time(path, lyrics, text)
    }

    fn transcribe(&self, path: &Path) -> Result<(Lyrics, Lyrics), String> {
        let (open, told) = &*self.0;
        let mut open = open.lock().unwrap();
        while !*open {
            open = told.wait(open).unwrap();
        }
        Transcriber.transcribe(path)
    }
}

/// A hearing that ends after the song was saved by hand neither keeps nor
/// shows the words it heard: no text nor timing cached, nothing told found
/// or previewed, nothing settled from it; the song comes as saved.
#[test]
fn a_hearing_ending_after_a_save_keeps_and_shows_nothing() {
    use super::edits::{EditsWrite, HandWork};
    use jodel_lyrics::Hand;
    let dir = jodel_testkit::TempDir::new("lyrics-hear-fence");
    let song = dir.join("song.flac");
    durable::write_atomic(&song, b"not audio").unwrap();
    let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let (busy, hearing) = mpsc::channel();
    let busy = Mutex::new(busy);
    let shown = Arc::new(Mutex::new(Vec::new()));
    let told = Arc::clone(&shown);
    let options = Options {
        songs: Some(Songs::open(dir.join("cache"))),
        timer: Some(Arc::new(GatedHearer(Arc::clone(&gate)))),
        probe: Arc::new(|path: &Path| {
            Some(Track {
                path: path.to_owned(),
                ..Track::default()
            })
        }),
        working: Some(Arc::new(move |_: &Path, on: bool| {
            let _ = busy.lock().unwrap().send(on);
        })),
        told: Some(Arc::new(move |_: &Path, words| {
            if matches!(words, Words::Found(_) | Words::Timed(_)) {
                told.lock().unwrap().push(words);
            }
        })),
        ..Options::new(false)
    };
    let (tx, rx) = mpsc::channel();
    let worker = LyricsWorker::new(options, move |_, answer| {
        let _ = tx.send(answer);
    });
    let wait = Duration::from_secs(10);
    worker.want(vec![song.clone()]);
    while !hearing.recv_timeout(wait).unwrap() {}
    // Saved by hand while it is heard.
    let mut hand = timed_by(&Lyrics::parse_text("Mine", Source::Lrclib), "aligner");
    hand.timing.origin = hand.timing.origin.confirmed(Hand::Saved);
    let work = HandWork {
        lyrics: hand,
        labels: None,
        serial: 1,
    };
    worker.edited(song.clone(), EditsWrite::Keep(work));
    let Answer::Found {
        timed: Some(saved), ..
    } = rx.recv_timeout(wait).unwrap()
    else {
        panic!("the record")
    };
    *gate.0.lock().unwrap() = true;
    gate.1.notify_all();
    assert!(!hearing.recv_timeout(wait).unwrap(), "the hearing ended");
    thread::sleep(Duration::from_millis(200));
    assert!(
        shown.lock().unwrap().is_empty(),
        "nothing told found nor shown"
    );
    assert!(rx.try_recv().is_err(), "nothing settled from it");
    let folder = Songs::open(dir.join("cache")).folder(&song).unwrap();
    assert!(
        matches!(store::text(&folder), Kept::Missing),
        "no text cached"
    );
    worker.want(vec![song.clone()]);
    let again = rx.recv_timeout(wait).unwrap();
    assert!(matches!(again, Answer::Found { timed: Some(t), .. } if t == saved));
    drop(worker);
}
