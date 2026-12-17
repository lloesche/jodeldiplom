//! The look-ups: the sources in order, the cache, and LRCLIB over the web.

use super::*;
use crate::store::pieces::registry::LYRICS_TEXT;
use std::time::Instant;

#[test]
fn the_tag_then_the_sidecar_then_the_web() {
    let (dir, file) = place("order");
    let web = Stub::new(|_, _| ok(RECORD));
    let f = finder(&dir, web.clone());
    let mut t = track(&file);
    t.tags = vec![("LYRICS".into(), "From the tag".into())];
    fs::write(dir.join("song.lrc"), "[00:01.00]From the sidecar\n").unwrap();
    let answer = f.lookup(&t, 1000, &no_wait, &|_| {}).0;
    assert_eq!(lines(&answer), ["From the tag"]);
    t.tags.clear();
    let answer = f.lookup(&t, 1000, &no_wait, &|_| {}).0;
    assert_eq!(lines(&answer), ["From the sidecar"]);
    // Its words, the sidecar's time kept only as the scaffold.
    let Answer::Found { lyrics, .. } = &answer else {
        unreachable!()
    };
    assert!(lyrics.lines.iter().all(|l| l.time.is_none()));
    let synced = jodel_lyrics::Synced {
        start: 1.0,
        end: None,
    };
    assert_eq!(lyrics.lines[0].synced, Some(synced));
    assert!(web.asked().is_empty());
    fs::remove_file(dir.join("song.lrc")).unwrap();
    let answer = f.lookup(&t, 1000, &no_wait, &|_| {}).0;
    assert_eq!(lines(&answer), ["Hello there", "General Kenobi"]);
    let Answer::Found { lyrics, timed, .. } = &answer else {
        unreachable!()
    };
    assert_eq!(lyrics.source, Source::Lrclib);
    assert_eq!(*timed, None);
    assert_eq!(
        web.asked(),
        [
            "http://lrclib.test/api/get?artist_name=Band&track_name=Song&album_name=LP&duration=200"
        ]
    );
    // Kept, its words and when LRCLIB synced its lines: asked again, the
    // web is not.
    let key = Songs::open(dir.join("cache")).folder(&file).unwrap();
    let kept_at = key.join("lyrics.lrc");
    let committed = crate::store::pieces::commit::read(&key, LYRICS_TEXT).unwrap();
    let kept = fs::read_to_string(key.join(&committed.unwrap().outputs[0].name)).unwrap();
    assert_eq!(
        crate::store::cache::LYRICS_TEXT
            .body(&kept)
            .map(str::trim_end),
        Some(
            "[re:jodel-lyrics]\n[source:lrclib]\nHello there\n[#:synced 12.00 15.50]\n\
             General Kenobi\n[#:synced 15.50 -]"
        )
    );
    assert_eq!(f.lookup(&t, 2000, &no_wait, &|_| {}).0, answer);
    assert_eq!(web.asked().len(), 1);
    // A text kept by an older player (with the times it came with as its
    // lines' own, or without LRCLIB's synced times; before manifests) is
    // not read but kept until fetched again; so is a timing kept in another
    // version (reading never deletes).
    let older = [
        "[source:lrclib]\n[00:12.00]Hello there\n",
        "jodeldiplom-cache lyrics 2 by jodeldiplom 0.1.0\n[re:jodel-lyrics]\n[source:lrclib]\n\
         Hello there\nGeneral Kenobi\n",
    ];
    for (n, text) in older.into_iter().enumerate() {
        let _ = fs::remove_dir_all(key.join(crate::store::song::PIECES));
        fs::write(&kept_at, text).unwrap();
        fs::write(
            kept_at.with_extension("timed.lrc"),
            "[00:12.00]<00:12.00>Hello\n",
        )
        .unwrap();
        assert_eq!(store::text(&key), Kept::Outdated);
        assert!(kept_at.exists());
        assert_eq!(store::timed(&key), None);
        assert!(kept_at.with_extension("timed.lrc").exists());
        assert_eq!(f.lookup(&t, 3000, &no_wait, &|_| {}).0, answer);
        assert_eq!(web.asked().len(), 2 + n);
        assert!(matches!(store::text(&key), Kept::Current(_)));
    }
}

#[test]
fn a_text_kept_by_an_older_player_waits_for_the_web() {
    // Offline (or the web resting after a failure), it is neither taken
    // for no lyrics nor deleted: the look-up failed, to be tried again.
    let (dir, file) = place("outdated");
    let web = Stub::new(|_, _| ok(RECORD));
    let mut f = finder(&dir, web.clone());
    let key = Songs::open(dir.join("cache")).folder(&file).unwrap();
    let kept_at = key.join("lyrics.lrc");
    fs::create_dir_all(kept_at.parent().unwrap()).unwrap();
    let old = "jodeldiplom-cache lyrics 2 by jodeldiplom 0.1.0\n[source:lrclib]\nHello there\n";
    fs::write(&kept_at, old).unwrap();
    f.online = false;
    assert_eq!(
        f.lookup(&track(&file), 1, &no_wait, &|_| {}).0,
        Answer::Failed(OUTDATED.into())
    );
    assert_eq!(fs::read_to_string(&kept_at).unwrap(), old);
    assert!(web.asked().is_empty());
    // The worker neither hears the song nor keeps anything else for it.
    let heard = Arc::new(Mutex::new(0usize));
    let options = Options {
        songs: Some(Songs::open(dir.join("cache"))),
        online: false,
        http: web.clone(),
        base: "http://lrclib.test".into(),
        probe: Arc::new(|path: &Path| Some(track(path))),
        timer: Some(Arc::new(Counting(Arc::clone(&heard)))),
        working: None,
        done: None,
        written: None,
        audited: None,
        told: None,
        prepared: None,
        shone: None,
        extras_done: None,
        stages: None,
    };
    let (tx, rx) = mpsc::channel();
    let worker = LyricsWorker::new(options, move |path, answer| {
        let _ = tx.send((path, answer));
    });
    worker.want(vec![file.clone()]);
    let (_, answer) = rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(answer, Answer::Failed(OUTDATED.into()));
    drop(worker);
    assert_eq!(*heard.lock().unwrap(), 0);
    assert_eq!(fs::read_to_string(&kept_at).unwrap(), old);
    // Online, it is fetched again and kept in this version.
    f.online = true;
    assert_eq!(
        lines(&f.lookup(&track(&file), 2, &no_wait, &|_| {}).0),
        ["Hello there", "General Kenobi"]
    );
    assert!(matches!(store::text(&key), Kept::Current(_)));
}

/// A timer that counts how often it is asked to hear a song.
struct Counting(Arc<Mutex<usize>>);

impl WordTimer for Counting {
    fn ready(&self) -> bool {
        true
    }

    fn maker(&self) -> Maker {
        Maker::new("counting", 1)
    }

    fn time(&self, _: &Path, lyrics: &Lyrics, _: &Text) -> Result<Lyrics, String> {
        Ok(timed_by(lyrics, "counting"))
    }

    fn transcribe(&self, _: &Path) -> Result<(Lyrics, Lyrics), String> {
        *self.0.lock().unwrap() += 1;
        Err(TOO_LITTLE_HEARD.into())
    }
}

#[test]
fn lrclib_is_asked_once_a_second_at_most() {
    let (dir, file) = place("spacing");
    let web = Stub::new(|_, _| ok(RECORD));
    // No cache: nothing written between the requests, so the time from
    // one to the next is the look-ups' own.
    let f = Finder {
        songs: None,
        ..finder(&dir, web.clone())
    };
    // Other finders on the same LRCLIB (as the worker's two threads).
    let (g, h) = (f.clone(), f.clone());
    // Each wait asked for, and when.
    let waits = Mutex::new(Vec::new());
    let wait = |d| {
        waits.lock().unwrap().push((d, Instant::now()));
        true
    };
    let first = Instant::now();
    assert_eq!(
        lines(&f.lookup(&track(&file), 1, &wait, &|_| {}).0).len(),
        2
    );
    assert!(
        waits.lock().unwrap().is_empty(),
        "the first is asked at once"
    );
    assert_eq!(
        lines(&g.lookup(&track(&file), 1, &wait, &|_| {}).0).len(),
        2
    );
    // The second waits what is left of a second from the first: no more,
    // and no less than a second less the time since before the first.
    let waited = waits.lock().unwrap().clone();
    let [(d, at)] = waited[..] else {
        panic!("{waited:?}");
    };
    assert!(d <= SPACING && d + (at - first) >= SPACING, "{waited:?}");
    // Stopped while waiting (its turn a second after the second's, still
    // ahead): nothing asked.
    assert_eq!(
        h.lookup(&track(&file), 1, &|_| false, &|_| {}).0,
        Answer::Failed("stopped".into())
    );
    assert_eq!(web.asked().len(), 2);
}

#[test]
fn a_search_follows_when_get_finds_nothing() {
    let (dir, file) = place("search");
    let web = Stub::new(|url, _| {
        if url.contains("/api/get") {
            status(404)
        } else {
            ok(&format!(
                "[{{\"id\":1,\"trackName\":\"Other\",\"artistName\":\"Band\",\"duration\":200,\
                 \"plainLyrics\":\"No\"}},{}]",
                RECORD
            ))
        }
    });
    let f = finder(&dir, web.clone());
    let answer = f.lookup(&track(&file), 1000, &no_wait, &|_| {}).0;
    assert_eq!(lines(&answer), ["Hello there", "General Kenobi"]);
    let asked = web.asked();
    assert_eq!(asked.len(), 2);
    assert_eq!(
        asked[1],
        "http://lrclib.test/api/search?track_name=Song&artist_name=Band"
    );
}

#[test]
fn nothing_found_is_believed_for_thirty_days() {
    let (dir, file) = place("none");
    let web = Stub::new(|url, _| {
        if url.contains("/api/get") {
            ok(
                r#"{"id":3,"trackName":"Song","artistName":"Band","instrumental":true,
                "plainLyrics":null,"syncedLyrics":null}"#,
            )
        } else {
            ok("[]")
        }
    });
    let f = finder(&dir, web.clone());
    let t = track(&file);
    let day = 24 * 60 * 60;
    assert_eq!(
        f.lookup(&t, 1000, &no_wait, &|_| {}).0,
        Answer::Instrumental
    );
    assert_eq!(
        f.lookup(&t, 1000 + 29 * day, &no_wait, &|_| {}).0,
        Answer::Instrumental
    );
    assert_eq!(web.asked().len(), 1);
    assert_eq!(
        f.lookup(&t, 1000 + 30 * day, &no_wait, &|_| {}).0,
        Answer::Instrumental
    );
    assert_eq!(web.asked().len(), 2);
    // Not found at all: the same.
    let (dir2, file2) = place("none2");
    let empty = Stub::new(|url, _| {
        if url.contains("/api/get") {
            status(404)
        } else {
            ok("[]")
        }
    });
    let f = finder(&dir2, empty.clone());
    assert_eq!(
        f.lookup(&track(&file2), 5, &no_wait, &|_| {}).0,
        Answer::NotFound
    );
    assert_eq!(
        f.lookup(&track(&file2), 6, &no_wait, &|_| {}).0,
        Answer::NotFound
    );
    assert_eq!(empty.asked().len(), 2, "get and search, once");
}

#[test]
fn a_busy_service_is_waited_out() {
    let (dir, file) = place("busy");
    let web = Stub::new(|_, n| match n {
        0 => Ok(Response {
            status: 429,
            body: String::new(),
            retry_after: Some(Duration::from_secs(3)),
        }),
        1 => status(429),
        _ => ok(RECORD),
    });
    let waits = Mutex::new(Vec::new());
    let wait = |d| {
        waits.lock().unwrap().push(d);
        true
    };
    let f = finder(&dir, web.clone());
    let answer = f.lookup(&track(&file), 1000, &wait, &|_| {}).0;
    assert_eq!(lines(&answer).len(), 2);
    // The busy answers waited out, each try after them in its slot (a
    // second after the last; the waits here pass no time).
    let waited = waits.lock().unwrap().clone();
    assert_eq!(waited.len(), 4, "{waited:?}");
    assert_eq!((waited[0], waited[2]), (Duration::from_secs(3), BUSY_WAIT));
    assert!(
        waited[1] <= SPACING && waited[3] <= 2 * SPACING,
        "{waited:?}"
    );
    // Too long a wait, or stopped: failed, nothing recorded.
    let (dir2, file2) = place("busy2");
    let web = Stub::new(|_, _| {
        Ok(Response {
            status: 429,
            body: String::new(),
            retry_after: Some(LONGEST_WAIT + Duration::from_secs(1)),
        })
    });
    let f = finder(&dir2, web.clone());
    assert!(matches!(
        f.lookup(&track(&file2), 1, &no_wait, &|_| {}).0,
        Answer::Failed(_)
    ));
    let web = Stub::new(|_, _| status(429));
    let f = finder(&dir2, web.clone());
    assert_eq!(
        f.lookup(&track(&file2), 1, &|_| false, &|_| {}).0,
        Answer::Failed("stopped".into())
    );
    assert_eq!(web.asked().len(), 1);
    let web = Stub::new(|_, _| Err("no network".into()));
    let f = finder(&dir2, web.clone());
    assert_eq!(
        f.lookup(&track(&file2), 1, &no_wait, &|_| {}),
        (Answer::Failed("no network".into()), false, Some(false))
    );
    assert!(crate::store::song::folders(&dir2.join("cache")).is_empty());
}

#[test]
fn offline_or_nameless_tracks_never_reach_the_web() {
    let (dir, file) = place("offline");
    let web = Stub::new(|_, _| ok(RECORD));
    let mut f = finder(&dir, web.clone());
    f.online = false;
    assert_eq!(
        f.lookup(&track(&file), 1, &no_wait, &|_| {}).0,
        Answer::NotFound
    );
    assert_eq!(
        f.lookup(&track(&dir.join("missing.mp3")), 1, &no_wait, &|_| {}),
        (Answer::NotFound, false, None)
    );
    f.online = true;
    let nameless = Track {
        title: None,
        ..track(&file)
    };
    assert_eq!(
        f.lookup(&nameless, 1, &no_wait, &|_| {}).0,
        Answer::NotFound
    );
    assert!(web.asked().is_empty());
    let recorded = crate::store::song::folders(&dir.join("cache"));
    assert!(recorded.is_empty(), "nothing recorded");
}

#[test]
fn queue_rescans_tell_the_audit_as_read_and_nothing_where_it_cannot_be() {
    let (dir, path) = place("queue-rescan");
    let songs = Songs::open(dir.join("cache"));
    let folder = songs.folder(&path).unwrap();
    let mut lyrics = timed_by(
        &Lyrics::parse_text("One two three", Source::Lrclib),
        "automatic",
    );
    lyrics.timing.origin = lyrics.timing.origin.confirmed(jodel_lyrics::Hand::Audited);
    edits::keep(&folder, &lyrics, None, 1).unwrap();
    let (tx, rx) = mpsc::channel();
    let done = tx.clone();
    let worker = LyricsWorker::new(
        Options {
            songs: Some(songs),
            online: false,
            http: Arc::new(Web::new()),
            base: String::new(),
            probe: Arc::new(|p| Some(track(p))),
            timer: None,
            working: None,
            done: Some(Arc::new(move |_, _| {
                let _ = done.send(None);
            })),
            written: None,
            audited: Some(Arc::new(move |_, saved| {
                let _ = tx.send(Some(saved));
            })),
            told: None,
            prepared: None,
            shone: None,
            extras_done: None,
            stages: None,
        },
        |_, _| {},
    );
    let scan = || {
        worker.prepare(vec![path.clone()]);
        std::iter::from_fn(|| rx.recv_timeout(Duration::from_secs(5)).unwrap()).collect::<Vec<_>>()
    };
    assert_eq!(scan(), [true]);
    assert_eq!(scan(), [true]);
    durable::write_atomic(&folder.join(crate::store::song::LYRIC_EDITS), b"broken").unwrap();
    assert!(scan().is_empty());
    edits::forget(&folder, 1).unwrap();
    assert_eq!(scan(), [false]);
}

#[test]
fn audit_badge_follows_successful_writes_even_when_the_audio_probe_fails() {
    let (dir, path) = place("queue-audit");
    let songs = Songs::open(dir.join("cache"));
    let folder = songs.folder(&path).unwrap();
    let (tx, rx) = mpsc::channel();
    let worker = LyricsWorker::new(
        Options {
            songs: Some(songs),
            online: false,
            http: Arc::new(Web::new()),
            base: String::new(),
            probe: Arc::new(|_| None),
            timer: None,
            working: None,
            done: None,
            written: None,
            audited: Some(Arc::new(move |_, saved| {
                let _ = tx.send(saved);
            })),
            told: None,
            prepared: None,
            shone: None,
            extras_done: None,
            stages: None,
        },
        |_, _| {},
    );
    let mut lyrics = timed_by(
        &Lyrics::parse_text("One two three", Source::Lrclib),
        "automatic",
    );
    lyrics.timing.origin = lyrics.timing.origin.confirmed(jodel_lyrics::Hand::Audited);
    let detected = std::sync::Arc::new(lyrics.clone());
    worker.edited(path.clone(), edits::EditsWrite::Keep(lyrics.into()));
    assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap());
    assert!(edits::checked(&folder).unwrap().unwrap().is_audited());
    let forget = edits::EditsWrite::Forget {
        serial: 1,
        detected: Some(detected),
    };
    worker.edited(path, forget);
    assert!(!rx.recv_timeout(Duration::from_secs(5)).unwrap());
    assert!(edits::checked(&folder).unwrap().is_none());
}

#[test]
fn hand_timed_words_survive_reload_with_a_different_timer_and_no_cache() {
    let (dir, file) = place("hand-timed");
    let mut f = finder(&dir, Stub::new(|_, _| panic!("no lookup for an audit")));
    f.timer = Some(Arc::new(Marker));
    let folder = Songs::open(dir.join("cache")).folder(&file).unwrap();
    let mut l = timed_by(
        &Lyrics::parse_text("one two three", Source::Lrclib),
        "older",
    );
    l.lines[0].words[0].pin_to(0.7, 1.3);
    l.lines[0].words[1].start = Some(2.123456789012345);
    l.lines[0].words[1].letters = vec![0., 0.22, 0.41];
    l.lines[0].words[1].edit.pitch = Some((6000., 6200.));
    l.lines[0].words[2].clear_times();
    l.lines[0].words[2].omitted = true;
    // Saved: work in progress keeps a word the aligner lost, untimed.
    l.timing.origin = l.timing.origin.confirmed(jodel_lyrics::Hand::Saved);
    edits::keep(&folder, &l, None, 1).unwrap();
    let (answer, edited, audited) = f.lookup(&track(&file), 1, &no_wait, &|_| {});
    assert!(edited);
    assert_eq!(audited, Some(false));
    let Answer::Found {
        timed: Some(kept), ..
    } = answer
    else {
        panic!("audit went back to timing")
    };
    assert_eq!(kept.confirmed(), l.confirmed());
    assert_eq!(kept.timing.origin, l.timing.origin);
}
#[test]
fn our_word_times_come_with_the_text_they_were_made_from() {
    let (dir, file) = place("timed");
    let f = finder(&dir, Stub::new(|_, _| status(404)));
    let key = Songs::open(dir.join("cache")).folder(&file).unwrap();
    fs::write(dir.join("song.lrc"), "[00:01.00]Hi there\n").unwrap();
    let Answer::Found { lyrics, timed, .. } = f.lookup(&track(&file), 1, &no_wait, &|_| {}).0
    else {
        panic!("no sidecar");
    };
    assert_eq!(timed, None);
    let mut ours = timed_by(&lyrics, "test");
    store::store_timed(&key, &lyrics, &ours).unwrap();
    let Answer::Found { timed, .. } = f.lookup(&track(&file), 1, &no_wait, &|_| {}).0 else {
        panic!("no sidecar");
    };
    let timed = timed.unwrap();
    assert_eq!(timed.timing, ours.timing);
    assert_eq!(timed.lines[0].words[1].start, ours.lines[0].words[1].start);
    // Made from another source's text: not given.
    ours.source = Source::Lrclib;
    let mut other = lyrics.clone();
    other.source = Source::Lrclib;
    store::store_timed(&key, &other, &ours).unwrap();
    let Answer::Found { timed, .. } = f.lookup(&track(&file), 1, &no_wait, &|_| {}).0 else {
        panic!("no sidecar");
    };
    assert_eq!(timed, None);
}

/// Serves one request a connection on a local port with `answers`, in
/// order, and hands back each request's head.
fn serve(answers: Vec<String>) -> (String, mpsc::Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        for answer in answers {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut head = String::new();
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                head.push_str(&line);
            }
            let _ = tx.send(head);
            let _ = stream.write_all(answer.as_bytes());
            let _ = stream.flush();
        }
    });
    (base, rx)
}

fn http_answer(status: &str, headers: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

#[test]
fn the_web_client_against_a_local_server() {
    let body = RECORD.replace('\n', " ");
    let (base, heads) = serve(vec![
        http_answer("429 Too Many Requests", "Retry-After: 0\r\n", ""),
        http_answer("200 OK", "Content-Type: application/json\r\n", &body),
    ]);
    let web = Arc::new(Web::with(false));
    let first = web.get(&format!("{base}/x")).unwrap();
    assert_eq!(first.status, 429);
    assert_eq!(first.retry_after, Some(Duration::ZERO));
    let head = heads.recv().unwrap().to_ascii_lowercase();
    assert!(head.starts_with("get /x http/1.1\r\n"), "{head}");
    assert!(head.contains(&format!(
        "user-agent: {}\r\n",
        USER_AGENT.to_ascii_lowercase()
    )));
    // LRCLIB through it: the busy answer waited out, then the record.
    let (base, heads) = serve(vec![
        http_answer("429 Too Many Requests", "Retry-After: 0\r\n", ""),
        http_answer("200 OK", "", &body),
    ]);
    let lrclib = Lrclib::new(web, base);
    let (_dir, file) = place("web");
    let found = lrclib.find(&track(&file)).unwrap();
    let Found::Lyrics(lyrics) = found else {
        panic!("no lyrics");
    };
    // Its plain text, no times.
    assert_eq!(lyrics.lines[0].text(), "Hello there");
    assert!(lyrics.lines.iter().all(|l| l.time.is_none()));
    let asked: Vec<String> = heads.iter().take(2).collect();
    assert!(asked
        .iter()
        .all(|h| h.starts_with("GET /api/get?artist_name=Band&")));
}

#[test]
fn the_worker_answers_in_the_order_asked() {
    let (dir, file) = place("worker");
    let other = dir.join("other.flac");
    fs::write(&other, b"also not audio").unwrap();
    fs::write(dir.join("other.lrc"), "Beside it\n").unwrap();
    let web = Stub::new(|_, _| ok(RECORD));
    let probe = |path: &Path| {
        (path.extension().is_some_and(|e| e == "flac")).then(|| Track {
            path: path.to_owned(),
            title: Some("Song".into()),
            artist: Some("Band".into()),
            ..Track::default()
        })
    };
    let options = Options {
        songs: Some(Songs::open(dir.join("cache"))),
        online: true,
        http: web.clone(),
        base: "http://lrclib.test".into(),
        probe: Arc::new(probe),
        timer: None,
        working: None,
        done: None,
        written: None,
        audited: None,
        told: None,
        prepared: None,
        shone: None,
        extras_done: None,
        stages: None,
    };
    let (tx, rx) = mpsc::channel();
    let worker = LyricsWorker::new(options, move |path, answer| {
        let _ = tx.send((path, answer));
    });
    worker.want(vec![file.clone(), other.clone(), dir.join("cover.jpg")]);
    let wait = Duration::from_secs(10);
    let (path, answer) = rx.recv_timeout(wait).unwrap();
    assert_eq!(path, file);
    assert_eq!(lines(&answer), ["Hello there", "General Kenobi"]);
    let (path, answer) = rx.recv_timeout(wait).unwrap();
    assert_eq!(path, other);
    assert_eq!(lines(&answer), ["Beside it"]);
    let (_, answer) = rx.recv_timeout(wait).unwrap();
    assert!(matches!(answer, Answer::Failed(_)));
    // Offline: what is kept still comes, the web is not asked.
    worker.set_online(false);
    let third = dir.join("third.flac");
    fs::write(&third, b"x").unwrap();
    worker.want(vec![third, file.clone()]);
    assert_eq!(rx.recv_timeout(wait).unwrap().1, Answer::NotFound);
    assert_eq!(lines(&rx.recv_timeout(wait).unwrap().1).len(), 2);
    assert_eq!(web.asked().len(), 1);
    drop(worker);
}

#[test]
fn the_user_agent_names_the_player_only() {
    assert_eq!(
        USER_AGENT,
        format!("jodeldiplom/{}", env!("CARGO_PKG_VERSION"))
    );
    assert_eq!(retry_after(" 120 "), Some(Duration::from_secs(120)));
    assert_eq!(retry_after("Wed, 21 Oct 2015 07:28:00 GMT"), None);
}
