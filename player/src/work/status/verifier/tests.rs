use super::*;
use crate::work::status::Domains;
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn ask(path: &std::path::Path, gen: u64, check_fingerprint: bool) -> VerifyAsk {
    VerifyAsk {
        path: path.to_owned(),
        gen,
        domains: Domains::ALL,
        check_fingerprint,
    }
}

#[test]
fn verifier_preempts_background_queue_for_urgent_requests() {
    let dir = jodel_testkit::TempDir::new("status-verifier-preempt");
    let songs = Songs::open(dir.join("songs"));
    let (tx, rx) = mpsc::channel();
    let outbox = Outbox::new(tx, Arc::new(|| {}));
    // Six songs: the background has plenty to chew on while one urgent
    // jumps ahead.
    let mut paths = Vec::new();
    for i in 0..6 {
        let p = dir.join(format!("track-{i}.wav"));
        std::fs::write(&p, format!("audio-bytes-{i}")).unwrap();
        let _ = songs.folder(&p).unwrap();
        paths.push(p);
    }
    let verifier = StatusVerifier::new(songs, outbox, VerifyConfig::default());
    verifier.set_background(paths[0..5].iter().map(|p| ask(p, 1, false)).collect());
    verifier.set_urgent(vec![ask(&paths[5], 7, true)]);
    let mut received = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while received.len() < 6 && Instant::now() < deadline {
        if let Ok(Action::SongVerified(v)) = rx.recv_timeout(Duration::from_millis(200)) {
            received.push(v);
        }
    }
    assert_eq!(received.len(), 6, "all 6 songs verified");
    let urgent_pos = (received.iter())
        .position(|v| v.path == paths[5])
        .expect("urgent song verified");
    assert!(urgent_pos <= 1, "urgent first (came {urgent_pos})");
    assert_eq!(received[urgent_pos].gen, 7);
}

#[test]
fn a_song_whose_file_changed_is_told_so_and_its_old_key_kept() {
    let dir = jodel_testkit::TempDir::new("status-verifier-fp");
    let audio = dir.join("song.wav");
    std::fs::write(&audio, b"original-audio-content").unwrap();
    let songs = Songs::open(dir.join("songs"));
    let old_key = songs.folder(&audio).map(|_| songs.lookup(&audio)).unwrap();
    // Its tags saved again: other bytes.
    std::fs::write(&audio, b"retagged-different-audio-content!").unwrap();
    let verified = verify_one(
        &ask(&audio, 3, true),
        &VerifyConfig::default(),
        &songs,
        &|| false,
    )
    .expect("not preempted");
    assert!(verified.fingerprint_changed);
    assert_eq!(verified.key, None);
    assert_eq!(verified.gen, 3);
    assert_eq!(songs.key(&audio, Check::Known).unwrap(), None);
    assert_eq!(songs.entry(&audio).map(|(k, _)| k), old_key);
}

#[test]
fn a_check_gives_way_between_its_domains() {
    let dir = jodel_testkit::TempDir::new("status-verifier-mid-preempt");
    let audio = dir.join("song.wav");
    std::fs::write(&audio, b"audio-bytes").unwrap();
    let songs = Songs::open(dir.join("songs"));
    let _ = songs.folder(&audio).unwrap();
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let preempt = || calls.fetch_add(1, Ordering::SeqCst) >= 2;
    let cfg = VerifyConfig {
        rhythm_recipe: Some(RhythmRecipe {
            methods: vec![jodel_rhythm::Method::Flux],
            stems: false,
        }),
        lyrics_enabled: true,
        ..VerifyConfig::default()
    };
    assert!(verify_one(&ask(&audio, 1, false), &cfg, &songs, &preempt).is_none());
}

#[test]
fn a_file_not_read_now_is_neither_changed_nor_forgotten() {
    let dir = jodel_testkit::TempDir::new("status-verifier-io");
    let audio = dir.join("song.wav");
    std::fs::write(&audio, b"audio-bytes-for-io-test").unwrap();
    let songs = Songs::open(dir.join("songs"));
    let _ = songs.folder(&audio).unwrap();
    let key = songs.lookup(&audio);
    std::fs::remove_file(&audio).unwrap();
    let verified = verify_one(
        &ask(&audio, 5, true),
        &VerifyConfig::default(),
        &songs,
        &|| false,
    )
    .expect("not preempted");
    assert!(verified.io_error.is_some());
    assert!(!verified.fingerprint_changed);
    assert_eq!(songs.key(&audio, Check::Known).unwrap(), key);
}

/// A piece not read now leaves its domain unknown (asked again later),
/// never owed: nothing is made again for a read that failed.
#[test]
fn a_domain_not_read_now_is_unknown_not_owed() {
    let dir = jodel_testkit::TempDir::new("status-verifier-unread");
    let audio = dir.join("song.wav");
    std::fs::write(&audio, b"audio-bytes-unread").unwrap();
    let songs = Songs::open(dir.join("songs"));
    let folder = songs.folder(&audio).unwrap();
    // Its analysis's manifest held (a folder in its place): not read now.
    let manifest = crate::store::pieces::commit::manifest_path(
        &folder,
        crate::store::pieces::registry::ANALYSIS,
    );
    durable::create_dir_all(&manifest).unwrap();
    let cfg = VerifyConfig {
        rhythm_recipe: Some(RhythmRecipe {
            methods: vec![jodel_rhythm::Method::Flux],
            stems: false,
        }),
        ..VerifyConfig::default()
    };
    let verified = verify_one(&ask(&audio, 1, true), &cfg, &songs, &|| false).unwrap();
    assert_eq!(verified.done(Domain::Rhythm), None);
    assert!(verified.unread.has(Domain::Rhythm));
    assert!(verified.io_error.is_some());
}
