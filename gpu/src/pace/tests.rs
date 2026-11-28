use super::*;

/// `pieces` on a pace of their own, so that no other test's work (nor
/// the window's ticks) moves it, its clock started a while ago (so that
/// "long ago" is on it).
pub(super) fn alone(pieces: Pieces) -> (&'static Pace, Pieces) {
    let mut pace = Pace::new();
    pace.epoch -= Duration::from_secs(60);
    let pace: &'static Pace = Box::leak(Box::new(pace));
    (pace, Pieces { pace, ..pieces })
}

/// A tick that missed a refresh, `since` after the one before.
fn missed(since: Duration) -> Tick {
    Tick {
        missed: true,
        since,
        ..Tick::default()
    }
}

/// A frame at 60 a second.
const FRAME: Duration = Duration::from_micros(16_667);

/// `at` on `p`'s clock moved back by `d`.
fn back(p: &Pace, at: &AtomicU64, d: Duration) {
    at.store(p.now() - d.as_micros() as u64, Ordering::Relaxed);
}

/// Something moving alone keeps one piece's worth of background work on
/// the GPU at most (two submissions of half a piece, the next made while
/// the last runs), and no rests: the share stays whole, nothing is owed.
#[test]
fn moving_alone_keeps_a_piece_on_the_gpu_and_rests_none() {
    let (p, mut pieces) = alone(Pieces::resting());
    assert!(!p.giving_way(), "nothing moves");
    for _ in 0..100 {
        p.tick(Tick {
            moving: true,
            since: FRAME,
            ..Tick::default()
        });
    }
    assert!(p.giving_way());
    assert_eq!(pieces.target(), 0.5, "half a piece");
    assert!(!pieces.single(), "two in flight");
    assert_eq!((p.duty(), p.piece()), (1.0, 1.0));
    pieces.after(Duration::from_millis(5));
    assert_eq!(pieces.owed, Duration::ZERO, "no rest owed");
    // Work that does not rest never gives way.
    let (_, foreground) = alone(Pieces::foreground());
    let foreground = Pieces {
        pace: p,
        ..foreground
    };
    assert_eq!(foreground.target(), 1.0);
    // Half a second after the last tick of something moving, flat out.
    back(p, &p.moving_at, MOVING + Duration::from_millis(1));
    assert!(!p.giving_way());
}

/// Only missed refreshes while a background submission was on the GPU, or
/// was made or found done within that frame, starve the window:
/// [`STARVING`] of them within a second; none where a submission far
/// longer than its piece was found done within that frame.
#[test]
fn only_refreshes_missed_while_background_work_was_on_the_gpu_starve() {
    let (p, _) = alone(Pieces::resting());
    for _ in 0..10 {
        p.tick(missed(2 * FRAME));
    }
    assert_eq!(
        (p.piece(), p.late.load(Ordering::Relaxed)),
        (1.0, 0),
        "none ran"
    );
    // One found done long before the frame: still none.
    p.made().done(None);
    back(p, &p.worked_at, Duration::from_millis(100));
    for _ in 0..10 {
        p.tick(missed(2 * FRAME));
    }
    assert_eq!(p.piece(), 1.0, "done before the frame");
    // Found done within the frame: counted; fewer than STARVING change
    // nothing.
    p.made().done(None);
    for _ in 1..STARVING {
        p.tick(missed(2 * FRAME));
    }
    assert_eq!(p.piece(), 1.0, "fewer than STARVING");
    // As many more in the next second: still fewer in each.
    back(p, &p.lates_from, Duration::from_secs(2));
    for _ in 1..STARVING {
        p.tick(missed(2 * FRAME));
    }
    assert_eq!(p.piece(), 1.0);
    p.tick(missed(2 * FRAME));
    assert!(p.piece() < 1.0, "starved");
    // On the GPU now, made long ago: counted too.
    let (p, _) = alone(Pieces::resting());
    let _on = p.made();
    back(p, &p.worked_at, Duration::from_secs(1));
    for _ in 0..STARVING {
        p.tick(missed(2 * FRAME));
    }
    assert!(p.piece() < 1.0, "a submission on the GPU");
    // A tick on time, or late by less than a frame, is not missed.
    let (p, _) = alone(Pieces::resting());
    let _on = p.made();
    for _ in 0..10 {
        p.tick(Tick {
            since: FRAME * 5 / 4,
            ..Tick::default()
        });
    }
    assert_eq!(p.piece(), 1.0);
    let report = p.report();
    assert_eq!((report.late, report.starved), (0, 0));
    // Behind a submission far longer than its piece (one dispatch no pace
    // splits): told, but nothing given way for it.
    p.made().done(Some(Duration::from_millis(24)));
    for _ in 0..10 {
        p.tick(missed(2 * FRAME));
    }
    assert_eq!(p.piece(), 1.0, "a dispatch too long to split");
    let report = p.report();
    assert_eq!((report.late, report.starved, report.overlong), (10, 0, 10));
    // Shorter ones found done after it, within the frame: still its.
    p.made().done(Some(PIECE / 2));
    for _ in 0..10 {
        p.tick(missed(2 * FRAME));
    }
    assert_eq!(p.piece(), 1.0, "the long one in the frame");
    // One as long as its piece, the long one frames ago: starved.
    back(p, &p.long_at, Duration::from_secs(1));
    p.made().done(Some(PIECE));
    for _ in 0..STARVING {
        p.tick(missed(2 * FRAME));
    }
    assert!(p.piece() < 1.0);
}

/// Starved, the pieces shrink first, step by step to [`SMALLEST`], before
/// any rest; only then the share falls, to [`FLOOR`]. [`HOLD`] after the
/// last starving, each second of ticks on time gives a step back: the
/// share first, then the pieces. The trace is told the piece's size.
#[test]
fn a_starved_window_shrinks_the_pieces_before_any_rest() {
    let (p, _) = alone(Pieces::resting());
    let _on = p.made();
    let mut pieces = Vec::new();
    for _ in 0..3 {
        p.tick(missed(2 * FRAME));
        p.tick(missed(2 * FRAME));
        pieces.push((p.piece(), p.duty()));
        back(p, &p.lates_from, Duration::from_secs(2));
    }
    let near = |a: f32, b: f32| (a - b).abs() < 1e-6;
    assert!(near(pieces[0].0, STEP) && near(pieces[1].0, STEP * STEP));
    assert!(near(pieces[2].0, SMALLEST), "{pieces:?}");
    assert!(pieces.iter().all(|&(_, d)| d == 1.0), "no rest yet");
    assert!(p.giving_way(), "half pieces while starved");
    let report = p.report();
    assert_eq!(report.piece, PIECE.mul_f32(SMALLEST));
    assert_eq!((report.starved, report.rests), (3, 0));
    // Starved still: the share falls, never under the floor here.
    for _ in 0..10 {
        p.tick(missed(2 * FRAME));
    }
    assert_eq!(p.duty(), FLOOR);
    // Within HOLD of the last starving nothing is given back.
    p.tick(Tick::default());
    assert_eq!(p.duty(), FLOOR);
    // Past it, a step a second: the share first, whole again, then the
    // pieces.
    back(p, &p.starved_at, HOLD + Duration::from_secs(1));
    let mut steps = Vec::new();
    for _ in 0..12 {
        p.climbed_at.store(0, Ordering::Relaxed);
        p.made().done(None);
        p.tick(Tick::default());
        steps.push((p.duty(), p.piece()));
    }
    assert!(near(steps[0].0, FLOOR + BACK), "{steps:?}");
    let whole = steps.iter().position(|&(d, _)| d == 1.0).unwrap();
    assert!(steps[..whole]
        .iter()
        .all(|&(_, piece)| near(piece, SMALLEST)));
    assert_eq!(*steps.last().unwrap(), (1.0, 1.0), "{steps:?}");
    // At most a step a second.
    for _ in 0..10 {
        p.tick(missed(2 * FRAME));
    }
    back(p, &p.starved_at, HOLD + Duration::from_secs(1));
    p.climbed_at.store(0, Ordering::Relaxed);
    let before = p.duty();
    p.made().done(None);
    for _ in 0..5 {
        p.tick(Tick::default());
    }
    assert!(
        near(p.duty(), before + BACK),
        "one step: {before} {}",
        p.duty()
    );
}

/// Where a dropped frame hurts (the window says so), the share goes down
/// to [`LEAST`]; elsewhere it stays at [`FLOOR`], and goes back to it once
/// the window no longer says so. The rest owed keeps to the share, taken
/// once before the next submission.
#[test]
fn only_where_a_dropped_frame_hurts_does_the_share_go_under_half() {
    let (p, mut pieces) = alone(Pieces::resting());
    let _on = p.made();
    let strict = Tick {
        strict: true,
        moving: true,
        ..missed(2 * FRAME)
    };
    for _ in 0..40 {
        p.tick(strict);
    }
    assert_eq!(p.duty(), LEAST);
    // About 0.9 / 0.1 of the work: capped at the longest rest.
    owe(&mut pieces, Duration::from_millis(4), p.duty());
    let started = Instant::now();
    pieces.before();
    let rested = started.elapsed();
    assert!(rested >= Duration::from_millis(30), "{rested:?}");
    let tally = pieces.counts().tally();
    assert_eq!(tally.rests, 1);
    // Taken once.
    let started = Instant::now();
    pieces.before();
    assert!(started.elapsed() < Duration::from_millis(10));
    // No longer strict: the floor again.
    back(p, &p.strict_at, MOVING + Duration::from_millis(1));
    assert_eq!(p.duty(), FLOOR);
    let report = p.report();
    assert_eq!((report.rests, report.duty), (1, FLOOR));
}

/// A submission dropped without being found done (its run ended on an
/// error, or refused before it was waited for) is on the GPU no more:
/// background work is not taken as running for good, nor is a missed
/// refresh blamed on it.
#[test]
fn a_submission_dropped_is_on_the_gpu_no_more() {
    let (p, _) = alone(Pieces::resting());
    let on = p.made();
    back(p, &p.worked_at, BUSY + Duration::from_secs(1));
    assert!(p.working(), "on the GPU");
    drop(on);
    assert!(!p.working());
    for _ in 0..10 {
        p.tick(missed(2 * FRAME));
    }
    assert_eq!(p.report().late, 0, "nothing on the GPU then");
}

/// A job cut has its next background submission refused, and every one
/// after: the cut says so, and the thread's cut before comes back once
/// the job goes. Work that does not rest, a job not asked, and one asked
/// and let off before its next submission ([`Cut::withdraw`]), are never
/// refused; a refusal is final.
#[test]
fn a_cut_job_has_its_next_submission_refused() {
    let (_, mut resting) = alone(Pieces::resting());
    let (_, mut foreground) = alone(Pieces::foreground());
    let cut = Cut::default();
    {
        let _here = cut.here();
        assert_eq!(resting.admit(), Ok(()));
        cut.ask();
        cut.withdraw();
        assert_eq!(resting.admit(), Ok(()), "let off");
        cut.ask();
        assert!(!cut.refused(), "asked, nothing refused yet");
        assert_eq!(foreground.admit(), Ok(()));
        assert_eq!(resting.admit(), Err(INTERRUPTED.to_owned()));
        assert_eq!(resting.admit(), Err(INTERRUPTED.to_owned()));
        assert!(cut.refused() && Cut::refused_here());
        cut.withdraw();
        assert!(cut.refused(), "final");
        // A thread started for the same job takes its cut along.
        let along = Cut::current().unwrap();
        let refused = std::thread::spawn(move || {
            let _here = along.here();
            let (_, mut resting) = alone(Pieces::resting());
            resting.admit().is_err()
        });
        assert!(refused.join().unwrap());
    }
    assert!(!Cut::refused_here(), "the job gone");
    assert_eq!(resting.admit(), Ok(()));
}

/// Background work waits while work that does not rest is under way, and
/// goes on once it ends.
#[test]
fn background_work_waits_for_the_work_that_does_not_rest() {
    let (pace, mut pieces) = alone(Pieces::resting());
    let started = Instant::now();
    pieces.before();
    assert!(
        started.elapsed() < Duration::from_millis(50),
        "nothing to wait for"
    );
    let live = Live::start(pace);
    let ended = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(80));
        drop(live);
    });
    let started = Instant::now();
    pieces.before();
    let waited = started.elapsed();
    ended.join().unwrap();
    assert!(waited >= Duration::from_millis(60), "{waited:?}");
    assert!(waited < LONGEST_WAIT, "{waited:?}");
    let held = pieces.counts().tally().held;
    assert!(held >= Duration::from_millis(60), "{held:?}");
    assert_eq!(pace.live.load(Ordering::Acquire), 0);
}
