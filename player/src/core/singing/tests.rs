//! The singing's tests: notes under their letters, the scoring and the
//! key shift.

use std::path::Path;

use super::*;
use crate::tiers::Tier;

/// A melody sure at `cents` over the frames `runs` give.
fn melody(frames: usize, runs: &[(usize, usize, u16)]) -> Melody {
    let mut m = Melody {
        cents: vec![0; frames],
        sure: vec![0; frames],
    };
    for &(a, b, c) in runs {
        for i in a..b {
            m.cents[i] = c;
            m.sure[i] = 255;
        }
    }
    m
}

fn word(text: &str, s: f64, e: f64) -> jodel_lyrics::Word {
    jodel_lyrics::Word {
        start: Some(s),
        end: Some(e),
        confidence: 0.9,
        ..jodel_lyrics::Word::new(text)
    }
}

fn line(words: Vec<jodel_lyrics::Word>) -> jodel_lyrics::Line {
    jodel_lyrics::Line {
        words,
        ..jodel_lyrics::Line::default()
    }
}

#[test]
fn a_line_s_notes_go_under_their_letters_as_high_as_they_are_sung() {
    // "go" on C4; "up" (its "p" from 0.4 to 0.75 s) on C4, then a
    // fifth up, then an octave and a third up (not folded back by an
    // octave: the highest, at the top).
    let m = melody(
        200,
        &[
            (0, 20, 6000),
            (30, 45, 6000),
            (45, 60, 6700),
            (60, 75, 7600),
        ],
    );
    let mut up = word("up", 0.3, 0.75);
    up.letters = vec![0.0, 0.1];
    let mut go = word("go", 0.0, 0.2);
    go.letters = vec![0.0, 0.1];
    let l = line(vec![go, up]);
    let notes = notes_of(&l, &m);
    let r = |x: f32| (x * 100.0).round() / 100.0;
    let got: Vec<(f32, f32, f32)> = notes
        .notes
        .iter()
        .map(|n| (r(n.from), r(n.to), r(n.height)))
        .collect();
    // The middle is C4 (half the singing); spread over 4 semitones
    // each way at least (here 7: the fifth at the top), the note past an
    // octave left out of the spread and pinned to the top too.
    assert_eq!(
        got,
        [
            (0.0, 2.0, 0.0),
            (3.0, 4.14, 0.0),
            (4.14, 4.57, 1.0),
            (4.57, 5.0, 1.0)
        ]
    );
    // Over the words' whole time, the pitch as sung.
    assert_eq!((notes.notes[1].start, notes.notes[3].end), (0.3, 0.75));
    assert_eq!(notes.notes[3].cents, 7600.0);
    // A backing word gets none: here that leaves the lead's one note, kept.
    let mut backing = l.clone();
    backing.words[1].backing = true;
    let lead = notes_of(&backing, &m);
    assert_eq!(lead.notes.len(), 1);
    assert_eq!((lead.notes[0].word, lead.notes[0].height), (0, 0.0));
    // A line no note is heard on gets none.
    let mut none = l.clone();
    for w in &mut none.words {
        w.backing = true;
    }
    assert!(notes_of(&none, &m).notes.is_empty());
}

/// A word whose pitch was set by hand is sung on it, not on the melody:
/// one note where its start and end are the same, else a slide (its first
/// half on the first, its second on the second) under all of its letters
/// and its time; judged, never any-pitch; the other words as the melody
/// has them. Moved into another key, the hand's pitch moves with the song.
#[test]
fn a_word_s_pitch_set_by_hand_is_its_notes() {
    let m = melody(200, &[(0, 20, 6000), (30, 70, 6000)]);
    let mut hand = word("up", 0.3, 0.7);
    hand.edit.pitch = Some((6700.0, 6700.0));
    let l = line(vec![word("go", 0.0, 0.2), hand.clone()]);
    let notes = notes_of(&l, &m);
    let up: Vec<&Note> = notes.notes.iter().filter(|n| n.word == 1).collect();
    assert_eq!(up.len(), 1);
    let n = up[0];
    assert_eq!(
        (n.cents, n.start, n.end, n.from, n.to),
        (6700.0, 0.3, 0.7, 3.0, 5.0)
    );
    assert!(!n.any_pitch);
    assert_eq!(notes.notes[0].cents, 6000.0, "the melody's word as it was");
    // A slide: down from G4 to E4.
    hand.edit.pitch = Some((6700.0, 6400.0));
    let l = line(vec![word("go", 0.0, 0.2), hand]);
    let notes = notes_of(&l, &m);
    let up: Vec<(f64, f64, f64)> = (notes.notes.iter())
        .filter(|n| n.word == 1)
        .map(|n| (n.cents, n.start, n.end))
        .collect();
    assert_eq!(up, [(6700.0, 0.3, 0.5), (6400.0, 0.5, 0.7)]);
    // Without a melody over it at all (a word the melody is not sure of),
    // the hand's pitch all the same.
    let silent = melody(200, &[(0, 20, 6000)]);
    let notes = notes_of(&l, &silent);
    assert!(notes
        .notes
        .iter()
        .filter(|n| n.word == 1)
        .all(|n| !n.any_pitch));
    // The song heard two semitones up: the slide too.
    let lyrics = std::sync::Arc::new(jodel_lyrics::Lyrics {
        lines: vec![l],
        source: jodel_lyrics::Source::Lrclib,
        timing: jodel_lyrics::Timing::default(),
    });
    let mut all = Notes::new(&lyrics, &m);
    all.set_key(2);
    let up: Vec<f64> = (all.lines[0].notes.iter())
        .filter(|n| n.word == 1)
        .map(|n| n.cents)
        .collect();
    assert_eq!(up, [6900.0, 6600.0]);
}

/// A line of one word held on one note (a song's closing "Me") gets its
/// note: one heard is enough.
#[test]
fn a_line_of_one_word_on_one_note_gets_it() {
    let m = melody(400, &[(0, 300, 6400)]);
    let mut me = word("Me", 0.0, 3.0);
    me.letters = vec![0.0, 2.0];
    let notes = notes_of(&line(vec![me]), &m);
    assert_eq!(notes.notes.len(), 1);
    let n = notes.notes[0];
    assert_eq!(
        (n.from, n.to, n.start, n.end, n.height),
        (0.0, 2.0, 0.0, 3.0, 0.0)
    );
}

#[test]
fn a_note_far_below_its_neighbours_stays_below_them() {
    // "when" on A3, "I" an octave and a fourth below, "knew" and "should"
    // a tone and a third up: "I" lowest, never folded up over the others.
    let m = melody(
        400,
        &[
            (0, 50, 5700),
            (100, 150, 4000),
            (200, 250, 5900),
            (300, 350, 6100),
        ],
    );
    let l = line(vec![
        word("when", 0.0, 0.5),
        word("I", 1.0, 1.5),
        word("knew", 2.0, 2.5),
        word("should", 3.0, 3.5),
    ]);
    let notes = notes_of(&l, &m);
    let h: Vec<f32> = (0..4).map(|k| notes.word_height(k..k + 1)).collect();
    assert!(
        h[1] < h[0] && h[1] < h[2],
        "\"I\" below its neighbours: {h:?}"
    );
    assert_eq!(h[1], -1.0, "at the bottom edge");
    // The rest keep their own spread (4 semitones each way from A3), not
    // squeezed by "I".
    assert_eq!([h[0], h[2], h[3]], [0.0, 0.5, 1.0]);
    // The heights in the order of the pitches.
    let mut by_pitch: Vec<usize> = (0..4).collect();
    by_pitch.sort_by(|&a, &b| notes.notes[a].cents.total_cmp(&notes.notes[b].cents));
    let mut by_height: Vec<usize> = (0..4).collect();
    by_height.sort_by(|&a, &b| h[a].total_cmp(&h[b]));
    assert_eq!(by_pitch, by_height);
    assert_eq!(by_height, [1, 0, 2, 3]);
}

/// A word with no pitch of its own the melody is sure of gets one flat
/// any-pitch note under all of it, at the line's middle (not between its
/// neighbours); the pitched words keep their own.
#[test]
fn a_word_without_a_pitch_gets_one_at_the_line_s_middle() {
    // "low" on F3, "mid" with no pitch at all, "high" a fifth up on C4.
    let m = melody(300, &[(0, 50, 5300), (200, 250, 6000)]);
    let l = line(vec![
        word("low", 0.0, 0.5),
        word("mid", 1.0, 1.5),
        word("high", 2.0, 2.5),
    ]);
    let notes = notes_of(&l, &m);
    let got: Vec<(f32, f32, f32, f64, f64, f64, bool)> = (notes.notes.iter())
        .map(|n| {
            let h = (n.height * 100.0).round() / 100.0;
            (n.from, n.to, h, n.start, n.end, n.cents, n.any_pitch)
        })
        .collect();
    // The middle the lower (half the singing), spread over 7 semitones:
    // "mid" at it, under the whole word and its time.
    assert_eq!(notes.mid, 5300.0);
    assert_eq!(
        got,
        [
            (0.0, 3.0, 0.0, 0.0, 0.5, 5300.0, false),
            (4.0, 7.0, 0.0, 1.0, 1.5, 5300.0, true),
            (8.0, 12.0, 1.0, 2.0, 2.5, 6000.0, false)
        ]
    );
    // A line with no pitch heard at all: its words at the melody's middle
    // over it, else anywhere in the song, else middle C.
    let over = melody(300, &[(0, 300, 5500)]);
    let deaf = |m: &Melody| {
        let n = notes_of(&l, m);
        assert!(n.notes.len() == 3 && n.notes.iter().all(|n| n.any_pitch));
        n.notes[0].cents
    };
    let mut quiet = over.clone();
    quiet.sure.fill(0);
    assert_eq!(deaf(&quiet), 6000.0);
    let later = melody(900, &[(600, 700, 5200)]);
    assert_eq!(deaf(&later), 5200.0);
}

#[test]
fn sung_lines_of_matches_notes_new_spans_exactly() {
    let mut lyrics = jodel_lyrics::Lyrics::parse_text("", jodel_lyrics::Source::Unknown);
    let mut backing = word("ooh", 0.5, 0.9);
    backing.backing = true;
    let mut not_sung = word("hey", 3.0, 3.4);
    not_sung.edit.not_sung = true;
    let mut omitted = word("skip", 4.0, 4.4);
    omitted.omitted = true;
    lyrics.lines.push(line(vec![
        backing.clone(),
        word("one", 1.0, 1.5),
        word("two", 1.6, 2.2),
        not_sung.clone(),
    ]));
    // Line with no lead words should be excluded.
    lyrics.lines.push(line(vec![backing, omitted, not_sung]));
    // Line with manual pitch and silent melody should still match.
    let mut pitched = word("high", 5.0, 5.8);
    pitched.edit.pitch = Some((6000.0, 6200.0));
    lyrics
        .lines
        .push(line(vec![pitched, word("end", 6.0, 6.7)]));

    for m in [melody(800, &[(100, 220, 6000)]), melody(800, &[])] {
        let notes = Notes::new(&lyrics, &m);
        let from_notes: Vec<(f64, f64)> = notes
            .lines
            .iter()
            .filter_map(|l| Some((l.notes.first()?.start, l.notes.last()?.end)))
            .collect();
        assert_eq!(sung_lines_of(&lyrics), from_notes);
    }
}

#[test]
fn consonants_draw_but_do_not_count_as_missed_pitch() {
    let (lyrics, _) = song();
    let m = Arc::new(melody(500, &[(15, 48, 6000), (60, 85, 6100)]));
    let mut singing = Singing::default();
    singing.prepare(Path::new("a"), &lyrics, &crate::core::singing::melodic(&m));
    assert!(singing.note_at(0.06).is_some());
    assert!(singing.pitched_at(0.06).is_none());
    assert!(singing.pitched_at(0.52).is_none());
    singing.hear_voiced(0.06, None, false);
    singing.hear_voiced(0.3, None, false);
    singing.hear_voiced(0.48, Some(6000.), true);
    assert!(singing.pitched_at(0.48).is_none());
    assert_eq!(singing.heard_on(0, 0.48, 0.48).count(), 1);
    singing.hear_voiced(0.52, None, false);
    assert_eq!(singing.noted(0, 0), 1);
}

/// "la la la la" with no pitch heard under the second word.
fn any_pitch_song() -> (Arc<jodel_lyrics::Lyrics>, Arc<Melody>) {
    let (lyrics, _) = song();
    let m = melody(500, &[(0, 100, 6000), (200, 300, 6700), (300, 400, 6000)]);
    (lyrics, Arc::new(m))
}

/// `singing` hears each frame from 0 to 4.5 s: its pitch (none for none)
/// and whether any sound of the voice is there.
fn sing_voiced(singing: &mut Singing, heard: impl Fn(f64) -> (Option<f32>, bool)) {
    for i in 0..450 {
        let t = f64::from(i) / 100.0;
        let (cents, voiced) = heard(t);
        singing.hear_voiced(t, cents, voiced);
    }
}

/// On an any-pitch note any sound hits: a pitch far off it, a voice with
/// no pitch at all; silence misses it. It is scored as any word, and the
/// pitched words around it as before.
#[test]
fn an_any_pitch_note_hits_with_any_sound_and_misses_in_silence() {
    let (lyrics, m) = any_pitch_song();
    let ready = || {
        let mut s = Singing::default();
        s.prepare(Path::new("a"), &lyrics, &crate::core::singing::melodic(&m));
        s
    };
    let notes = &ready().notes.lines[0].notes;
    assert_eq!(
        notes.iter().map(|n| n.any_pitch).collect::<Vec<_>>(),
        [false, true, false, false]
    );
    let sung = |t: f64| Some(melody_at(t));
    for rapped in [Some(8150.0), None] {
        let mut s = ready();
        sing_voiced(&mut s, |t| match t as usize {
            1 => (rapped, true),
            _ => (sung(t), true),
        });
        assert_eq!(s.words(), 4);
        let all: u32 = (1..=4).map(|k| WORD_POINTS * multiplier(k)).sum();
        assert_eq!(
            (s.tally.hit_words, s.tally.scored_words, s.tally.score),
            (4, 4, all),
            "{rapped:?}"
        );
        // Drawn on its note.
        let h = s.heard.iter().find(|h| (h.t - 1.5).abs() < 0.001).unwrap();
        assert!(h.hit && h.cents == notes[1].cents);
    }
    // Silence on it: missed (then rescued by the next word won).
    let mut s = ready();
    sing_voiced(&mut s, |t| match t as usize {
        1 => (None, false),
        _ => (sung(t), true),
    });
    let t = s.tally;
    assert_eq!(
        (t.hit_words - t.rescued, t.rescued, t.scored_words),
        (3, 1, 4)
    );
    // A pitched word still wants its pitch: a fifth off misses it.
    let mut s = ready();
    sing_voiced(&mut s, |t| match t as usize {
        2 => (Some(melody_at(t) - 700.0), true),
        _ => (sung(t), true),
    });
    assert_eq!(s.tally.hit_words - s.tally.rescued, 3);
    // The delay's estimate takes none of it: no pitch to hold a voice to.
    assert!(s.pitched_at(1.5).is_none() && s.pitched_at(0.5).is_some());
}
/// A song of one line, "la la la la", each word a second on its note:
/// C4, E4, G4, C4.
fn song() -> (Arc<jodel_lyrics::Lyrics>, Arc<Melody>) {
    let m = melody(
        500,
        &[
            (0, 100, 6000),
            (100, 200, 6400),
            (200, 300, 6700),
            (300, 400, 6000),
        ],
    );
    let l = line(
        (0..4)
            .map(|k| word("la", f64::from(k), f64::from(k) + 1.0))
            .collect(),
    );
    let lyrics = jodel_lyrics::Lyrics {
        lines: vec![l],
        source: jodel_lyrics::Source::Unknown,
        timing: jodel_lyrics::Timing::default(),
    };
    (Arc::new(lyrics), Arc::new(m))
}

/// `singing` hears `pitch(t)` every 10 ms from 0 to 4.5 s.
fn sing(singing: &mut Singing, pitch: impl Fn(f64) -> Option<f32>) {
    for i in 0..450 {
        let t = f64::from(i) / 100.0;
        singing.hear(t, pitch(t));
    }
}

fn melody_at(t: f64) -> f32 {
    [6000.0, 6400.0, 6700.0, 6000.0][(t as usize).min(3)]
}

#[test]
fn the_song_sung_scores_every_word() {
    let (lyrics, m) = song();
    let mut s = Singing::default();
    s.prepare(Path::new("a"), &lyrics, &crate::core::singing::melodic(&m));
    sing(&mut s, |t| Some(melody_at(t)));
    assert_eq!(
        (s.tally.hit_words, s.tally.scored_words, s.tally.score),
        (4, 4, 400)
    );
}

#[test]
fn any_key_counts_the_shape_within_three_semitones() {
    let (lyrics, m) = song();
    let score = |off: &dyn Fn(f64) -> f32| {
        let mut s = Singing::default();
        s.prepare(Path::new("a"), &lyrics, &crate::core::singing::melodic(&m));
        sing(&mut s, |t| Some(melody_at(t) + off(t)));
        // The words hit as sung (not rescued).
        s.tally.hit_words - s.tally.rescued
    };
    // A fourth down (the key followed from the first frames on), an
    // octave down: every word.
    assert_eq!(score(&|_| -500.0), 4);
    assert_eq!(score(&|_| -1200.0), 4);
    // The second and third two semitones flat (the key held): still the
    // melody's shape.
    let k = |t: f64| t as usize;
    assert_eq!(
        score(&|t| if k(t) == 1 || k(t) == 2 { -200.0 } else { 0.0 }),
        4
    );
    // The second a fifth off: missed.
    assert_eq!(score(&|t| if k(t) == 1 { -700.0 } else { 0.0 }), 3);
}

#[test]
fn a_hit_is_drawn_on_its_note_a_miss_as_sung_smoothed() {
    let (lyrics, m) = song();
    let mut s = Singing::default();
    s.prepare(Path::new("a"), &lyrics, &crate::core::singing::melodic(&m));
    // The second word a fifth flat (a fourth sharp, octaves aside): off its
    // note, drawn as sung.
    sing(&mut s, |t| {
        Some(melody_at(t) + if t as usize == 1 { -710.0 } else { 0.0 })
    });
    let at = |t: f64| {
        s.heard
            .iter()
            .find(|h| (h.t - t).abs() < 0.001)
            .map(|h| (h.cents, h.hit))
    };
    assert_eq!(at(0.5), Some((6000.0, true)));
    let (cents, hit) = at(1.5).unwrap();
    assert!((cents - 6890.0).abs() < 0.01 && !hit, "{cents}");
    // Off the notes a frame now and then a semitone and a half off: drawn
    // as the rest (the median).
    let mut s = Singing::default();
    s.prepare(Path::new("a"), &lyrics, &crate::core::singing::melodic(&m));
    sing(&mut s, |t| {
        let i = (t * 100.0).round() as u32;
        Some(melody_at(t) + if i.is_multiple_of(4) { 850.0 } else { 700.0 })
    });
    let h = s.heard.iter().find(|h| (h.t - 0.4).abs() < 0.001).unwrap();
    assert!(h.hit, "the key followed: on its note");
}

/// A word asks a tenth of its note time: 15 % hit is a word, 5 % is not.
#[test]
fn a_word_asks_a_tenth_of_its_note_time() {
    let (lyrics, m) = song();
    let hit_words = |share: f64| {
        let mut s = Singing::default();
        s.prepare(Path::new("a"), &lyrics, &crate::core::singing::melodic(&m));
        // In tune for the first `share` of each word, then nothing.
        sing(&mut s, |t| (t.fract() < share - 1e-9).then(|| melody_at(t)));
        s.tally.hit_words
    };
    assert_eq!(hit_words(0.15), 4);
    assert_eq!(hit_words(0.05), 0);
}

/// A word marked as not to be sung (the record sings it) gets no notes: no
/// bubble, and it is not scored, sung or not; the words around it are.
#[test]
fn a_word_not_to_be_sung_gets_no_bubble_and_no_score() {
    let (lyrics, m) = song();
    let mut marked = (*lyrics).clone();
    marked.lines[0].words[1].edit.not_sung = true;
    let marked = Arc::new(marked);
    let mut s = Singing::default();
    s.prepare(Path::new("a"), &marked, &crate::core::singing::melodic(&m));
    sing(&mut s, |t| Some(melody_at(t)));
    assert_eq!(
        (s.tally.hit_words, s.tally.scored_words, s.tally.score),
        (3, 3, 300)
    );
    let bubbles = crate::core::bubbles::line(&s, 0, 4.5);
    assert!(bubbles.word(1).is_none());
    assert!([0, 2, 3].iter().all(|&k| bubbles.word(k).is_some()));
}

#[test]
fn a_streak_multiplies_the_points_and_two_misses_end_it() {
    // A rung a tier's row, at its streak, ×2 the first's, doubling a rung;
    // none under the first, the top's beyond the top.
    assert_eq!(multiplier(0), 1);
    for t in Tier::ALL {
        let s = t.spec().streak;
        assert_eq!((rung(s), multiplier(s)), (Some(t), 2 << t.index()));
        assert_eq!(multiplier(s - 1), multiplier(s) / 2);
    }
    assert_eq!(rung(u32::MAX), Some(Tier::TOP));
    assert_eq!(multiplier(u32::MAX), 1 << Tier::COUNT);
    // A song of 14 words, a second each on C4: the 12th and 13th missed,
    // the others sung.
    let s = fourteen(&[11, 12]);
    // Words 1-11 each at their streak's multiplier; the 12th waits for a
    // rescue, the 13th missed too ends the streak; the 14th at ×1 again.
    let sung: u32 = (1..=11).map(|k| 100 * multiplier(k)).sum();
    assert_eq!(s.tally.score, sung + 100);
    assert_eq!((s.tally.streak, s.tally.best_streak), (1, 11));
    assert_eq!((s.tally.hit_words, s.tally.rescued), (12, 0));
    let last = s.tally.last_scored.unwrap();
    assert_eq!((last.hit, last.points, last.streak), (true, 100, 1));
    let lost: Vec<_> = (s.happenings().iter())
        .filter(|m| matches!(m.cue, Cue::StreakLost(_)))
        .map(|m| m.cue)
        .collect();
    assert_eq!(lost, [Cue::StreakLost(rung(11).unwrap())]);
    let ups: Vec<_> = (s.happenings().iter())
        .filter(|m| matches!(m.cue, Cue::StreakUp(_)))
        .map(|m| m.cue)
        .collect();
    let climbed: Vec<Cue> = (1..=11)
        .filter(|&k| rung(k) != rung(k - 1))
        .filter_map(|k| rung(k).map(Cue::StreakUp))
        .collect();
    assert_eq!(ups, climbed);
    assert!(!s
        .happenings()
        .iter()
        .any(|m| matches!(m.cue, Cue::Shot { .. })));
}

/// A single word missed, the next won (swept full): it fires a shot at
/// the word missed, which is rescued (scored as if sung, the streak going
/// on) and bursts as the shot lands.
#[test]
fn a_single_word_missed_is_rescued_by_the_next_word_won() {
    let s = fourteen(&[12]);
    // Each word at its streak's multiplier (the 13th rescued).
    let sung: u32 = (1..=14).map(|k| 100 * multiplier(k)).sum();
    assert_eq!(s.tally.score, sung);
    assert_eq!((s.tally.streak, s.tally.best_streak), (14, 14));
    assert_eq!((s.tally.hit_words, s.tally.rescued), (14, 1));
    assert!(!(s.happenings().iter()).any(|m| matches!(m.cue, Cue::StreakLost(_))));
    // The shot: from the 14th's bubble as it bursts, at the 13th.
    let shots: Vec<_> = (s.happenings().iter())
        .filter_map(|m| match m.cue {
            Cue::Shot { from, to, .. } => Some((m.at, from, to)),
            _ => None,
        })
        .collect();
    let [(fired, from, to)] = shots[..] else {
        panic!("one shot: {shots:?}");
    };
    let popped = |w: usize| {
        s.happenings().iter().find_map(|m| match m.cue {
            Cue::Pop(b) if b.word == w => Some(m.at),
            _ => None,
        })
    };
    assert_eq!((from, to), ((0, 13), (0, 12)));
    // As it is swept full (held full on, it bursts as it ends), or as the
    // word missed is scored, whichever is later.
    let burst = popped(13).expect("the 14th bursts");
    let won = crate::core::bubbles::line(&s, 0, f64::INFINITY).words[13]
        .swept_at()
        .unwrap();
    assert!(won < 14.0 && (burst - 14.0).abs() < 1e-9, "{won} {burst}");
    assert!(fired >= won - 1e-9 && fired < won + 0.05, "{fired} {won}");
    let rescue = s.rescue_of(0, 12).expect("rescued");
    assert_eq!((rescue.from, rescue.fired), ((0, 13), fired));
    let lands = fired + crate::core::bubbles::FLIGHT;
    assert!((rescue.lands() - lands).abs() < 1e-9);
    let rescued = popped(12).expect("the word rescued bursts");
    assert!((rescued - lands - crate::core::bubbles::SWEEP).abs() < 1e-9);
    // Seen saved ("SAVED!", its sound) as it bursts, not as the shot flies.
    assert!((rescue.bursts() - rescued).abs() < 1e-9);
}

/// A word missed, then the song sought forward past the next word, then
/// a word hit: the word passed unheard ends the wait, nothing is
/// rescued over them (no shot), and the streak goes on.
#[test]
fn a_seek_forward_past_a_word_missed_rescues_nothing() {
    let (lyrics, m) = fourteen_song();
    let mut s = Singing::default();
    s.prepare(Path::new("a"), &lyrics, &crate::core::singing::melodic(&m));
    // Words 1 to 11 sung, the 12th missed; on from 12 s to 13.5 s.
    for i in (0..1200).chain(1350..1500) {
        let t = f64::from(i) / 100.0;
        let out = (11.0..12.0).contains(&t);
        s.hear(t, (!out).then_some(6000.0));
    }
    s.finish();
    assert!(!s
        .happenings()
        .iter()
        .any(|m| matches!(m.cue, Cue::Shot { .. })));
    assert_eq!(s.tally.rescued, 0);
    assert_eq!(s.rescues().count(), 0);
    // The 12th missed and the 14th hit scored, the 13th not: the streak
    // not lost.
    assert_eq!((s.tally.scored_words, s.tally.streak), (13, 12));
}

/// A song of 14 words, a second each on C4, sung on all but those
/// `missed` (by their place): heard to its end.
pub(crate) fn fourteen(missed: &[usize]) -> Singing {
    let (lyrics, m) = fourteen_song();
    let mut s = Singing::default();
    s.prepare(Path::new("a"), &lyrics, &crate::core::singing::melodic(&m));
    for i in 0..1500 {
        let t = f64::from(i) / 100.0;
        let out = missed.contains(&(t as usize));
        s.hear(t, (!out).then_some(6000.0));
    }
    s
}

/// "la", "laaa" held three seconds, "la", on C4, with its melody: ready
/// to be sung.
pub(crate) fn a_long_word() -> Singing {
    let m = melody(500, &[(0, 50, 6000), (60, 360, 6000), (370, 420, 6000)]);
    let l = line(vec![
        word("la", 0.0, 0.5),
        word("laaa", 0.6, 3.6),
        word("la", 3.7, 4.2),
    ]);
    let lyrics = Arc::new(jodel_lyrics::Lyrics {
        lines: vec![l],
        source: jodel_lyrics::Source::Unknown,
        timing: jodel_lyrics::Timing::default(),
    });
    let mut s = Singing::default();
    s.prepare(Path::new("a"), &lyrics, &crate::core::singing::melodic(&m));
    s
}

/// A long word won early (a tenth of it sung) is held full on: it bursts
/// only as it ends, decided a sweep before, the longer held the bigger
/// (a short word's as any); the words are scored as ever (as they end,
/// each at its streak's multiplier), and the pops climb by one a word.
#[test]
fn a_long_word_won_early_bursts_only_at_its_end() {
    let mut s = a_long_word();
    for i in 0..500 {
        let t = f64::from(i) / 100.0;
        let c = s.word_at(t).map(|(_, c)| c as f32);
        s.hear(t, c);
    }
    let won = crate::core::bubbles::line(&s, 0, f64::INFINITY).words[1]
        .swept_at()
        .unwrap();
    assert!(won < 1.2, "won early: {won}");
    let pops: Vec<(f64, f64, Burst)> = (s.happenings().iter())
        .filter_map(|m| match m.cue {
            Cue::Pop(b) => Some((m.at, m.decided, b)),
            _ => None,
        })
        .collect();
    let [(_, _, short), (at, decided, long), _] = pops[..] else {
        panic!("three pops: {pops:?}");
    };
    assert_eq!((long.word, at), (1, 3.6));
    assert!((3.6 - crate::core::bubbles::SWEEP - 1e-9..3.6).contains(&decided));
    assert!((long.held - (3.6 - won)).abs() < 1e-9, "{long:?}");
    assert_eq!((short.size(), long.size()), (0.0, 1.0));
    let runs: Vec<u32> = pops.iter().map(|p| p.2.run).collect();
    assert_eq!(runs, [1, 2, 3]);
    // Scored as ever: each word as it ends, the streak on.
    let scored: Vec<(f64, f64)> = (s.happenings().iter())
        .filter_map(|m| match m.cue {
            Cue::Word { end, hit: true, .. } => Some((end, m.at)),
            _ => None,
        })
        .collect();
    assert_eq!(scored.len(), 3);
    assert!(scored.iter().all(|&(end, at)| at >= end + SCORED_AFTER));
    let sung: u32 = (1..=3).map(|k| 100 * multiplier(k)).sum();
    assert_eq!((s.tally.score, s.tally.streak), (sung, 3));
}

/// A song of 14 words, a second each on C4, and its melody.
fn fourteen_song() -> (Arc<jodel_lyrics::Lyrics>, Melody) {
    let m = melody(1500, &[(0, 1400, 6000)]);
    let l = line(
        (0..14)
            .map(|k| word("la", f64::from(k), f64::from(k) + 1.0))
            .collect(),
    );
    let lyrics = Arc::new(jodel_lyrics::Lyrics {
        lines: vec![l],
        source: jodel_lyrics::Source::Unknown,
        timing: jodel_lyrics::Timing::default(),
    });
    (lyrics, m)
}

#[test]
fn silence_scores_nothing_and_singing_again_from_the_start_starts_over() {
    let (lyrics, m) = song();
    let mut s = Singing::default();
    s.prepare(Path::new("a"), &lyrics, &crate::core::singing::melodic(&m));
    sing(&mut s, |_| None);
    assert_eq!(
        (s.tally.hit_words, s.tally.scored_words, s.tally.score),
        (0, 4, 0)
    );
    // From the start again: over.
    sing(&mut s, |t| Some(melody_at(t)));
    assert_eq!((s.tally.hit_words, s.tally.scored_words), (4, 4));
}

/// Played two semitones up, the notes are, the singing held to them; the
/// heights stay, and a change mid-song moves the notes from then.
#[test]
fn in_another_key_the_notes_move_and_the_singing_is_held_to_them() {
    let (lyrics, m) = song();
    let mut s = Singing::default();
    s.set_key(2);
    s.prepare(Path::new("a"), &lyrics, &crate::core::singing::melodic(&m));
    assert_eq!(s.word_at(0.5).map(|(_, c)| c), Some(6200.0));
    sing(&mut s, |t| Some(melody_at(t) + 200.0));
    assert_eq!(s.tally.hit_words, 4);
    let mut s = Singing::default();
    s.prepare(Path::new("a"), &lyrics, &crate::core::singing::melodic(&m));
    let heights: Vec<f32> = s.notes.lines[0].notes.iter().map(|n| n.height).collect();
    s.set_key(2);
    sing(&mut s, |t| Some(melody_at(t) + 200.0));
    let moved: Vec<f32> = s.notes.lines[0].notes.iter().map(|n| n.height).collect();
    assert_eq!(heights, moved);
    assert_eq!(
        s.notes.lines[0].height(6600.0),
        s.notes.lines[0].notes[1].height
    );
    // Down to −1 mid-song: what was heard moves with the notes.
    let before = s.heard[0].cents;
    s.set_key(-1);
    assert_eq!(s.heard[0].cents, before - 300.0);
    assert_eq!(s.word_at(1.5).map(|(_, c)| c), Some(6300.0));
    assert_eq!(s.shift(), -1);
}

/// Delayed pitch frames arriving more than [`Singing::RESTART_BACK`] behind
/// `last_heard()` are flagged stale only during forward playback; a genuine
/// backward seek (where `sung_now` itself moved back) is allowed through.
#[test]
fn stale_frame_distinguishes_worker_delay_from_seek_back() {
    let (lyrics, m) = song();
    let mut s = Singing::default();
    s.prepare(Path::new("a"), &lyrics, &crate::core::singing::melodic(&m));
    assert!(!s.is_stale_frame(5.0, 1.0));
    s.hear(10.0, Some(6000.0));
    assert!(s.is_stale_frame(10.2, 8.5), "delayed worker frame dropped");
    assert!(!s.is_stale_frame(10.2, 9.5), "minor rollback allowed");
    assert!(!s.is_stale_frame(8.5, 8.5), "real backward seek allowed");
}
