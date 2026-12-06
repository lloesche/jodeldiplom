use super::{make_room, Room, FASTEST, SHIFT_MOST};
use crate::gui::stage::LaneMap;

/// The usual speed, a window 1600 across (pixels a second).
const BASE: f32 = 278.0;
/// A circle's room and a short word's (pixels).
const CIRCLE: f32 = 54.0;
const SHORT: f32 = 70.0;

/// The room a word of `letters` needs in a window 1600 across, about:
/// its text at its smallest, its ends and the gap after it, at least a
/// circle's.
fn room_for(letters: u32) -> f32 {
    (11.0 * letters as f32 + 32.0).max(CIRCLE)
}

/// The promises [`make_room`] keeps for `words`, whatever they are: the
/// lane never faster than [`FASTEST`] times its usual speed, the pills in
/// the order their words start, each fitting before the next one starts.
/// How many pills start more than [`SHIFT_MOST`] off their singing.
fn kept(words: &[(f64, f32)], room: &Room) -> usize {
    let map = LaneMap::new(BASE, &room.stretches);
    let most = f64::from(BASE) * FASTEST * (1.0 + 2.0 * super::ROOM_SLACK);
    let ends = words.first().map_or(0.0, |w| w.0) - 1.0;
    let to = words.last().map_or(0.0, |w| w.0) + 1.0;
    let mut t = ends;
    while t < to {
        let v = f64::from(map.speed(t));
        assert!(v <= most, "{v} px/s at {t:.3}, past {most}");
        t += 1e-3;
    }
    for k in 1..words.len() {
        let (a, b) = (room.starts[k - 1], room.starts[k]);
        assert!(
            b >= a,
            "pill {k} starts at {b:.4}, before pill {} at {a:.4}",
            k - 1
        );
        let span = f64::from(map.span(a, b));
        assert!(
            span >= f64::from(words[k - 1].1) - 1e-3,
            "pill {}: {span:.2} px of the {} it needs",
            k - 1,
            words[k - 1].1
        );
    }
    (room.starts.iter().zip(words))
        .filter(|(a, w)| (*a - w.0).abs() > SHIFT_MOST + 1e-9)
        .count()
}

/// A line shaped like a real one: words 0.35 s long, 0.15 s apart, and a
/// one-letter word at the aligner's shortest (20 ms) with the next word
/// right after it.
fn tiny_line() -> Vec<(f64, f32)> {
    let mut words = Vec::new();
    let mut t = 1.0;
    for k in 0..8 {
        words.push((t, SHORT));
        t += 0.5;
        if k == 3 {
            words.push((t, CIRCLE));
            t += 0.02;
        }
    }
    words
}

/// The tiny word borrows time from its neighbours: the lane keeps its
/// usual speed, every pill fits, none moves more than [`SHIFT_MOST`].
#[test]
fn a_tiny_word_gets_room_at_the_usual_speed() {
    let words = tiny_line();
    let room = make_room(&words, BASE);
    assert!(room.stretches.is_empty(), "{:?}", room.stretches);
    assert_eq!(kept(&words, &room), 0);
    let most = (room.starts.iter().zip(&words))
        .map(|(a, w)| (a - w.0).abs())
        .fold(0.0, f64::max);
    assert!(most > 0.0 && most <= SHIFT_MOST, "{most}");
    // Only the tiny word and the one after it move.
    for (k, (a, w)) in room.starts.iter().zip(&words).enumerate() {
        assert!(k == 4 || k == 5 || *a == w.0, "{k}: {a} for {}", w.0);
    }
}

/// A section too dense to fit within [`SHIFT_MOST`] runs faster, all
/// through at the one speed it needs: no faster than its densest pair
/// alone would, every pill fitting.
#[test]
fn a_dense_section_speeds_up_by_its_need() {
    let words: Vec<_> = (0..10).map(|k| (1.0 + 0.2 * f64::from(k), SHORT)).collect();
    let room = make_room(&words, BASE);
    assert_eq!(kept(&words, &room), 0);
    assert_eq!(room.stretches.len(), 1, "{:?}", room.stretches);
    let v = room.stretches[0].2;
    let per_pair = f64::from(SHORT) / 0.2;
    assert!(v > f64::from(BASE) && v <= per_pair, "{v} for {per_pair}");
}

/// Words that fit already stay where they are sung, the lane at its usual
/// speed.
#[test]
fn words_that_fit_are_unchanged() {
    let words: Vec<_> = (0..10).map(|k| (1.0 + 0.5 * f64::from(k), SHORT)).collect();
    let room = make_room(&words, BASE);
    assert!(room.stretches.is_empty());
    assert!(room.starts.iter().zip(&words).all(|(a, w)| *a == w.0));
}

/// Where one line ends right as the next begins (a rap's "…style up" and
/// "If the…" 60 ms apart), the two lines' words share the room like any
/// neighbours: the lane runs no faster there than the lines need, never in
/// a burst for the two words alone.
#[test]
fn two_lines_end_to_end_share_their_room() {
    let line = |at: f64| -> Vec<(f64, f32)> {
        let gaps = [
            0.14, 0.12, 0.16, 0.16, 0.16, 0.34, 0.18, 0.16, 0.2, 0.18, 0.2, 0.26, 0.12, 0.42,
        ];
        let letters = [3, 1, 4, 3, 4, 5, 4, 2, 3, 2, 4, 6, 3, 5, 2];
        let mut t = at;
        let mut words = vec![(t, room_for(letters[0]))];
        for (g, l) in gaps.iter().zip(&letters[1..]) {
            t += g;
            words.push((t, room_for(*l)));
        }
        words
    };
    let mut words = line(13.14);
    let last = words.last().unwrap().0;
    words.extend(line(last + 0.06));
    let room = make_room(&words, BASE);
    assert_eq!(kept(&words, &room), 0);
    let fastest = room.stretches.iter().map(|s| s.2).fold(0.0, f64::max);
    assert!(fastest < 1.6 * f64::from(BASE), "{fastest} px/s");
}

/// A slow song with one fast verse and no break anywhere: the lane runs
/// faster through the verse alone, the slow singing either side of it at
/// the usual speed.
#[test]
fn a_fast_verse_in_a_slow_song_speeds_up_alone() {
    let mut words = Vec::new();
    let mut t = 1.0;
    for k in 0..120 {
        words.push((t, SHORT));
        t += if (40..80).contains(&k) { 0.18 } else { 0.6 };
    }
    let (verse, after) = (words[40].0, words[80].0);
    let room = make_room(&words, BASE);
    assert_eq!(kept(&words, &room), 0);
    assert!(!room.stretches.is_empty(), "the verse is too dense");
    for s in &room.stretches {
        assert!(
            s.0 >= verse - 1.0 && s.1 <= after + 1.0,
            "{s:?} outside the verse {verse}..{after}"
        );
    }
}

/// A section far denser than [`FASTEST`] allows keeps that speed: its pills
/// still fit, in order, each as near its singing as it can.
#[test]
fn a_section_too_dense_for_the_fastest_keeps_it() {
    let words: Vec<_> = (0..40)
        .map(|k| (1.0 + 0.05 * f64::from(k), SHORT))
        .collect();
    let room = make_room(&words, BASE);
    let off = kept(&words, &room);
    assert!(off > 0, "far too dense to stay within the shift");
    let v = room.stretches.iter().map(|s| s.2).fold(0.0, f64::max);
    assert!(v >= f64::from(BASE) * FASTEST, "{v}");
}

/// A fast rap all through, as the aligner timed it (a whole song): every
/// promise kept, the lane only a little faster where it is densest, and
/// almost every pill within [`SHIFT_MOST`] of its singing.
#[test]
fn a_whole_fast_rap_keeps_every_promise() {
    let words: Vec<(f64, f32)> = (include_str!("dense_rap.txt").lines())
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let (t, n) = l.split_once(' ').unwrap();
            (
                t.parse::<f64>().unwrap() / 100.0,
                room_for(n.parse().unwrap()),
            )
        })
        .collect();
    assert!(words.len() > 600);
    let room = make_room(&words, BASE);
    let off = kept(&words, &room);
    assert!(
        off * 100 <= words.len(),
        "{off} of {} pills off",
        words.len()
    );
    let fastest = room.stretches.iter().map(|s| s.2).fold(0.0, f64::max);
    assert!(fastest < 1.6 * f64::from(BASE), "{fastest} px/s");
}

/// Songs of every kind, made up (sparse, dense, far too dense, words
/// starting together, sections close and far apart): every promise kept.
#[test]
fn any_song_keeps_every_promise() {
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..300 {
        let mut words = Vec::new();
        let mut t = next() * 3.0;
        for _ in 0..(next() * 400.0) as usize {
            words.push((t, room_for(1 + (next() * 12.0) as u32)));
            let r = next();
            t += match r {
                r if r < 0.05 => 0.0,
                r if r < 0.1 => 0.001,
                r if r < 0.15 => SECTION_GAP * (1.0 + next()),
                r if r < 0.2 => SECTION_GAP * (0.9 + 0.2 * next()),
                _ => 0.02 + next() * next() * 0.8,
            };
        }
        let room = make_room(&words, BASE);
        kept(&words, &room);
    }
}

/// About a section break apart (seconds).
const SECTION_GAP: f64 = crate::core::singing::SECTION_BREAK;
