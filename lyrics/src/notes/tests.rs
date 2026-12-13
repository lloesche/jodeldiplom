use super::*;
use crate::ctc::tests::{lyrics, plant_at, planted, set, FS};
use crate::ctc::{align_emissions, CtcSettings, Emissions, Hints};
use crate::singing::Track;
use crate::tokens::WAV2VEC2_960H;
use crate::{Lyrics, CONFIDENT};

/// A voice of `frames` frames at `quiet` dB, `loud` dB over the frames
/// `sung` gives, with a pitch (MIDI notes) over the frames each of
/// `notes` gives: (from, to, note).
fn voice(frames: usize, sung: &[(usize, usize, f32)], notes: &[(usize, usize, f32)]) -> Voice {
    let mut v = Voice {
        level: vec![-60.0; frames],
        pitch: vec![None; frames],
    };
    for &(a, b, db) in sung {
        v.level[a..b].fill(db);
    }
    for &(a, b, note) in notes {
        v.pitch[a..b].fill(Some(note));
    }
    v
}

/// Frame `f` in seconds.
fn at(f: usize) -> f64 {
    f as f64 * FS
}

/// `text` aligned to `e` with the voice `v` (its pauses where it is
/// quieter than -50 dB).
fn aligned(e: &Emissions, text: &[&str], v: Voice) -> Lyrics {
    let hints = Hints {
        pauses: v.level.iter().map(|&db| db < -50.0).collect(),
        voice: v,
        ..Hints::default()
    };
    align_emissions(
        e,
        &lyrics(text),
        &WAV2VEC2_960H,
        &CtcSettings::default(),
        &hints,
    )
    .unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

#[test]
fn a_short_word_keeps_space_before_a_shared_note() {
    let mut l = lyrics(&["go or live"]);
    for (w, (a, b, c)) in
        l.lines[0]
            .words
            .iter_mut()
            .zip([(10, 30, 0.8), (34, 36, 0.25), (38, 50, 0.8)])
    {
        w.raw = Some((at(a), at(b)));
        w.start = Some(at(a));
        w.end = Some(at(b));
        w.confidence = c;
    }
    let v = voice(80, &[(10, 60, -10.)], &[(10, 30, 61.), (30, 60, 65.)]);
    let map = Map::new(
        &v,
        &[],
        vec![],
        FrameClock {
            frames: 80,
            frame_seconds: FS,
        },
    );
    settle(
        &mut l.lines,
        &map,
        CONFIDENT,
        Pacing::Lead(&Track::default()),
    );
    let w = &l.lines[0].words;
    assert!(w[1].start < w[1].end && w[1].end <= w[2].start);
    assert!(w[2].start.unwrap() >= at(36));
}

#[test]
fn a_displaced_line_ending_locates_the_next_held_vowel() {
    let mut lines = lyrics(&["oh hoo", "Ooh"]).lines;
    for (word, (a, b, confidence)) in lines.iter_mut().flat_map(|l| &mut l.words).zip([
        (10, 20, 0.9),
        (61, 65, 0.2),
        (110, 120, 0.9),
    ]) {
        word.start = Some(at(a));
        word.end = Some(at(b));
        word.confidence = confidence;
    }
    let clock = FrameClock {
        frame_seconds: FS,
        frames: 150,
    };
    let sung = [(10, 37, -10.0), (60, 125, -10.0)];
    let v = voice(150, &sung, &[(60, 91, 65.0), (91, 125, 68.0)]);
    let pauses: Vec<_> = v.level.iter().map(|&db| db < -50.0).collect();
    let map = Map::new(&v, &pauses, vec![None; 150], clock);
    let mut recovered = lines.clone();
    settle(
        &mut recovered,
        &map,
        CONFIDENT,
        Pacing::Lead(&Track::default()),
    );
    assert!(recovered[0].words[1].end.unwrap() <= at(37));
    assert_eq!(recovered[1].words[0].start, Some(at(60)));

    let unchanged = |mut lines: Vec<Line>, map: &Map| {
        settle(&mut lines, map, CONFIDENT, Pacing::Lead(&Track::default()));
        assert_eq!(lines[1].words[0].start, Some(at(110)));
    };
    let mut pinned = lines.clone();
    pinned[1].words[0].edit.pin = Some((at(110), at(120)));
    unchanged(pinned, &map);
    let mut lexical = lines.clone();
    lexical[1].words[0].text = "home".into();
    unchanged(lexical, &map);
    let mut other = map.clone();
    other.letters[85] = Some('T');
    unchanged(lines.clone(), &other);
    let quiet = voice(150, &sung, &[]);
    unchanged(lines, &Map::new(&quiet, &pauses, Vec::new(), clock));
}

/// "away all": "away" on note 69, an unvoiced break, the held "aaall" on
/// 68 heard only at its end. "all" starts at the break before its note,
/// "away" holds its own note until then, and "all", the line's last word,
/// holds on until the voice stops.
#[test]
fn a_held_vowel_goes_to_the_word_after_it() {
    let mut e = planted(300, &[], 0.9);
    plant_at(&mut e, "away", 20, 0.9, 0.09);
    set(&mut e, 33, WAV2VEC2_960H.separator, 0.9, 0.09);
    plant_at(&mut e, "all", 100, 0.9, 0.09);
    let v = voice(300, &[(18, 110, -10.0)], &[(18, 40, 69.0), (43, 110, 68.0)]);
    let out = aligned(&e, &["away all"], v.clone());
    let w = &out.lines[0].words;
    assert!(w.iter().all(|w| w.confidence >= CONFIDENT));
    assert!(close(w[0].start.unwrap(), at(20)));
    assert!(close(w[1].start.unwrap(), at(40)), "{:?}", w[1].start);
    assert!(close(w[0].end.unwrap(), at(40)), "{:?}", w[0].end);
    assert!(close(w[1].end.unwrap(), at(110)), "{:?}", w[1].end);
    // Its letters (offsets in f32): the held "a" from its new start, the
    // "ll" where heard.
    let letters: Vec<f64> = (0..3).map(|i| w[1].letter_at(i).unwrap()).collect();
    let near = |a: f64, b: f64| (a - b).abs() < 1e-5;
    assert!(near(letters[0], at(40)));
    assert!(
        near(letters[1], at(103)) && near(letters[2], at(106)),
        "{letters:?}"
    );
    // Without the pitch, no notes: the gap stays; the line's last word
    // still holds on while the voice sings.
    let level_only = Voice {
        pitch: vec![None; 300],
        ..v
    };
    let out = aligned(&e, &["away all"], level_only);
    let w = &out.lines[0].words;
    assert!(close(w[1].start.unwrap(), at(100)));
    assert!(close(w[1].end.unwrap(), at(110)));
}

/// "go do": "do"'s "d" heard on its note, its "o" only in the breaths
/// after a long dip. A dip ends the word; and the singing before its "d"
/// (its note, from its consonant) is its own.
#[test]
fn a_dip_ends_a_word_and_what_comes_after_is_not_it() {
    let mut e = planted(300, &[], 0.9);
    plant_at(&mut e, "go", 20, 0.9, 0.09);
    set(&mut e, 28, WAV2VEC2_960H.separator, 0.9, 0.09);
    set(&mut e, 60, WAV2VEC2_960H.id('D').unwrap(), 0.9, 0.09);
    set(&mut e, 61, WAV2VEC2_960H.id('D').unwrap(), 0.9, 0.09);
    set(&mut e, 150, WAV2VEC2_960H.id('O').unwrap(), 0.9, 0.09);
    set(&mut e, 151, WAV2VEC2_960H.id('O').unwrap(), 0.9, 0.09);
    let v = voice(
        300,
        &[(15, 90, -10.0), (90, 120, -40.0), (120, 160, -25.0)],
        &[(18, 50, 62.0), (55, 90, 60.0)],
    );
    let out = aligned(&e, &["go do"], v);
    let w = &out.lines[0].words;
    assert!(close(w[1].start.unwrap(), at(50)), "{:?}", w[1].start);
    assert!(close(w[1].end.unwrap(), at(90)), "{:?}", w[1].end);
    assert!(close(w[0].end.unwrap(), at(50)), "{:?}", w[0].end);
}

/// "away all" with a short dip (not long enough to end a word on its own)
/// before the note "all" is heard on: the note sung before the dip is not
/// "all"'s. "away" holds on to the dip, and "all" starts after it.
#[test]
fn what_is_sung_before_a_dip_is_not_the_word_heard_after_it() {
    let mut e = planted(300, &[], 0.9);
    plant_at(&mut e, "away", 20, 0.9, 0.09);
    set(&mut e, 33, WAV2VEC2_960H.separator, 0.9, 0.09);
    plant_at(&mut e, "all", 100, 0.9, 0.09);
    let v = voice(
        300,
        &[(18, 110, -10.0), (60, 66, -30.0)],
        &[(18, 40, 69.0), (43, 60, 68.0), (66, 110, 67.0)],
    );
    let out = aligned(&e, &["away all"], v);
    let w = &out.lines[0].words;
    assert!(close(w[1].start.unwrap(), at(66)), "{:?}", w[1].start);
    assert!(close(w[0].end.unwrap(), at(60)), "{:?}", w[0].end);
    assert!(close(w[1].end.unwrap(), at(110)), "{:?}", w[1].end);
}

/// "all of your": "of" heard weakly (under [`CONFIDENT`]) a little after
/// the note it is sung on, "your" heard into its own note. "your" starts
/// where its note does (its consonant, the unvoiced frames before it);
/// "of" goes onto the note before, not where its syllables would put it;
/// "all" ends there.
#[test]
fn an_unsure_word_goes_onto_the_note_nearest_where_it_was_heard() {
    let mut e = planted(300, &[], 0.9);
    plant_at(&mut e, "all", 20, 0.9, 0.09);
    plant_at(&mut e, "of", 66, 0.1, 0.85);
    plant_at(&mut e, "your", 100, 0.9, 0.09);
    let v = voice(
        300,
        &[(15, 135, -10.0)],
        &[(18, 60, 68.0), (60, 96, 69.0), (98, 135, 67.0)],
    );
    let out = aligned(&e, &["all of your"], v);
    let w = &out.lines[0].words;
    assert!(w[1].confidence < CONFIDENT, "{}", w[1].confidence);
    assert!(close(w[2].start.unwrap(), at(96)), "{:?}", w[2].start);
    assert!(close(w[1].start.unwrap(), at(60)), "{:?}", w[1].start);
    assert!(close(w[0].end.unwrap(), at(60)), "{:?}", w[0].end);
    assert!(close(w[1].end.unwrap(), at(96)), "{:?}", w[1].end);
}

/// "of your" opening a line on one note, "of" not heard: "your" is not
/// moved back to the note's start, which would take "of"'s singing (no
/// sure word before them bounds it); it keeps its start, "of" before it.
#[test]
fn a_line_s_opening_unsure_words_leave_the_first_sure_one_where_it_is() {
    let mut e = planted(300, &[], 0.9);
    plant_at(&mut e, "your", 100, 0.9, 0.09);
    let v = voice(300, &[(15, 135, -10.0)], &[(18, 135, 68.0)]);
    let out = aligned(&e, &["of your"], v);
    let w = &out.lines[0].words;
    assert!(w[0].confidence < CONFIDENT, "{}", w[0].confidence);
    assert!(close(w[1].start.unwrap(), at(100)), "{:?}", w[1].start);
    assert!(w[0].end.unwrap() <= at(100) + 1e-9, "{:?}", w[0].end);
}

/// "love" held while the voice sings on, into other words the text leaves
/// out ("as long"): the hold stops where the model hears their letters,
/// not at the voice's next break; its own letters heard again do not stop
/// it.
#[test]
fn a_word_is_not_held_over_another_word_s_letters() {
    let mut e = planted(300, &[], 0.9);
    plant_at(&mut e, "love", 20, 0.9, 0.09);
    set(&mut e, 40, WAV2VEC2_960H.id('E').unwrap(), 0.9, 0.09);
    plant_at(&mut e, "as", 60, 0.9, 0.09);
    let v = voice(300, &[(18, 150, -10.0)], &[(18, 150, 64.0)]);
    let out = aligned(&e, &["love"], v);
    let love = &out.lines[0].words[0];
    assert!(close(love.end.unwrap(), at(60)), "{:?}", love.end);
}

/// A word set by hand keeps its times, whatever the notes say.
#[test]
fn a_word_set_by_hand_stays_where_it_was_set() {
    let mut e = planted(300, &[], 0.9);
    plant_at(&mut e, "away", 20, 0.9, 0.09);
    set(&mut e, 33, WAV2VEC2_960H.separator, 0.9, 0.09);
    plant_at(&mut e, "all", 100, 0.9, 0.09);
    let v = voice(300, &[(18, 110, -10.0)], &[(18, 40, 69.0), (43, 110, 68.0)]);
    let mut text = lyrics(&["away all"]);
    text.lines[0].words[1].pin_to(at(100), at(108));
    let hints = Hints {
        pauses: v.level.iter().map(|&db| db < -50.0).collect(),
        voice: v,
        ..Hints::default()
    };
    let out = align_emissions(&e, &text, &WAV2VEC2_960H, &CtcSettings::default(), &hints).unwrap();
    let all = &out.lines[0].words[1];
    assert_eq!((all.start, all.end), (Some(at(100)), Some(at(108))));
}

/// The notes: a vibrato and a slip of the tracker stay in one; a move of a
/// semitone that stays, and the voice back after an unvoiced consonant
/// (which goes with the note after it), start another; a move too short
/// to stay does not; a break ends one.
#[test]
fn notes_start_where_the_pitch_moves_and_stays_or_the_voice_comes_back() {
    let mut v = voice(200, &[(0, 200, -10.0)], &[(0, 30, 60.0), (30, 60, 62.0)]);
    for f in (0..30).step_by(3) {
        v.pitch[f] = Some(60.4);
    }
    v.pitch[10] = None;
    // A move of two frames, back to 62.
    v.pitch[45] = Some(64.0);
    v.pitch[46] = Some(64.0);
    // Three unvoiced frames, then 62 again, to a break.
    v.pitch[60..63].fill(None);
    v.pitch[63..90].fill(Some(62.0));
    v.level[90..100].fill(-40.0);
    v.pitch[100..120].fill(Some(62.0));
    let clock = FrameClock {
        frame_seconds: FS,
        frames: 200,
    };
    let map = Map::new(&v, &[], Vec::new(), clock);
    let spans: Vec<(usize, usize, usize)> =
        map.notes.iter().map(|n| (n.onset, n.from, n.end)).collect();
    assert_eq!(
        spans,
        [(0, 0, 30), (30, 30, 60), (60, 63, 90), (100, 100, 120)]
    );
    assert!(map.broken[90..100].iter().all(|&b| b) && !map.broken[89] && !map.broken[100]);
    assert!(map.long[90..100].iter().all(|&l| l));
}

/// Unsure words go onto the onsets in order, one each, as near where the
/// path put them as can be in all.
#[test]
fn unsure_words_take_the_nearest_onsets_in_order() {
    let onsets = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(nearest_in_order(&onsets, &[2.2, 2.4]), [2.0, 3.0]);
    assert_eq!(nearest_in_order(&onsets, &[0.0, 0.1, 0.2]), [1.0, 2.0, 3.0]);
    assert_eq!(nearest_in_order(&onsets, &[3.9]), [4.0]);
}

/// The letters the model hears surely, frame by frame; not the blank, a
/// word break, or a letter under [`HEARD`].
#[test]
fn the_letters_heard_are_the_sure_ones() {
    let mut e = planted(10, &[], 0.9);
    set(&mut e, 2, WAV2VEC2_960H.id('A').unwrap(), 0.9, 0.05);
    set(&mut e, 3, WAV2VEC2_960H.separator, 0.9, 0.05);
    set(&mut e, 4, WAV2VEC2_960H.id('L').unwrap(), 0.3, 0.6);
    set(&mut e, 5, WAV2VEC2_960H.id('L').unwrap(), 0.6, 0.3);
    let heard = heard_letters(&e, &WAV2VEC2_960H);
    assert_eq!(heard.len(), 10);
    let at: Vec<(usize, char)> = (heard.iter().enumerate())
        .filter_map(|(f, c)| Some((f, (*c)?)))
        .collect();
    assert_eq!(at, [(2, 'A'), (5, 'L')]);
}

/// The voice on the model's frames: each frame's level, and the median of
/// the tracker's sure pitches on it and one either side.
#[test]
fn the_voice_is_read_onto_the_model_s_frames() {
    let rate = VOCALS_RATE as usize;
    // Half a second of silence, then a tone of amplitude 0.1 (-23 dB).
    let mut samples = vec![0.0f32; rate];
    for (i, s) in samples.iter_mut().enumerate().skip(rate / 2) {
        *s = (0.1 * std::f64::consts::SQRT_2 * (i as f64 * 0.3).sin()) as f32;
    }
    let pitch = Pitch {
        cents: (0..100)
            .map(|i| if i < 50 { 0 } else { 6000 + i as u16 })
            .collect(),
        sure: (0..100).map(|i| if i == 70 { 0 } else { 200 }).collect(),
    };
    let clock = FrameClock {
        frame_seconds: FS,
        frames: 50,
    };
    let v = Track::analyse(&samples, &pitch).voice(clock);
    assert!(v.level[10] < -100.0);
    assert!((v.level[40] + 20.0).abs() < 0.5, "{}", v.level[40]);
    assert_eq!(v.pitch[10], None);
    // Frame 30: pitch frames 59 to 62, the median the third of four.
    assert_eq!(v.pitch[30], Some(60.61));
    // Frame 35: 69 to 72, 70 not sure: 69, 71, 72.
    assert_eq!(v.pitch[35], Some(60.71));
    // Frame 25: 49 to 52, 49 without a pitch.
    assert_eq!(v.pitch[25], Some(60.51));
}
