use super::*;
use crate::ctc::tests::{plant_at, planted};
use crate::tokens::WAV2VEC2_960H;
use crate::{Source, Timing};

fn lyrics(lines: &[&str]) -> Lyrics {
    Lyrics {
        lines: lines.iter().map(|t| Line::from_text(t)).collect(),
        source: Source::Unknown,
        timing: Timing::default(),
    }
}

/// A part of the transcript from 0 to 25 s.
fn part(text: &str) -> Part {
    timed(0.0, 25.0, text)
}

fn timed(start: f64, end: f64, text: &str) -> Part {
    Part {
        start,
        end,
        text: text.to_owned(),
    }
}

/// A glimpse from `start`: 3 s.
fn glimpse(start: f64, text: &str) -> Part {
    timed(start, start + 3.0, text)
}

fn texts(l: &Lyrics) -> Vec<String> {
    l.lines.iter().map(Line::text).collect()
}

const HOOK: [&str; 3] = [
    "Stop, drop, shut 'em down open up shop",
    "Oh, no",
    "That's how Ruff Ryders roll",
];

#[test]
fn a_hook_sung_twice_and_written_once_goes_in_again() {
    let mut text = HOOK.to_vec();
    text.extend([
        "Niggaz wanna try, niggaz wanna lie",
        "Then niggaz wonder why",
    ]);
    let parts = [
        part("Uh. Something new. Stop. Drop. Shut them down. Open up shop. Oh no, that's how rough riders roll."),
        part("Stop. Drop, shut 'em down over them shop. Oh no, that's how rough riders roll. Niggas wanna try, niggas wanna lie, then niggas wonder why."),
    ];
    let out = with_repeats(&lyrics(&text), &parts, &[]);
    let mut want: Vec<&str> = HOOK.to_vec();
    want.extend(HOOK);
    want.extend([
        "Niggaz wanna try, niggaz wanna lie",
        "Then niggaz wonder why",
    ]);
    assert_eq!(texts(&out), want);
    // Marked as put in, where it was heard: the second part (no glimpses
    // say more).
    assert!(out.lines[3..6].iter().all(Line::is_put_in));
    let heard = out.lines[3].heard.as_ref().unwrap();
    assert_eq!((heard.start, heard.end), (0.0, 25.0));
    assert_eq!(heard.text, "stop drop shut em down over them shop");
    assert!(out.lines[..3].iter().all(|l| l.heard.is_none()));
}

#[test]
fn a_hook_sung_twice_over_after_a_line_half_heard_goes_in_twice_after_it() {
    let mut text = HOOK.to_vec();
    text.extend([
        "Think you holdin weight? Then you haven't met the Apes",
        "Is ya'll niggaz crazy?",
    ]);
    let parts = [
        part("Stop drop shut em down open up shop oh no that's how Ruff Ryders roll."),
        part(
            "Think you holding weight then you haven't met the apex. Stop. Drop, shut 'em down, \
             open up shop. Oh no, that's how rough riders roll. Stop, drop, shut 'em down, \
             open up shop. Oh no, that's how rough riders roll. Is y'all niggas crazy?",
        ),
    ];
    let out = with_repeats(&lyrics(&text), &parts, &[]);
    let mut want: Vec<&str> = HOOK.to_vec();
    want.push("Think you holdin weight? Then you haven't met the Apes");
    want.extend(HOOK);
    want.extend(HOOK);
    want.push("Is ya'll niggaz crazy?");
    assert_eq!(texts(&out), want);
}

#[test]
fn a_text_sung_as_written_is_left_alone() {
    let text = lyrics(&HOOK);
    let parts = [part(
        "Stop drop shut em down open up shop oh no that's how Ruff Ryders roll",
    )];
    assert_eq!(with_repeats(&text, &parts, &[]), text);
}

#[test]
fn words_the_text_does_not_have_are_not_made_a_repeat() {
    // An intro spoken over the beat, nothing like the lines.
    let text = lyrics(&HOOK);
    let intro = "Yo yo this is the intro we are live tonight from the city ladies and gentlemen";
    let parts = [timed(
        0.0,
        16.0,
        &format!("{intro} Stop drop shut em down open up shop oh no that's how Ruff Ryders roll"),
    )];
    assert_eq!(with_repeats(&text, &parts, &[]), text);
    // Where glimpses heard it, it is marked as words missing, what was
    // heard kept as a hint, not as lyrics.
    let glimpses = [
        glimpse(0.0, "Yo, yo, this is the intro."),
        glimpse(3.0, "We are live tonight from the city."),
        glimpse(6.0, "Ladies and gentlemen."),
        glimpse(9.0, "Stop, drop, shut 'em down, open up shop."),
        glimpse(12.0, "Oh no, that's how Ruff Ryders roll."),
    ];
    let out = with_repeats(&text, &parts, &glimpses);
    assert_eq!(out.lines.len(), 4);
    assert_eq!(out.lines[1..], text.lines[..]);
    let mark = out.lines[0].missing().unwrap();
    assert_eq!((mark.start, mark.end), (0.0, 9.0));
    assert_eq!(mark.text, crate::words::words(intro).join(" "));
    assert!(out.lines[0].words.is_empty() && !out.lines[0].is_put_in());
}

#[test]
fn a_repeated_line_has_no_time_of_its_own() {
    let mut text = lyrics(&HOOK);
    text.lines[0].time = Some(12.0);
    let parts = [part(
        "stop drop shut em down open up shop oh no that's how ruff ryders roll \
         stop drop shut em down open up shop oh no that's how ruff ryders roll",
    )];
    let out = with_repeats(&text, &parts, &[]);
    assert_eq!(out.lines.len(), 6);
    let times: Vec<Option<f64>> = out.lines.iter().map(|l| l.time).collect();
    assert_eq!(times.iter().filter(|t| t.is_some()).count(), 1);
}

/// A chorus sung three times, written twice: at 10 s, then (after a verse
/// the recogniser did not hear) at 44 s. It is sung again at 30 s.
fn chorus_three_times() -> (Lyrics, Vec<Part>, Vec<Part>) {
    let text = Lyrics::parse_text(
        "[00:10.00]Cherish the love we have\n\
         [00:14.00]For as long as we both shall live\n\
         [00:18.00]Cherish the love\n\
         [00:22.00]\n\
         [00:40.00]Nothing ever stays\n\
         [00:44.00]Cherish the love we have\n\
         [00:48.00]For as long as we both shall live\n\
         [00:52.00]\n",
        Source::Lrclib,
    );
    let chorus = "Cherish the love we have. For as long as we both shall live.";
    let parts = vec![
        timed(8.0, 30.0, &format!("{chorus} Cherish the love.")),
        timed(30.0, 39.0, chorus),
        timed(39.0, 55.0, chorus),
    ];
    let glimpses = vec![
        glimpse(10.0, "Cherish the love we have."),
        glimpse(14.0, "For as long as we both shall live."),
        glimpse(18.0, "Cherish the love."),
        glimpse(30.0, "Cherish the love we have."),
        glimpse(33.5, "For as long as we both shall live."),
        glimpse(44.0, "Cherish the love we have."),
        glimpse(48.0, "For as long as we both shall live."),
    ];
    (text, parts, glimpses)
}

#[test]
fn a_repeat_goes_in_where_it_was_heard_not_where_the_text_has_it_again() {
    let (text, parts, glimpses) = chorus_three_times();
    let out = with_repeats(&text, &parts, &glimpses);
    // After the first chorus's break, before the verse: where it was sung.
    let want = [
        "Cherish the love we have",
        "For as long as we both shall live",
        "Cherish the love",
        "",
        "Cherish the love we have",
        "For as long as we both shall live",
        "Nothing ever stays",
        "Cherish the love we have",
        "For as long as we both shall live",
        "",
    ];
    assert_eq!(texts(&out), want);
    let heard: Vec<(f64, f64)> = (out.lines[4..6].iter())
        .map(|l| l.heard.as_ref().map(|h| (h.start, h.end)).unwrap())
        .collect();
    assert_eq!(heard, [(30.0, 33.0), (33.5, 36.5)]);
    assert!(out.lines[4..6]
        .iter()
        .all(|l| l.synced.is_none() && l.time.is_none()));
    // Matched anywhere (no glimpses to say when), the text's second chorus
    // is taken for the one at 30 s, and the one at 44 s put in after it.
    let blind = texts(&with_repeats(&text, &parts, &[]));
    assert_eq!(blind[..4], want[..4]);
    assert_eq!(blind[4..8], want[6..]);
    assert_eq!(blind[8..], want[4..6]);
}

/// Heard in the transcript, but nothing in the glimpses says when (they
/// heard other words there, the language mistaken: its words known only
/// within their part's 22 s), the chorus is not put in; nor marked as words
/// missing. Nena's "Tanz auf dem Vulkan", sung as written, got a line so.
/// Where the glimpses heard the words around it, it is.
#[test]
fn a_line_the_glimpses_do_not_say_when_is_not_put_in() {
    let text = Lyrics::parse_text(
        "[00:10.00]Cherish the love we have\n\
         [00:14.00]For as long as we both shall live\n\
         [00:18.00]Cherish the love\n\
         [00:22.00]\n\
         [01:00.00]Nothing ever stays\n\
         [01:04.00]Cherish the love we have\n\
         [01:08.00]For as long as we both shall live\n\
         [01:12.00]\n",
        Source::Lrclib,
    );
    let chorus = "Cherish the love we have. For as long as we both shall live.";
    let parts = vec![
        timed(8.0, 30.0, &format!("{chorus} Cherish the love.")),
        timed(30.0, 52.0, &format!("Oh yeah. {chorus} Oh yeah.")),
        timed(62.0, 75.0, chorus),
    ];
    let mut glimpses = vec![
        glimpse(10.0, "Cherish the love we have."),
        glimpse(14.0, "For as long as we both shall live."),
        glimpse(18.0, "Cherish the love."),
        glimpse(34.0, "Tons of dust off stable ground."),
        glimpse(40.0, "Where do one days?"),
        glimpse(64.0, "Cherish the love we have."),
        glimpse(68.0, "For as long as we both shall live."),
    ];
    assert_eq!(with_repeats(&text, &parts, &glimpses), text);
    glimpses.extend([glimpse(31.0, "Oh yeah."), glimpse(39.0, "Oh yeah.")]);
    let out = with_repeats(&text, &parts, &glimpses);
    let want = [
        "Cherish the love we have",
        "For as long as we both shall live",
    ];
    assert_eq!(texts(&out)[4..6], want, "{:?}", texts(&out));
    assert!(out.lines[4..6].iter().all(Line::is_put_in));
}

#[test]
fn a_line_of_the_repeat_misheard_between_two_heard_is_put_in() {
    let chorus = [
        "Cherish the love we have",
        "For as long as we both shall live",
        "Cherish the love",
        "Cherish the life",
        "Cherish the love",
    ];
    let text = lyrics(&[&chorus[..], &["The world is always changing"]].concat());
    // Sung again in full, its fourth line misheard.
    let parts = [part(
        "Cherish the love we have, for as long as we both shall live. \
         Cherish the love, cherish the life, cherish the love. \
         Cherish the love we have, for as long as we both shall live. \
         Cherish the love, cherish the light, cherish the love. \
         The world is always changing.",
    )];
    let out = with_repeats(&text, &parts, &[]);
    let want = [&chorus[..], &chorus[..], &["The world is always changing"]].concat();
    assert_eq!(texts(&out), want);
    assert!(out.lines[5..10].iter().all(Line::is_put_in));
    // Held from where the line before was heard to where the one after was,
    // what was heard between kept.
    let (before, between, after) = (
        out.lines[7].heard.as_ref().unwrap(),
        out.lines[8].heard.as_ref().unwrap(),
        out.lines[9].heard.as_ref().unwrap(),
    );
    assert_eq!((between.start, between.end), (before.start, after.end));
    assert_eq!(between.text, "cherish the light");
}

#[test]
fn a_line_of_the_repeat_not_heard_there_is_not_put_in() {
    let text = lyrics(&[
        "Cherish the love we have",
        "Oh yeah baby",
        "For as long as we both shall live",
        "The world is always changing",
    ]);
    let parts = [part(
        "Cherish the love we have, oh yeah baby, for as long as we both shall live. \
         Cherish the love we have, for as long as we both shall live. \
         The world is always changing.",
    )];
    let out = with_repeats(&text, &parts, &[]);
    assert_eq!(
        texts(&out),
        [
            "Cherish the love we have",
            "Oh yeah baby",
            "For as long as we both shall live",
            "Cherish the love we have",
            "For as long as we both shall live",
            "The world is always changing",
        ]
    );
}

#[test]
fn a_backing_part_goes_in_only_where_it_was_heard_too() {
    let text = lyrics(&[
        "Cherish the love we have",
        "For as long as we both shall live (Hand in hand, you and I)",
        "The world is always changing",
    ]);
    let sung = |backing: &str| {
        [part(&format!(
            "Cherish the love we have, for as long as we both shall live, hand in hand, you and I. \
             Cherish the love we have, for as long as we both shall live{backing}. \
             The world is always changing."
        ))]
    };
    let out = with_repeats(&text, &sung(""), &[]);
    assert_eq!(texts(&out)[3], "For as long as we both shall live");
    assert!(out.lines[3].is_put_in() && !out.lines[3].words.iter().any(|w| w.backing));
    let out = with_repeats(&text, &sung(", hand in hand, you and I"), &[]);
    assert_eq!(
        texts(&out)[3],
        "For as long as we both shall live (Hand in hand, you and I)"
    );
}

#[test]
fn a_stretch_the_texts_own_lines_there_account_for_is_not_a_repeat() {
    // "Cherish the love" not matched where its source has it, and a
    // stretch heard that is it and the line after it: they were sung
    // earlier than the source says, not again.
    let text = lyrics(&[
        "Cherish the love",
        "Cherish the life we live",
        "Hold me close",
    ]);
    let written = Written::of(&text);
    let gap = words("Cherish the love, cherish the life we live");
    assert!(written.own_lines(&gap, &(0..1), 0));
    // Not unless its first line is heard there, and as much is.
    let later = words("Cherish the life we live, hold me close");
    assert!(!written.own_lines(&later, &(0..1), 0));
    assert!(!written.own_lines(&gap, &(0..1), 9));
    assert!(!written.own_lines(&gap, &(0..0), 0), "no own lines there");
}

#[test]
fn a_line_is_heard_by_most_of_its_words_in_a_row_not_one() {
    // "That's how Ruff Ryders roll" heard as "that's how rough riders roll".
    assert!(heard_as_line(5, &[(0, 4), (1, 5), (4, 8)]));
    assert!(
        !heard_as_line(5, &[(0, 4), (2, 7), (4, 9)]),
        "none in a row"
    );
    assert!(!heard_as_line(3, &[(1, 5)]), "a single word");
    assert!(
        !heard_as_line(3, &[(0, 4), (1, 5)]),
        "\"cherish the\" for \"Cherish the life\""
    );
    assert!(!heard_as_line(4, &[(0, 1), (1, 2)]), "half only");
    assert!(heard_as_line(2, &[(0, 1), (1, 2)]) && !heard_as_line(2, &[(1, 2)]));
    assert!(heard_as_line(1, &[(0, 7)]), "a line of one word, heard");
}

#[test]
fn recognised_neighbours_need_independent_local_support() {
    let line = |start: f64| {
        let mut l = Line::from_text("On the road");
        l.heard = Some(Heard {
            start,
            end: start + 3.,
            text: "on the road".into(),
        });
        l.words[2].confidence = 0.6;
        l.words[2].raw = Some((start + 2., start + 2.4));
        assert!(sureness(&l) < SURELY);
        l
    };
    let mut lines = [line(1.), line(4.)];
    assert_eq!(supported_pairs(&lines), [true, true]);
    lines[1].words[2].raw = Some((1., 2.));
    assert_eq!(supported_pairs(&lines), [false, false]);
    lines[1] = line(20.);
    assert_eq!(supported_pairs(&lines), [false, false]);
    lines[1] = line(4.);
    lines[1].heard.as_mut().unwrap().text = "on the bus".into();
    assert_eq!(supported_pairs(&lines), [false, false]);
}

#[test]
fn a_line_put_in_that_the_speech_model_does_not_hear_comes_out_again() {
    // "one", "two", "three" sung at 1, 3 and 5 s; "home" put in where the
    // recogniser heard it, at 7 s.
    let mut e = planted(500, &[], 0.9);
    for (k, word) in ["one", "two", "three"].iter().enumerate() {
        plant_at(&mut e, word, 50 + 100 * k, 0.95, 0.04);
    }
    let mut text = lyrics(&["one", "two", "three", "home"]);
    let heard = Heard {
        start: 6.5,
        end: 8.0,
        text: "home".into(),
    };
    text.lines[3].heard = Some(heard.clone());
    let timed = |e: &Emissions| {
        align(
            e,
            &text,
            &WAV2VEC2_960H,
            &CtcSettings::default(),
            &Hints::default(),
        )
    };
    // Not sung there: taken out, the stretch marked as words missing.
    let out = timed(&e).unwrap();
    assert_eq!(out.lines[3].missing(), Some(&heard));
    assert!(out.lines[..3].iter().all(|l| l.words[0].start.is_some()));
    // Sung there: kept, timed there.
    plant_at(&mut e, "home", 350, 0.95, 0.04);
    let out = timed(&e).unwrap();
    assert!(out.lines[3].is_put_in());
    let home = &out.lines[3].words[0];
    assert!((6.5..8.0).contains(&home.start.unwrap()), "{home:?}");
}
