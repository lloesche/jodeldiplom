//! The two steps' words and JSON, their answers read (fences, words
//! around them, slips mended; every failed check refused), and the scenes'
//! times; no model needed.

use serde_json::json;

use super::*;

/// A song of twelve lines over two minutes (words of our own).
pub(crate) fn song() -> Song {
    let words = [
        "I walked down to the harbour",
        "The boats were sleeping in the rain",
        "You came running with your coat undone",
        "And we laughed at the grey sky",
        "Carry me over the water",
        "Carry me home before the night",
        "My father mended nets all winter",
        "His hands were rough as rope",
        "Now the lighthouse turns for no one",
        "And the gulls have gone inland",
        "Carry me over the water",
        "Carry me home before the night",
    ];
    let lines = (words.iter().enumerate())
        .map(|(k, w)| Line {
            start: 8.0 + 9.0 * k as f64,
            end: 8.0 + 9.0 * k as f64 + 7.5,
            text: (*w).to_owned(),
        })
        .collect();
    Song {
        title: "Harbour Song".into(),
        artist: "The Example Band".into(),
        duration: 120.0,
        lines,
    }
}

/// Step 1's answer for [`song`], fenced and talked around as Gemma does.
pub(crate) const SPLIT: &str = "Here are the scenes:\n```json\n{\"scenes\": [{\"first_line\": 0}, {\"first_line\": 4}, {\"first_line\": 6}, {\"first_line\": 10}]}\n```\nEnjoy!";

/// Step 2's answer for [`SPLIT`]'s four scenes.
pub(crate) const BOARD: &str = "```json\n{\"prompts\": [\"A harbour in the rain, boats asleep at the quay\", \"Two friends laughing under a grey sky\", \"An old man mending fishing nets by a stove\", \"A lighthouse turning over an empty sea\"]}\n```";

/// Step 1 is the owner's words, then the song's lines numbered from 0
/// with its title and artist, no times.
#[test]
fn step_one_numbers_the_sung_lines() {
    let song = song();
    let words = ask::split(&song);
    assert!(words.starts_with(ask::SPLIT));
    let given: serde_json::Value =
        serde_json::from_str(&words[ask::SPLIT.len()..]).expect("JSON after the words");
    assert_eq!(given["title"], "Harbour Song");
    assert_eq!(given["artist"], "The Example Band");
    let lines = given["lines"].as_array().unwrap();
    assert_eq!(lines.len(), 12);
    assert_eq!(
        lines[0],
        json!({"n": 0, "text": "I walked down to the harbour"})
    );
    assert_eq!(lines[11]["n"], 11);
    assert!(
        !words.contains("8.0") && !words.contains("start"),
        "no times"
    );
}

/// Step 2 is the owner's words, then each scene numbered from 1 with its
/// lines, from its first to the next one's.
#[test]
fn step_two_gives_each_scene_its_lines() {
    let song = song();
    let words = ask::board(&song, &[0, 4, 6, 10]);
    assert!(words.starts_with(ask::BOARD));
    let given: serde_json::Value =
        serde_json::from_str(&words[ask::BOARD.len()..]).expect("JSON after the words");
    let scenes = given["scenes"].as_array().unwrap();
    assert_eq!(scenes.len(), 4);
    assert_eq!(scenes[0]["scene"], 1);
    assert_eq!(scenes[0]["lines"].as_array().unwrap().len(), 4);
    assert_eq!(
        scenes[1],
        json!({"scene": 2, "lines": ["Carry me over the water", "Carry me home before the night"]})
    );
    assert_eq!(
        scenes[3]["lines"].as_array().unwrap().len(),
        2,
        "to the end"
    );
}

/// An answer is read through its fences and the words around it, its
/// slips mended; a first scene after line 0 starts there all the same.
#[test]
fn answers_are_read_through_fences_and_junk() {
    assert_eq!(read_split(SPLIT, 12), Ok(vec![0, 4, 6, 10]));
    let slipped =
        "{scenes: [{\"first_line\": 2,}, {\"first_line\": \"5\"} {\"first_line\": 9}],} trailing";
    assert_eq!(read_split(slipped, 12), Ok(vec![0, 5, 9]));
    let floats =
        "{\"scenes\": [{\"first_line\": 0.0}, {\"first_line\": 4.0}, {\"first_line\": 6}]}";
    assert_eq!(read_split(floats, 12), Ok(vec![0, 4, 6]));
    let prompts = read_board(BOARD, 4).expect("four prompts");
    assert_eq!(prompts[3], "A lighthouse turning over an empty sea");
    let slipped = "Sure! {\"prompts\": [\"a quay\", \"a sky\",]}\nThat's all.";
    assert_eq!(
        read_board(slipped, 2),
        Ok(vec!["a quay".into(), "a sky".into()])
    );
}

/// Step 1 fails where its JSON is unreadable or cut off, there are no
/// scenes, a first line is out of range, not after the one before or no
/// number, or there are more than [`MOST_SCENES`].
#[test]
fn a_split_that_fails_a_check_is_refused() {
    let many: Vec<String> = (0..=MOST_SCENES)
        .map(|n| format!("{{\"first_line\": {n}}}"))
        .collect();
    let many = format!("{{\"scenes\": [{}]}}", many.join(", "));
    let cases = [
        ("no JSON here", "no JSON object"),
        ("{\"scenes\": [{\"first_line\": 0}, {\"first_li", "cut off"),
        ("{\"scenes\": []}", "no scenes"),
        ("{\"verses\": [0, 4]}", "no list of scenes"),
        (
            "{\"scenes\": [{\"first_line\": 0}, {\"first_line\": 40}]}",
            "past the song's",
        ),
        (
            "{\"scenes\": [{\"first_line\": 0}, {\"first_line\": 6}, {\"first_line\": 6}]}",
            "not after",
        ),
        (
            "{\"scenes\": [{\"first_line\": 0}, {\"first_line\": 6}, {\"first_line\": 3}]}",
            "not after",
        ),
        ("{\"scenes\": [{\"first_line\": -1}]}", "no number"),
        (
            "{\"scenes\": [{\"first_line\": 0}, {\"first_line\": 4.5}]}",
            "no number",
        ),
        (
            "{\"scenes\": [{\"first_line\": \"the chorus\"}]}",
            "no number",
        ),
        (many.as_str(), "more than 16"),
    ];
    for (answer, why) in cases {
        let refused = read_split(answer, 40).expect_err(answer);
        assert!(refused.contains(why), "{answer}: {refused}");
    }
    let sixteen: Vec<String> = (0..MOST_SCENES)
        .map(|n| format!("{{\"first_line\": {n}}}"))
        .collect();
    let sixteen = format!("{{\"scenes\": [{}]}}", sixteen.join(", "));
    assert_eq!(read_split(&sixteen, 40).map(|f| f.len()), Ok(MOST_SCENES));
}

/// Step 2 fails where its JSON is unreadable, a prompt is no text, or
/// there are fewer or more prompts than scenes.
#[test]
fn a_board_with_the_wrong_count_is_refused() {
    let three = "{\"prompts\": [\"a\", \"b\", \"c\"]}";
    assert_eq!(read_board(three, 3).map(|p| p.len()), Ok(3));
    for (answer, scenes, why) in [
        (three, 4, "3 prompts for 4 scenes"),
        (three, 2, "3 prompts for 2 scenes"),
        ("{\"prompts\": [\"a\", 7]}", 2, "no text"),
        ("{\"prompts\": [\"a\", \"  \"]}", 2, "no text"),
        ("{\"prompts\": [\"a\", \"b", 2, "cut off"),
        ("I cannot do that.", 2, "no JSON object"),
    ] {
        let refused = read_board(answer, scenes).expect_err(answer);
        assert!(refused.contains(why), "{answer}: {refused}");
    }
}

/// Each scene spans from its first line's start to the next scene's: the
/// first from the song's start, the last to its end.
#[test]
fn first_lines_map_to_times() {
    let mut song = song();
    let prompts: Vec<String> = ["a", "b", "c", "d"].map(String::from).to_vec();
    let plan = plan(&[0, 4, 6, 10], prompts);
    assert_eq!(
        spans(&song, &plan),
        [(0.0, 44.0), (44.0, 62.0), (62.0, 98.0), (98.0, 120.0)]
    );
    assert_eq!(plan.scenes[2].prompt, "c");
    assert_eq!(Plan::from_json(&plan.to_json()), Ok(plan.clone()));
    // The song's times as they are now: its lines timed again, the plan's
    // scenes move with them.
    for line in &mut song.lines {
        line.start += 1.5;
    }
    assert_eq!(spans(&song, &plan)[1], (45.5, 63.5));
}

/// The timer wrote out a chorus the text sang once (lines 4 and 5 again
/// after line 5): each scene's first line is found among the timed lines by
/// its words, in order, so the scenes after the repeat start where their
/// lines are sung now, not where their numbers fall.
#[test]
fn spans_follow_inserted_repeats() {
    let text = song();
    let then: Vec<String> = text.lines.iter().map(|l| l.text.clone()).collect();
    let prompts: Vec<String> = ["a", "b", "c", "d"].map(String::from).to_vec();
    let plan = plan(&[0, 4, 6, 10], prompts);
    let mut timed = text.clone();
    let repeat: Vec<Line> = timed.lines[4..6].to_vec();
    timed.lines.splice(6..6, repeat);
    for (k, line) in timed.lines.iter_mut().enumerate() {
        line.start = 8.0 + 9.0 * k as f64;
        line.end = line.start + 7.5;
    }
    timed.duration = 140.0;
    // Line 6 of the text is line 8 sung, line 10 is 12.
    assert_eq!(
        spans_onto(&timed, &plan, &then),
        [(0.0, 44.0), (44.0, 80.0), (80.0, 116.0), (116.0, 140.0)]
    );
    // By number alone, the third scene would start on the repeat.
    assert_eq!(spans(&timed, &plan)[2].0, 62.0);
    // The same lines: as by number.
    assert_eq!(spans_onto(&text, &plan, &then), spans(&text, &plan));
}
/// A picture's prompt is the house style's word and Gemma's prompt,
/// nothing else.
#[test]
fn a_picture_is_the_trigger_and_the_prompt() {
    assert_eq!(picture(" A quay at dusk. "), "jdfelt. A quay at dusk.");
}
