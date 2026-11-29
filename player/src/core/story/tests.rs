//! The plan's forgiving reading on good and broken answers (every slip
//! mended and said, what needs judgement asked, the nearest valid choice
//! where it is not answered), the prompt (a snapshot, every count it asks
//! for, the most scenes never said), the streamed prose and the song as
//! the plan is made from it; no model needed.

use serde_json::Value;

use super::check::{read, text_word, Read, NOTHING};
use super::follow::What;
use super::prompt::prompt;
use super::prose::Prose;
use super::reading::Reading;
use super::rules::{self, COUNTS, MOST_SCENES};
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
        album: "Grey Water".into(),
        tags: vec![("date".into(), "1994".into())],
        duration: 120.0,
        lines,
    }
}

/// A reading of [`song`] as the model writes it: three sentences, then
/// its JSON (a Story: its three people are its cast, its world real).
pub(crate) const READING: &str = r#"The singer remembers a harbour and a father's lost trade. She speaks to an old friend. It is a story song.
```json
{"about": "A woman looks back on the harbour town she left and the father whose work died with it.",
 "category": "Story", "second": "Inner weather", "category_why": "People and events over years.",
 "who": ["the narrator walking down to the harbour", "a friend running with his coat undone", "the father mending nets all winter"],
 "world": ["the harbour", "the quay"],
 "images": ["boats asleep in the rain", "the lighthouse turning for no one"],
 "arc": "warm memory to an empty town",
 "override": {"cast": null, "world": null, "why": null}}
```"#;

/// [`READING`] as read.
pub(crate) fn story() -> Reading {
    let mut notes = Vec::new();
    let read = reading::read(READING, &mut notes);
    assert!(notes.is_empty(), "{notes:?}");
    read
}

/// [`story`] as another kind, its switches that kind's defaults (its
/// people the first of [`READING`]'s for one person, none for no cast).
pub(crate) fn read_as(category: reading::Category) -> Reading {
    let (cast, world) = category.defaults();
    let mut read = story();
    read.category = category;
    read.second = None;
    (read.cast, read.world) = (cast, world);
    read.people = match cast {
        reading::Cast::People => read.who.clone(),
        reading::Cast::OnePerson => read.who[..1].to_vec(),
        reading::Cast::Nobody => Vec::new(),
    };
    read
}

/// A good answer for [`song`] after [`READING`], fenced as the model
/// writes it: its second chorus shows the first again.
pub(crate) const GOOD: &str = r##"```json
{"people": {"who": "fishing families", "heritage": "Breton", "skin": "weathered light"},
 "characters": [{"name": "narrator", "looks": "Woman, late 20s, slender, long dark hair, light olive skin, yellow raincoat"},
                {"name": "friend", "looks": "Man, late 20s, tall, curly red hair, pale freckled skin, open navy coat"},
                {"name": "father", "looks": "Man, 60s, broad, grey beard, weathered tan skin, wool sweater"}],
 "scenes": [
  {"first_line": 0, "section": "verse 1", "focal": "a small stone harbour of moored fishing boats", "size": "fills the frame", "motifs": ["rain on the quay", "coiled ropes"], "shot": "wide", "characters": ["narrator"], "prompt": "A small stone harbour in steady rain at dusk, narrator walking along the quay, moored fishing boats in the foreground, hills behind"},
  {"first_line": 2, "section": "verse 1", "focal": "a rain-soaked quay with puddles", "size": "half the frame", "motifs": ["an open coat", "low clouds"], "shot": "medium", "characters": ["narrator", "friend"], "prompt": "Rain-soaked quay in the afternoon, friend running toward narrator with his coat open, both laughing, puddles in front, low clouds over the sea"},
  {"first_line": 4, "section": "chorus", "focal": "a small rowing boat on the open sea", "size": "small in a vast space", "motifs": ["distant harbour lights", "waves"], "shot": "wide", "characters": [], "prompt": "Wide dark sea at nightfall, a small rowing boat crossing toward distant lights, waves in the foreground, a fading sky above"},
  {"first_line": 6, "section": "verse 2", "focal": "rough hands mending a fishing net", "size": "fills the frame", "motifs": ["coils of rope", "a frosted window"], "shot": "close-up", "characters": ["father"], "prompt": "Close view of father's rough hands mending a fishing net by lamplight in winter, coils of rope in front, a frosted window behind"},
  {"first_line": 8, "section": "verse 2", "focal": "a lonely lighthouse on a rocky point", "size": "a third", "motifs": ["its beam", "rocks"], "shot": "medium", "characters": [], "prompt": "Lonely lighthouse on a rocky point at night, its beam sweeping over empty water, rocks in the foreground, clouds drifting behind"},
  {"first_line": 10, "section": "chorus", "same_as": 4}
 ]}
```"##;
/// [`GOOD`] with its narrator near (a medium shot, a close-up of her
/// face) in three of its five scenes drawn.
pub(crate) fn posed() -> String {
    GOOD.replacen(
        "\"shot\": \"wide\", \"characters\": [], \"prompt\": \"Wide dark sea",
        "\"shot\": \"medium\", \"characters\": [\"narrator\"], \"prompt\": \"Wide dark sea",
        1,
    )
    .replacen(
        "a small rowing boat crossing",
        "narrator rowing a small boat",
        1,
    )
    .replacen(
        "\"shot\": \"medium\", \"characters\": [], \"prompt\": \"Lonely lighthouse on",
        "\"shot\": \"close-up\", \"characters\": [\"narrator\"], \"prompt\": \"narrator's face lit by a lonely lighthouse on",
        1,
    )
}

/// [`GOOD`] with `from` replaced by `to` (which must be there).
fn bad(from: &str, to: &str) -> String {
    assert!(GOOD.contains(from), "{from}");
    GOOD.replacen(from, to, 1)
}

/// `answer` read for [`song`] after [`READING`], which must hold
/// something to draw.
pub(crate) fn reading(answer: &str) -> Read {
    read(answer, &song(), &story(), None).expect("something to draw")
}

/// The plan `read` makes with `answers` to its questions (none: none
/// answered), and what was mended and asked.
fn settled(mut read: Read, answers: &[Value]) -> (Plan, Vec<String>) {
    let questions = read.questions();
    let answers: Vec<Option<Value>> = answers.iter().cloned().map(Some).collect();
    read.settle(&questions, &answers);
    read.plan()
}

/// The plan of `answer` for [`song`], its questions answered by none:
/// the nearest valid choices.
pub(crate) fn planned(answer: &str) -> Plan {
    settled(reading(answer), &[]).0
}

/// The plan of `answer` and what was mended, its questions not answered.
fn mended(answer: &str) -> (Plan, Vec<String>) {
    settled(reading(answer), &[])
}

/// Whether one of `notes` says `said`.
fn says(notes: &[String], said: &str) -> bool {
    notes.iter().any(|n| n.contains(said))
}

/// What `answer`'s questions settle.
fn asked(answer: &str) -> Vec<What> {
    reading(answer)
        .questions()
        .into_iter()
        .map(|q| q.what)
        .collect()
}

/// A good answer is read whole, nothing mended or asked: its characters,
/// its scenes from their first lines alone (each to the next one's start;
/// the first from the song's start, the last to its end), the chorus that
/// comes back showing the first one again; kept and read back the same.
#[test]
fn a_good_answer_is_read_and_its_scenes_timed() {
    let read = reading(GOOD);
    assert!(read.notes.is_empty(), "{:?}", read.notes);
    // Only how the chorus that comes back was read is said.
    assert!(read.questions().is_empty());
    let (plan, notes) = mended(GOOD);
    assert_eq!(
        notes,
        ["read: scene 5 shows scene 2 again (same_as 4 read as a line of it)"]
    );
    assert_eq!(plan.characters.len(), 3);
    assert_eq!(plan.scenes.len(), 6);
    let lines: Vec<(usize, usize)> = plan
        .scenes
        .iter()
        .map(|s| (s.first_line, s.last_line))
        .collect();
    assert_eq!(lines, [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]);
    let spans: Vec<(f64, f64)> = plan.scenes.iter().map(|s| (s.from, s.to)).collect();
    assert_eq!(spans[0], (0.0, 26.0));
    assert_eq!(spans[1], (26.0, 44.0));
    assert_eq!(spans[5], (98.0, 120.0));
    let again: Vec<Option<usize>> = plan.scenes.iter().map(|s| s.same_as).collect();
    assert_eq!(again, [None, None, None, None, None, Some(2)]);
    assert_eq!(plan.scenes[3].shot, Shot::CloseUp);
    let two = &plan.scenes[2];
    assert_eq!(
        (two.focal.as_str(), two.size.as_str(), two.motifs.len()),
        (
            "a small rowing boat on the open sea",
            "small in a vast space",
            2
        )
    );
    assert_eq!(plan.reading, story());
    assert_eq!(Plan::from_json(&plan.to_json()), Ok(plan));
}

/// Only an answer with nothing to draw is refused: no JSON object, or no
/// scene in it.
#[test]
fn only_an_answer_with_nothing_to_draw_is_refused() {
    for answer in [
        "I would rather not.",
        "{\"about\": \"a story\"}",
        "{\"scenes\": [\"one\", 2]}",
    ] {
        let refused = read(answer, &song(), &story(), None).expect_err(answer);
        assert!(refused.why.starts_with(NOTHING), "{}", refused.why);
    }
}

/// Each slip a small model makes is mended and said, nothing usable
/// thrown away, the plan taken.
#[test]
fn every_slip_is_mended_and_said() {
    let seven: Vec<String> = (0..7)
        .map(|k| format!("{{\"name\": \"person {k}\", \"looks\": \"Someone\"}}"))
        .collect();
    let characters =
        &GOOD[GOOD.find("[{\"name\"").unwrap()..GOOD.find("],\n \"scenes\"").unwrap() + 1];
    let cases: Vec<(String, &str)> = vec![
        // The JSON.
        (
            bad(
                "\"size\": \"fills the frame\",",
                "\"size\": \"fills the frame\",,",
            ),
            "a comma too many",
        ),
        (
            bad("\"coiled ropes\"]", "\"coiled ropes\",]"),
            "a comma too many",
        ),
        (
            bad(
                "a small rowing boat on the open sea",
                "a small \"rowing\" boat on the open sea",
            ),
            "a quote inside a string",
        ),
        (
            bad(
                "\n \"characters\": [",
                "\n \"stroy\": \"x\", \"characters\": [",
            ),
            "field \"stroy\" is not asked for",
        ),
        (
            bad(
                "\"shot\": \"wide\"",
                "\"shot\": \"wide\", \"shot\": \"medium\"",
            ),
            "the field \"shot\" twice",
        ),
        (
            bad("\"first_line\": 0,", "\"first_line\": 0, \"from\": 3,"),
            "field \"from\" is not asked for",
        ),
        // The characters.
        (
            bad(characters, &format!("[{}]", seven.join(", "))),
            "7 characters: the first 6 kept",
        ),
        (
            bad("{\"name\": \"father\"", "{\"name\": \"Father\""),
            "the character \"Father\" named \"father\"",
        ),
        (
            bad("{\"name\": \"father\"", "{\"name\": \"friend\""),
            "two characters named \"friend\": the first kept",
        ),
        (
            bad("[\"father\"]", "[\"mother\"]"),
            "names \"mother\", whom no one described: the name dropped",
        ),
        // The scenes.
        (
            bad("\"shot\": \"wide\"", "\"shot\": \"aerial\""),
            "the shot \"aerial\" taken as \"wide\"",
        ),
        (
            bad("\"shot\": \"close-up\"", "\"shot\": \"extreme close up\""),
            "taken as \"close-up\"",
        ),
        (
            bad("\"first_line\": 0,", "\"first_line\": 1,"),
            "the first scene starts at line 0",
        ),
        // The art the prompt once asked for.
        (
            bad(
                "\n ]}",
                "\n ], \"art\": {\"palette\": [\"#3a4a5a\"], \"why\": \"rain\"}}",
            ),
            "the answer's field \"art\" is not asked for: left out",
        ),
    ];
    for (answer, said) in cases {
        let (plan, notes) = mended(&answer);
        assert!(says(&notes, said), "{said:?} not in {notes:?}");
        assert_eq!(plan.scenes.len(), 6, "{said}: every scene kept");
    }
    // A name twice in a scene is named once.
    let (plan, _) = mended(&bad(
        "[\"narrator\", \"friend\"]",
        "[\"narrator\", \"Narrator\", \"friend\"]",
    ));
    assert_eq!(plan.scenes[1].characters, ["narrator", "friend"]);
    // A real slip: a name written with an underscore (the model's answer
    // was refused twice for it before).
    let (plan, notes) = mended(
        &bad("\"father\", \"looks\"", "\"father_mending\", \"looks\"")
            .replacen("[\"father\"]", "[\"father_mending\"]", 1)
            .replacen("view of father's", "view of father_mending's", 1),
    );
    assert!(
        says(
            &notes,
            "the character \"father_mending\" named \"father mending\""
        ),
        "{notes:?}"
    );
    assert_eq!(plan.scenes[3].characters, ["father mending"]);
}

/// A crowd is never a character (it would be one portrait): it stays in
/// the scenes' prompts; a character who is none of the reading's people,
/// or seen in no scene drawn, has no portrait either.
#[test]
fn a_group_or_a_character_never_seen_is_no_portrait() {
    let father = "{\"name\": \"father\", \"looks\": \"Man, 60s, broad, grey beard, weathered tan skin, wool sweater\"}";
    let crowd = bad(
        father,
        &format!("{father}, {{\"name\": \"the crowd\", \"looks\": \"Dozens of dancers\"}}, {{\"name\": \"cat\", \"looks\": \"A black cat\"}}"),
    )
    .replacen("\"characters\": []", "\"characters\": [\"the crowd\"]", 1);
    let (plan, notes) = mended(&crowd);
    assert!(
        says(
            &notes,
            "the character \"the crowd\" is a group, no portrait"
        ),
        "{notes:?}"
    );
    assert!(
        says(
            &notes,
            "the character \"cat\" is none of the reading's cast (\"people\"): left out"
        ),
        "{notes:?}"
    );
    let names: Vec<&str> = plan.characters.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["narrator", "friend", "father"]);
    assert!(plan.scenes[2].characters.is_empty());
    let unseen = bad("[\"father\"]", "[]").replacen("father's rough hands", "rough hands", 1);
    let (plan, notes) = mended(&unseen);
    assert!(
        says(
            &notes,
            "the character \"father\" is seen in no scene drawn: left out"
        ),
        "{notes:?}"
    );
    assert_eq!(plan.characters.len(), 2);
}

/// The reading's switches decide who recurs, and the answer never adds
/// anyone, by who they are: no cast keeps no character (no portrait, no
/// scene's cast, no looks asked in the prompt); one person keeps the
/// reading's person (the father, not the narrator the answer led with), or
/// where no name is in that person's words the first character not the
/// singer, taken as them; a cast of people keeps the reading's people and
/// the narrator, never another; a cast's looks that say no skin tone are
/// asked again, the answer taken where it says one.
#[test]
fn the_cast_comes_from_the_switches_and_is_never_added() {
    use reading::Category;
    let nobody = read_as(Category::Address);
    let (plan, notes) = settled(read(GOOD, &song(), &nobody, None).unwrap(), &[]);
    assert!(plan.characters.is_empty(), "{notes:?}");
    assert!(plan.scenes.iter().all(|s| s.characters.is_empty()));
    assert!(says(
        &notes,
        "the character \"narrator\" is none of the reading's cast (\"none\"): left out"
    ));
    assert!(pictures::pictures(&plan).portraits.is_empty());
    let words = prompt(&song(), &nobody, &[], None);
    assert!(!words.contains("\"characters\"") && !words.contains("Every character's looks"));
    assert!(words.contains("Cast: none: no recurring people"));
    let names = |read: &Reading| -> Vec<String> {
        let (plan, _) = settled(super::check::read(GOOD, &song(), read, None).unwrap(), &[]);
        plan.characters.into_iter().map(|c| c.name).collect()
    };
    let mut jolene = read_as(Category::Portrait);
    jolene.people = vec!["the father mending nets all winter".into()];
    assert_eq!(names(&jolene), ["father"], "the reading's person");
    jolene.people = vec!["a stranger on the pier".into()];
    let mut notes = Vec::new();
    let held = super::check::cast_of(reading(GOOD).plan().0.characters, &jolene, &mut notes);
    assert_eq!(held.len(), 1);
    assert_eq!(held[0].name, "friend", "the first not the singer");
    assert!(
        says(&notes, "\"friend\" taken as the reading's person"),
        "{notes:?}"
    );
    // A cast of people: the reading's people and the narrator, no stranger.
    let stranger = bad(
        "{\"name\": \"father\"",
        "{\"name\": \"stranger\", \"looks\": \"Man, 40s, dark skin\"}, {\"name\": \"father\"",
    );
    let (plan, notes) = mended(&stranger);
    let kept: Vec<&str> = plan.characters.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(kept, ["narrator", "friend", "father"]);
    assert!(
        says(&notes, "\"stranger\" is none of the reading's cast"),
        "{notes:?}"
    );
    // Looks with no skin tone: asked, and the answer taken where it says one.
    let pale = bad("light olive skin, ", "");
    assert_eq!(asked(&pale), [What::Looks { character: 0 }]);
    let answers = [Value::from(
        "Woman, late 20s, slender, long dark hair, light brown skin, Moroccan, yellow raincoat",
    )];
    let (plan, notes) = settled(reading(&pale), &answers);
    assert!(
        plan.characters[0].looks.contains("light brown skin"),
        "{notes:?}"
    );
    let (plan, _) = settled(reading(&pale), &[Value::from("a woman")]);
    assert_eq!(
        plan.characters[0].looks,
        "Woman, late 20s, slender, long dark hair, yellow raincoat"
    );
}

/// A scene's prompt keeps only what can be seen and nothing written: a
/// clause of a feeling or an idea (a motif, a theme), of a thing that
/// carries writing or of quoted words, left out (a list of adjectives one phrase with it and its noun, a
/// clause before or after it kept, no sentence cut after "St." or "Mr.", "Hope Street" a name),
/// colour words taken out (said); one with nothing seen left is drawn
/// from its focal element, size and motifs.
#[test]
fn a_prompt_keeps_only_what_can_be_seen() {
    let cases = [
        (
            "A tall lighthouse on a cliff. It evokes a sense of longing! Waves below, a deep red \
             sky. The passage of time is felt. Gulls over the rocks, creating a sense of awe.",
            "A tall lighthouse on a cliff. Waves below, a sky. Gulls over the rocks.",
        ),
        (
            "A ship on the sea, its sails torn, casting a heavy, melancholy shadow.",
            "A ship on the sea, its sails torn.",
        ),
        (
            "A ship on the sea, casting a heavy, dark, melancholy shadow.",
            "A ship on the sea.",
        ),
        (
            "Mist on the bay, gulls evoking longing.",
            "Mist on the bay.",
        ),
        (
            "Mist on the bay, evoking longing, gulls over the rocks.",
            "Mist on the bay, gulls over the rocks.",
        ),
        (
            "A tram on St. Louis Avenue, Mr. Jones waving at the corner.",
            "A tram on St. Louis Avenue, Mr. Jones waving at the corner.",
        ),
        (
            "A rainy night on Hope Street, puddles on the cobbles.",
            "A rainy night on Hope Street, puddles on the cobbles.",
        ),
        (
            "A crowded square, a billboard of a smiling woman, pigeons on the cobbles.",
            "A crowded square, pigeons on the cobbles.",
        ),
        (
            "A flickering neon sign above the bar. Dancers under a mirror ball.",
            "Dancers under a mirror ball.",
        ),
        // Quoted words, a lyric's, are drawn as writing: their clause goes;
        // an apostrophe (a possessive, an elision, a decade) is no quote.
        (
            "Surrounded by the activity of the street. Motifs of 'shut 'em down' and 'Ruff \
             Ryders' roll' are visible in the surrounding crowd.",
            "Surrounded by the activity of the street.",
        ),
        (
            "A wet street, a car with \"Ruff Ryders\" sprayed on its door, puddles on the \
             cobbles, a crowd chanting “go”.",
            "A wet street, puddles on the cobbles.",
        ),
        // A motif or a theme is an idea: its clause goes.
        (
            "A Ruff Ryders roll on a street corner, with motifs of Ruff Ryders roll visible. The \
             theme of loyalty fills the street. Kids on bikes by the kerb.",
            "A Ruff Ryders roll on a street corner. Kids on bikes by the kerb.",
        ),
        (
            "Kids who beat 'em up in a rock 'n' roll arcade, a '70s jukebox, the Ryders' bikes \
             and a man's coat.",
            "Kids who beat 'em up in a rock 'n' roll arcade, a '70s jukebox, the Ryders' bikes \
             and a man's coat.",
        ),
    ];
    for (prompt, want) in cases {
        assert_eq!(super::check::visible(prompt).0, want, "{prompt}");
    }
    let felt = bad(
        "clouds drifting behind\"",
        "clouds drifting behind. The scene conveys deep loneliness.\"",
    );
    let (plan, notes) = mended(&felt);
    assert!(!plan.scenes[4].prompt.contains("loneliness"));
    assert!(
        says(&notes, "scene 4's prompt says what cannot be seen"),
        "{notes:?}"
    );
    // The world behind the focal element is a sentence of its own after
    // the prompt.
    let world = bad(
        "a fading sky above\"",
        "a fading sky above\", \"world\": \"tiny fishing villages along the shore, gulls over the waves\"",
    );
    let (plan, _) = mended(&world);
    assert!(plan.scenes[2].prompt.ends_with(
        "a fading sky above. Tiny fishing villages along the shore, gulls over the waves."
    ));
    let empty = bad(
        "Lonely lighthouse on a rocky point at night, its beam sweeping over empty water, rocks in the foreground, clouds drifting behind",
        "A symbol of hope.",
    );
    let (plan, _) = mended(&empty);
    assert_eq!(
        plan.scenes[4].prompt,
        "a lonely lighthouse on a rocky point, a third, its beam, rocks"
    );
}

/// The scenes' lines come from their first lines alone: the first scene
/// from line 0; those going up in order (the most of them) stand; one out
/// of order, out of the song or with none is asked where it starts,
/// between the scenes around it (else, not answered, put where it fits
/// nearest); one with no line left between them is left out, its lines
/// shown by the scene before; every line in one scene.
#[test]
fn the_scenes_lines_come_from_their_first_lines_alone() {
    // Scene 3 starts at line 40 (out of the song), scene 4 at 3 (out of
    // order): asked, from 5 to 7 and 7 to 9.
    let misplaced = bad("\"first_line\": 6,", "\"first_line\": 40,").replacen(
        "\"first_line\": 8,",
        "\"first_line\": 3,",
        1,
    );
    let starts: Vec<What> = asked(&misplaced);
    assert_eq!(
        starts,
        [
            What::Start {
                scene: 3,
                lo: 5,
                hi: 8
            },
            What::Start {
                scene: 4,
                lo: 6,
                hi: 9
            },
        ]
    );
    let (plan, notes) = settled(reading(&misplaced), &[Value::from(6), Value::from(8)]);
    let lines: Vec<(usize, usize)> = plan
        .scenes
        .iter()
        .map(|s| (s.first_line, s.last_line))
        .collect();
    assert_eq!(lines, [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]);
    assert!(
        says(&notes, "scene 3 starts at line 6, as answered"),
        "{notes:?}"
    );
    // Not answered (or answered wrong): the nearest, each after the one
    // before.
    let (plan, notes) = settled(reading(&misplaced), &[Value::from(99), Value::from("soon")]);
    let firsts: Vec<usize> = plan.scenes.iter().map(|s| s.first_line).collect();
    assert_eq!(firsts, [0, 2, 4, 8, 9, 10]);
    assert!(says(&notes, "(the nearest; answered 99)"), "{notes:?}");
    // A scene with no line left between two that stand: left out, the
    // one before showing its lines.
    let crowded = bad("\"first_line\": 4,", "\"first_line\": 2,").replacen(
        "\"first_line\": 6,",
        "\"first_line\": 3,",
        1,
    );
    let (plan, notes) = mended(&crowded);
    assert!(
        says(
            &notes,
            "fits nowhere between the scenes around it: left out"
        ),
        "{notes:?}"
    );
    let lines: Vec<(usize, usize)> = plan
        .scenes
        .iter()
        .map(|s| (s.first_line, s.last_line))
        .collect();
    assert_eq!(lines, [(0, 1), (2, 2), (3, 7), (8, 9), (10, 11)]);
    // The first line read from a string, or a range of lines.
    let written = bad("\"first_line\": 2,", "\"lines\": \"2-3\",").replacen(
        "\"first_line\": 4,",
        "\"first_line\": \"4\",",
        1,
    );
    let (plan, _) = mended(&written);
    assert_eq!(plan.scenes[1].first_line, 2);
    assert_eq!(plan.scenes[2].first_line, 4);
}

/// First lines written by the clock (two or more past the song's last
/// line, within its length) are read as seconds: each the line starting
/// nearest that time, the scene shown again too; said.
#[test]
fn first_lines_written_by_the_clock_are_read_as_seconds() {
    let clocked = bad("\"first_line\": 2,", "\"first_line\": 26,")
        .replacen("\"first_line\": 4,", "\"first_line\": 44,", 1)
        .replacen("\"first_line\": 6,", "\"first_line\": 62,", 1)
        .replacen("\"first_line\": 8,", "\"first_line\": 81,", 1)
        .replacen(
            "\"first_line\": 10, \"section\": \"chorus\", \"same_as\": 4",
            "\"first_line\": 98, \"section\": \"chorus\", \"same_as\": 44",
            1,
        );
    assert!(asked(&clocked).is_empty());
    let (plan, notes) = mended(&clocked);
    let lines: Vec<(usize, usize)> = plan
        .scenes
        .iter()
        .map(|s| (s.first_line, s.last_line))
        .collect();
    assert_eq!(lines, [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]);
    assert_eq!(plan.scenes[5].same_as, Some(2));
    assert!(
        says(
            &notes,
            "the scenes' first lines read as seconds (26 is no line"
        ),
        "{notes:?}"
    );
}

/// First lines written as minutes:seconds, as the prompt tells the times
/// (never read as the line of their first figures), are the lines sung
/// then, the scene shown again too; said.
#[test]
fn first_lines_written_as_minutes_and_seconds_are_read_as_times() {
    let timed = bad("\"first_line\": 2,", "\"first_line\": \"0:26\",")
        .replacen("\"first_line\": 4,", "\"first_line\": \"0:44\",", 1)
        .replacen("\"first_line\": 6,", "\"first_line\": \"1:02\",", 1)
        .replacen("\"first_line\": 8,", "\"first_line\": \"1:21\",", 1)
        .replacen(
            "\"first_line\": 10, \"section\": \"chorus\", \"same_as\": 4",
            "\"first_line\": \"1:38\", \"section\": \"chorus\", \"same_as\": \"0:44\"",
            1,
        );
    assert!(asked(&timed).is_empty());
    let (plan, notes) = mended(&timed);
    let lines: Vec<(usize, usize)> = plan
        .scenes
        .iter()
        .map(|s| (s.first_line, s.last_line))
        .collect();
    assert_eq!(lines, [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]);
    assert_eq!(plan.scenes[5].same_as, Some(2));
    assert!(
        says(
            &notes,
            "first lines written as minutes:seconds read as the lines sung then: 26 s line 2"
        ),
        "{notes:?}"
    );
}

/// Two first lines past the song's last line in a plan by lines (its last
/// scenes overshoot) are asked where they start, not read as seconds: the
/// plan stands as lines.
#[test]
fn two_stray_first_lines_past_the_end_are_asked_not_read_as_seconds() {
    let miscounted = bad("\"first_line\": 8,", "\"first_line\": 14,").replacen(
        "\"first_line\": 10,",
        "\"first_line\": 16,",
        1,
    );
    let starts = asked(&miscounted);
    assert!(
        starts
            .iter()
            .any(|w| matches!(w, What::Start { scene: 4, .. })),
        "{starts:?}"
    );
    let (plan, notes) = mended(&miscounted);
    assert!(!says(&notes, "read as seconds"), "{notes:?}");
    let firsts: Vec<usize> = plan.scenes.iter().map(|s| s.first_line).collect();
    assert_eq!(firsts[..4], [0, 2, 4, 6]);
}

/// The model decides how many scenes: one is enough (it shows the whole
/// song), and those past the most are merged into the last kept, which
/// shows on to the song's end.
#[test]
fn a_plan_has_one_scene_or_more_and_at_most_its_ceiling() {
    let mut long = song();
    long.duration = 600.0;
    long.lines = (0..60)
        .map(|k| Line {
            start: 5.0 + 9.0 * k as f64,
            end: 5.0 + 9.0 * k as f64 + 8.0,
            text: format!("line {k}"),
        })
        .collect();
    let scene = |k: usize| {
        format!("{{\"first_line\": {}, \"focal\": \"s\", \"prompt\": \"a field of wheat at noon {k}\"}}", 2 * k)
    };
    let all: Vec<String> = (0..25).map(scene).collect();
    let answer = format!("{{\"scenes\": [{}]}}", all.join(", "));
    let mut read = read(&answer, &long, &story(), None).unwrap();
    assert!(says(
        &read.notes,
        "25 scenes: those past the 20th merged into it"
    ));
    let questions = read.questions();
    read.settle(&questions, &[]);
    let plan = read.plan().0;
    assert_eq!(plan.scenes.len(), MOST_SCENES);
    let last = plan.scenes.last().unwrap();
    assert_eq!((last.first_line, last.last_line, last.to), (38, 59, 600.0));
    // One scene.
    let one = "{\"scenes\": [{\"first_line\": 0, \"prompt\": \"a harbour in the rain at dusk\"}]}";
    let plan = planned(one);
    assert_eq!(plan.scenes.len(), 1);
    assert_eq!(
        (
            plan.scenes[0].from,
            plan.scenes[0].to,
            plan.scenes[0].last_line
        ),
        (0.0, 120.0, 11)
    );
}

/// A scene shown again draws nothing new: it names a line of an earlier
/// scene (its first or any other); one naming no scene before it is
/// asked which (or none), and not answered is drawn anew where it has a
/// prompt, else shows the nearest earlier scene of its section.
#[test]
fn a_scene_shown_again_draws_nothing_new() {
    let (plan, _) = mended(&bad("\"same_as\": 4", "\"same_as\": 5"));
    assert_eq!(plan.scenes[5].same_as, Some(2), "a line inside the chorus");
    let later = bad("\"same_as\": 4", "\"same_as\": 11");
    assert_eq!(asked(&later), [What::Again { scene: 5 }]);
    let (plan, notes) = settled(reading(&later), &[Value::from(4)]);
    assert_eq!(plan.scenes[5].same_as, Some(2));
    assert!(
        says(&notes, "scene 5 shows scene 2 again, as answered"),
        "{notes:?}"
    );
    // Not answered: no prompt of its own, so it shows the earlier chorus.
    let (plan, notes) = mended(&later);
    assert_eq!(plan.scenes[5].same_as, Some(2), "{notes:?}");
    // Answered null, with a prompt of its own: drawn anew.
    let own = bad(
        "\"same_as\": 4}",
        "\"same_as\": 11, \"prompt\": \"the open sea at dawn, a gull over the waves\"}",
    );
    let (plan, _) = settled(reading(&own), &[Value::Null]);
    assert_eq!(plan.scenes[5].same_as, None);
    assert_eq!(pictures::pictures(&plan).scenes.len(), 6);
}

/// The real slips of the review and the runs: `same_as` written as the
/// earlier scene's place among the scenes ("Suddenly I See": its chorus
/// named scene 4, read as line 4, a pre-chorus) is read as a place where
/// only that is of its section; a first line written "line 4" is read.
#[test]
fn a_slip_is_read_as_it_was_meant_or_left_out() {
    let by_place = bad("\"same_as\": 4", "\"same_as\": 2");
    let (plan, notes) = mended(&by_place);
    assert_eq!(plan.scenes[5].same_as, Some(2), "{notes:?}");
    assert!(
        says(
            &notes,
            "same_as 2 read as its place among the scenes, of the same section"
        ),
        "{notes:?}"
    );
    let (plan, _) = mended(&bad("\"first_line\": 4,", "\"first_line\": \"line 4\","));
    assert_eq!(plan.scenes[2].first_line, 4);
    // Yes in any case and form.
    let twice = bad(
        "{\"first_line\": 10, \"section\": \"chorus\", \"same_as\": 4}",
        "{\"first_line\": 10, \"section\": \"chorus\", \"prompt\": \"A dark sea at night under a thin moon\"}",
    );
    for yes in [
        Value::from("Yes"),
        Value::from("TRUE"),
        Value::from(1),
        Value::from(4),
    ] {
        let (plan, _) = settled(reading(&twice), std::slice::from_ref(&yes));
        assert_eq!(plan.scenes[5].same_as, Some(2), "{yes}");
    }
    let (plan, _) = settled(reading(&twice), &[Value::from("No")]);
    assert_eq!(plan.scenes[5].same_as, None);
}

/// Where the follow-up asks anyway, a scene of the very words of an
/// earlier one drawn anew is asked whether it shows that one again; not
/// asked for itself alone.
#[test]
fn a_chorus_drawn_twice_is_asked_whether_it_shows_the_first_again() {
    let twice = bad(
        "{\"first_line\": 10, \"section\": \"chorus\", \"same_as\": 4}",
        "{\"first_line\": 10, \"section\": \"chorus\", \"shot\": \"wide\", \"focal\": \"the sea again\", \"prompt\": \"A dark sea at night under a thin moon, a ship far out, waves in front\"}",
    );
    assert_eq!(
        asked(&twice),
        [What::Reuse {
            scene: 5,
            earlier: 2
        }],
        "asked by itself"
    );
    let both = twice.replacen("pale freckled skin, ", "freckles, ", 1);
    assert_eq!(
        asked(&both),
        [
            What::Looks { character: 1 },
            What::Reuse {
                scene: 5,
                earlier: 2
            }
        ]
    );
    let (plan, notes) = settled(reading(&both), &[Value::from(FRIEND), Value::from(true)]);
    assert_eq!(plan.scenes[5].same_as, Some(2));
    assert_eq!(plan.characters[1].looks, FRIEND);
    assert!(
        says(&notes, "question 1: \"friend\"'s looks written again"),
        "{notes:?}"
    );
    let (plan, _) = settled(
        reading(&both),
        &[Value::from("a tall man"), Value::from(false)],
    );
    assert_eq!(plan.scenes[5].same_as, None);
    assert!(plan.characters[1].looks.contains("freckles,"));
}

/// The friend's looks of [`GOOD`], as a patch writes them again.
const FRIEND: &str = "Man, late 20s, tall, curly red hair, pale freckled skin, open navy coat";

/// A character's looks that say no skin tone are asked again; an answer
/// that says one is taken, any other leaves them as they were. A prompt's
/// writing is no question (the pictures' prompts are asked after): its
/// clause is left out.
#[test]
fn what_needs_judgement_is_asked_and_the_patch_merged() {
    let wrong = bad("pale freckled skin, ", "freckles, ").replacen(
        "Lonely lighthouse on a rocky point at night,",
        "Lonely lighthouse on a rocky point at night, a poster on its door,",
        1,
    );
    let read = reading(&wrong);
    let questions = read.questions();
    let whats: Vec<&What> = questions.iter().map(|q| &q.what).collect();
    assert_eq!(whats, [&What::Looks { character: 1 }]);
    let words = super::follow::ask(&questions);
    assert!(
        words.contains("1. The looks of the character \"friend\" (\"Man, late 20s, tall"),
        "{words}"
    );
    let patch = format!("{{\"1\": \"{FRIEND}\"}}");
    let mut notes = Vec::new();
    let answers = super::follow::answers(&patch, &questions, &mut notes);
    let values: Vec<Value> = answers.into_iter().map(Option::unwrap).collect();
    let (plan, notes) = settled(read, &values);
    assert_eq!(
        plan.scenes[4].prompt,
        "Lonely lighthouse on a rocky point at night, its beam sweeping over empty water, rocks \
         in the foreground, clouds drifting behind."
    );
    assert!(text_word(&plan.scenes[4].prompt).is_none());
    assert_eq!(plan.characters[1].looks, FRIEND);
    assert!(
        says(&notes, "question 1: \"friend\"'s looks written again"),
        "{notes:?}"
    );
    // The patch wrong too: the looks as they were.
    let (plan, notes) = settled(reading(&wrong), &[Value::from(3)]);
    assert!(plan.characters[1].looks.contains("freckles,"));
    assert!(
        says(
            &notes,
            "question 1: \"friend\"'s looks kept as they were (answered 3)"
        ),
        "{notes:?}"
    );
}

/// An answer written as the prompt once asked, the shaders over its
/// pictures last, is read as one without them: their field left out (and
/// said), the plan as it would be otherwise.
#[test]
fn an_answer_s_shaders_are_left_out() {
    let shaders = GOOD.replacen(
        "\n ]}",
        "\n ],\n \"shader\": {\"preset\": \"folk\", \"add\": [\"grain\"], \"mood\": [\"rain\"]}}",
        1,
    );
    assert_ne!(shaders, GOOD);
    let (plan, notes) = mended(&shaders);
    assert!(
        says(
            &notes,
            "the answer's field \"shader\" is not asked for: left out"
        ),
        "{notes:?}"
    );
    assert!(reading(&shaders).questions().is_empty());
    assert_eq!(plan, planned(GOOD));
}

/// An answer cut off keeps every whole scene (the one cut off left out);
/// nothing is asked, and the last scene kept shows on to the song's end.
#[test]
fn an_answer_cut_off_keeps_every_whole_scene() {
    let cut = &GOOD[..GOOD.find("Close view of father").unwrap()];
    let read = reading(cut);
    assert!(says(&read.notes, "its end cut off"), "{:?}", read.notes);
    assert!(read.questions().is_empty());
    let plan = planned(cut);
    assert_eq!(plan.scenes.len(), 3);
    assert_eq!((plan.scenes[2].last_line, plan.scenes[2].to), (11, 120.0));
    assert_eq!(plan.reading.about, story().about);
}

/// The words that ask for writing are found as whole words only.
#[test]
fn words_that_ask_for_writing_are_whole_words() {
    assert_eq!(
        text_word("a fountain by the postern gate, its texture worn"),
        None
    );
    assert_eq!(text_word("a torn Poster on the door"), Some("Poster"));
}

/// The prompt is as the snapshot has it (`tests/snapshots/story_prompt.txt`;
/// `UPDATE_SNAPSHOTS=1` writes it anew); the same song always gives the
/// same prompt; it says every count an answer is held to, but never how
/// many scenes (nor the most), and asks for no shaders; its example has no
/// narrator.
#[test]
fn the_prompt_is_as_its_snapshot_and_says_every_count() {
    let song = song();
    let asked = prompt(&song, &story(), &[], None);
    assert_eq!(
        asked,
        prompt(&song, &story(), &[], None),
        "the same prompt every time"
    );
    assert!(!asked.to_lowercase().contains("shader") && !asked.contains("preset"));
    // No art style: every picture is drawn in the house style.
    assert!(!asked.contains("\"style\"") && !asked.contains("style_keywords"));
    // A scene's picture, asked apart: the first of the good answer's.
    let read = reading(GOOD).placed();
    let first = read.picture(0);
    assert_eq!(first.cast.len(), 1, "the narrator, with her looks");
    let picture = super::prompt::scene(&song, &story(), &first);
    assert!(picture.contains("narrator: Woman, late 20s") && picture.contains("I walked down"));
    let both = format!("{asked}\n\n{picture}");
    for count in COUNTS {
        assert!(both.contains(&count.said()), "{count:?}");
    }
    for most in [
        format!("{MOST_SCENES} scenes"),
        format!("most {MOST_SCENES}"),
    ] {
        assert!(!asked.contains(&most), "the most scenes is never said");
    }
    // The cover's people are said for the cast's looks only.
    let people = ["a young woman with light brown skin".to_owned()];
    let seen = prompt(&song, &story(), &people, None);
    assert!(seen.contains(
        "the people on the cover (the cover shows: a young woman with light brown skin)"
    ));
    assert!(
        !prompt(&song, &read_as(reading::Category::Myth), &people, None).contains("light brown")
    );
    assert!(!asked.contains("still from a film"));
    let file =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/snapshots/story_prompt.txt");
    if std::env::var_os("UPDATE_SNAPSHOTS").is_some() {
        durable::write_atomic(&file, both.as_bytes()).unwrap();
    }
    let kept = std::fs::read_to_string(&file).unwrap_or_default();
    assert!(
        kept == both,
        "the story's prompt changed (UPDATE_SNAPSHOTS=1 to keep it):\n{both}"
    );
}

/// A name is read as one: lower case, an underscore a space, its first
/// two words; a group is told apart; the nearest of names is the same
/// but for case and marks first, then one holding the other, then the
/// fewest changes.
#[test]
fn names_are_read_and_the_nearest_found() {
    assert_eq!(rules::name(" White_Man "), "white man");
    assert_eq!(rules::name("the old fisherman"), "the old");
    assert_eq!(rules::name("Zoë's dog!"), "zoë's dog");
    assert!(rules::is_group("the crowd") && rules::is_group("street-dancers"));
    assert!(rules::is_group("dancers") && !rules::is_group("father"));
    let styles = ["watercolor", "ink wash", "oil painting"];
    assert_eq!(rules::nearest("Ink-Wash", styles), Some("ink wash"));
    assert_eq!(rules::nearest("oil", styles), Some("oil painting"));
    assert_eq!(rules::nearest("watercolour", styles), Some("watercolor"));
    assert_eq!(rules::nearest("x", [] as [&str; 0]), None);
}

/// The prose of the good answer streamed in pieces of any size is the
/// same: every character with its looks, every scene's focal element,
/// and nothing else; of the reading, what the
/// song is about and its kind, nothing of the sentences before its JSON.
#[test]
fn the_prose_of_an_answer_streams_out_of_its_json() {
    let plan = planned(GOOD);
    let mut want = String::new();
    for c in &plan.characters {
        want.push_str(&format!("{}: {}\n", c.name, c.looks));
    }
    for s in plan.scenes.iter().filter(|s| !s.focal.is_empty()) {
        want.push_str(&format!("· {}\n", s.focal));
    }
    let chars: Vec<char> = GOOD.chars().collect();
    for size in [1, 2, 3, 7, 64, chars.len()] {
        let mut prose = Prose::new();
        let got: String = (chars.chunks(size))
            .map(|c| prose.feed(&c.iter().collect::<String>()))
            .collect();
        assert_eq!(got, want, "pieces of {size}");
    }
}

/// Escapes are read whole however the pieces split them, a line break as
/// a space; a key of the same name elsewhere is not shown.
#[test]
fn the_prose_reads_escapes_and_only_its_fields() {
    let answer = r##"{"about": "She said \"go\"\nand left été 🚗.", "shader": {"name": "not shown", "knobs": {"why": 1}},
 "characters": [{"name": "you", "looks": "Woman\t40s"}]}"##;
    let want = "She said \"go\" and left été 🚗.\nyou: Woman 40s\n";
    // Half a pair alone is dropped, and the string still ends at its quote.
    let lone = r#"{"about": "a\ud83d", "characters": [{"looks": "b\ud83dx\ud83d\n"}]}"#;
    let mut prose = Prose::new();
    assert_eq!(prose.feed(lone), "a\nbx \n");
    let mut prose = Prose::new();
    assert_eq!(
        prose.feed(READING),
        format!("{}\nA song of the kind: Story\n\n", story().about)
    );
    for size in [1, 2, 5, answer.len()] {
        let mut prose = Prose::new();
        let chars: Vec<char> = answer.chars().collect();
        let got: String = (chars.chunks(size))
            .map(|c| prose.feed(&c.iter().collect::<String>()))
            .collect();
        assert_eq!(got, want, "pieces of {size}");
    }
}

/// A shot is told to the image model by the name the model writes it
/// with.
#[test]
fn a_shot_is_named_as_the_model_writes_it() {
    for shot in [Shot::Wide, Shot::Medium, Shot::CloseUp] {
        let written = serde_json::to_string(&shot).unwrap();
        assert_eq!(written, format!("\"{}\"", shot.name()));
    }
}

/// A song from a file's tags and its lyrics: the title, artist and album;
/// each telling tag once (no technical ones, none empty); its length;
/// its sung lines only (no break, no backing line, none untimed), each
/// from its start to its last word's end, else its source's end, else
/// the next line's start, else a while after it.
#[test]
fn a_song_is_made_of_its_tags_and_sung_lines() {
    use jodel_lyrics::{Line as Sung, Lyrics, Source, Synced, Word};
    let timed = |text: &str, start: f64, end: f64| Word {
        start: Some(start),
        end: Some(end),
        ..Word::new(text)
    };
    let words = |text: &str| text.split(' ').map(Word::new).collect::<Vec<_>>();
    let mut backing = Sung::from_text("(ooh ooh)");
    backing.time = Some(14.0);
    let lyrics = Lyrics {
        lines: vec![
            Sung {
                words: vec![timed("I", 10.0, 10.4), timed("walked", 10.5, 12.0)],
                ..Sung::default()
            },
            Sung {
                is_break: true,
                time: Some(13.0),
                ..Sung::default()
            },
            backing,
            Sung {
                words: words("Carry me over"),
                synced: Some(Synced {
                    start: 20.0,
                    end: Some(24.0),
                }),
                ..Sung::default()
            },
            Sung {
                words: words("never timed"),
                ..Sung::default()
            },
            Sung {
                words: words("Carry me home"),
                time: Some(26.0),
                ..Sung::default()
            },
            Sung {
                words: words("the end"),
                time: Some(30.0),
                ..Sung::default()
            },
        ],
        source: Source::Lrclib,
        timing: Default::default(),
    };
    let info = jodel_playback::TrackInfo {
        path: "/music/harbour.flac".into(),
        container: jodel_playback::Container::Flac,
        codec: jodel_playback::Codec::Flac,
        rate: 48_000,
        channels: 2,
        bits: 16,
        float: false,
        bitrate: None,
        frames: Some(48_000 * 120),
        tags: jodel_playback::Tags {
            title: Some("Harbour Song".into()),
            artist: Some("The Example Band".into()),
            album: None,
            track_number: None,
            all: [
                ("ENCODER", "x 1.0"),
                ("DATE", "1994"),
                ("date", "2000"),
                ("Genre", "folk"),
                ("comment", " "),
            ]
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .into(),
        },
        cover: None,
    };
    let song = Song::of(&info, &lyrics);
    assert_eq!(
        (
            song.title.as_str(),
            song.artist.as_str(),
            song.album.as_str()
        ),
        ("Harbour Song", "The Example Band", "")
    );
    assert_eq!(
        song.tags,
        [
            ("date".to_owned(), "1994".to_owned()),
            ("genre".to_owned(), "folk".to_owned())
        ]
    );
    assert_eq!(song.duration, 120.0);
    let lines: Vec<(f64, f64, &str)> = (song.lines.iter())
        .map(|l| (l.start, l.end, l.text.as_str()))
        .collect();
    assert_eq!(
        lines,
        [
            (10.0, 12.0, "I walked"),
            (20.0, 24.0, "Carry me over"),
            (26.0, 30.0, "Carry me home"),
            (30.0, 30.0 + rules::UNTIMED_LINE_SECONDS, "the end"),
        ]
    );
}

/// A song with a cast is asked for a few scenes of no one among the
/// cast's (a breather where the lines are about a place or a thing), a
/// Portrait's one person too; such a scene keeps no character, a chorus
/// too (never given the lead behind the answer's back), and is drawn
/// without a reference picture, the cast carrying the rest.
#[test]
fn a_cast_s_song_may_have_scenes_of_no_one() {
    let song = song();
    for category in [reading::Category::Story, reading::Category::Portrait] {
        let asked = prompt(&song, &read_as(category), &[], None);
        assert!(
            asked.contains("A few scenes (one in four or five) show no one"),
            "{category:?}"
        );
    }
    let plan = reading(GOOD).placed().plan().0;
    assert_eq!(plan.scenes[2].section, "chorus");
    for (k, what) in [(2, "the chorus at sea"), (4, "the lighthouse")] {
        assert!(plan.scenes[k].characters.is_empty(), "{what}");
    }
    assert!(
        plan.scenes
            .iter()
            .filter(|s| !s.characters.is_empty())
            .count()
            >= 3
    );
    let drawn = pictures::pictures(&plan);
    for k in [2, 4] {
        assert!(drawn.scenes[k].refs.is_empty(), "scene {k}");
        assert!(!drawn.scenes[k].prompt.contains("image 1"), "scene {k}");
    }
    // A world behind the pictures adds no people to a quiet place.
    let picture = super::prompt::scene(&song, &story(), &reading(GOOD).placed().picture(4));
    assert!(picture.contains("never added to a quiet place"));
    assert!(!picture.contains("tiny people or creatures doing things"));
}

/// A scene shows an earlier one again only where its lines are sung
/// again there (a chorus): one that writes `"same_as": 0` for a scene of
/// its own (Fast Car's plan did, five times: the first scene's picture
/// shown for each) is drawn anew, said, from its own idea, else its lines'
/// words; the chorus that comes back still shows the first.
#[test]
fn a_scene_shown_again_is_only_one_sung_again() {
    let answer = bad(
        "{\"first_line\": 6, \"section\": \"verse 2\",",
        "{\"first_line\": 6, \"section\": \"verse 2\", \"same_as\": 0,",
    );
    let lighthouse = answer.find("{\"first_line\": 8,").unwrap();
    let end = lighthouse + answer[lighthouse..].find('}').unwrap() + 1;
    let answer = format!(
        "{}{{\"first_line\": 8, \"section\": \"verse 2\", \"same_as\": 0}}{}",
        &answer[..lighthouse],
        &answer[end..]
    );
    let (plan, notes) = mended(&answer);
    let again: Vec<Option<usize>> = plan.scenes.iter().map(|s| s.same_as).collect();
    assert_eq!(again, [None, None, None, None, None, Some(2)], "{notes:?}");
    for k in [3, 4] {
        let said = format!(
            "scene {k} would show scene 0 again (same_as 0), but its lines are not sung there: \
             drawn anew"
        );
        assert!(says(&notes, &said), "{notes:?}");
    }
    assert!(plan.scenes[3].prompt.starts_with("Close view of"));
    assert_eq!(
        plan.scenes[4].prompt,
        "Now the lighthouse turns for no one, And the gulls have gone inland"
    );
    let drawn = pictures::pictures(&plan);
    assert_eq!(drawn.shown, [0, 1, 2, 3, 4, 2]);
    // A verse that opens on the first scene's line, its next its own
    // (Fast Car's "You got a fast car" / "I got a job that pays all our
    // bills"): not sung again.
    let mut song = song();
    song.lines[8].text = song.lines[0].text.clone();
    let answer = bad(
        "{\"first_line\": 8, \"section\": \"verse 2\",",
        "{\"first_line\": 8, \"section\": \"verse 2\", \"same_as\": 0,",
    );
    let (plan, _) = settled(read(&answer, &song, &story(), None).unwrap(), &[]);
    assert_eq!(plan.scenes[4].same_as, None);
    // A chorus told in two scenes is sung again whole in one: it shows the
    // first of them again (Fast Car's chorus, sung three times).
    let split = bad(
        "{\"first_line\": 6, \"section\": \"verse 2\",",
        "{\"first_line\": 5, \"section\": \"chorus\", \"focal\": \"harbour lights\", \"prompt\": \"Harbour lights across dark water\"},\n  {\"first_line\": 6, \"section\": \"verse 2\",",
    );
    let (plan, notes) = mended(&split);
    assert_eq!(plan.scenes[6].same_as, Some(2), "{notes:?}");
    // A second chorus told in two scenes too, each naming the first
    // chorus's first scene: each shows the scene whose lines it sings.
    let halves = split.replacen(
        "{\"first_line\": 10, \"section\": \"chorus\", \"same_as\": 4}",
        "{\"first_line\": 10, \"section\": \"chorus\", \"same_as\": 4},\n  {\"first_line\": 11, \
         \"section\": \"chorus\", \"same_as\": 4}",
        1,
    );
    let (plan, notes) = mended(&halves);
    let again: Vec<Option<usize>> = plan.scenes[6..].iter().map(|s| s.same_as).collect();
    assert_eq!(again, [Some(2), Some(3)], "{notes:?}");
    assert!(says(
        &notes,
        "scene 7's lines are sung in scene 3's: it shows scene 3 again"
    ));
    // Scenes of no section are no run: a scene that names the first, its
    // lines the second's, is not sung again in the first.
    let mut echo = self::song();
    echo.lines[10].text = echo.lines[2].text.clone();
    echo.lines[11].text = echo.lines[3].text.clone();
    let mut unlabelled = GOOD.to_owned();
    for section in ["verse 1", "chorus", "verse 2"] {
        unlabelled = unlabelled.replace(&format!("\"section\": \"{section}\", "), "");
    }
    let unlabelled = unlabelled.replacen("\"same_as\": 4", "\"same_as\": 0", 1);
    let (plan, notes) = settled(read(&unlabelled, &echo, &story(), None).unwrap(), &[]);
    assert_eq!(plan.scenes[5].same_as, None, "{notes:?}");
}

/// A picture's focal element is never lost to the writing filter: its
/// clause stays where it names a thing that carries writing (DMX's real
/// answer: "A storefront, half the frame, …" lost its storefront), and is
/// the focal element alone where it asks for writing on it; other clauses
/// of writing go as before.
#[test]
fn a_picture_keeps_its_focal_element() {
    let answer = |focal: &str, prompt: &str| {
        serde_json::json!({"focal": focal, "size": "half the frame", "prompt": prompt}).to_string()
    };
    let mut read = reading(GOOD).placed();
    let dmx = "A storefront, half the frame, is shown with the entrance open, surrounded by the \
               activity of the street. Bright sunlight illuminates the scene, showing the \
               surrounding urban environment.";
    read.pictured(2, &answer("storefront", dmx));
    let sign = "A weathered sign with faded lettering hangs over the quay, a billboard behind it, \
                gulls on the rail.";
    read.pictured(4, &answer("weathered sign", sign));
    let (plan, _) = read.plan();
    assert!(
        plan.scenes[2].prompt.starts_with(
            "A storefront, half the frame, is shown with the entrance open, surrounded by the \
             activity of the street."
        ),
        "{}",
        plan.scenes[2].prompt
    );
    assert_eq!(plan.scenes[4].prompt, "Weathered sign, gulls on the rail.");
}
/// Who the people of a song's world are is said once, in the plan (asked
/// again where it says no skin tone or calls them various, diverse or
/// mixed); each picture's answer says only whether it shows people
/// besides its cast, and who where its lines make them someone else. A
/// picture that shows some has them in a sentence of its own (after the
/// prompt, before the world behind it, so the cast's looks that follow are
/// never read as theirs): its own where it says who they are, else the
/// song's, their heritage and skin tone whole, colour words and all, its
/// quoted words left out. One that shows none (or does not say, and names
/// no one) has no sentence of people: one would draw people into a quiet
/// place.
#[test]
fn a_picture_s_people_are_said_only_where_it_has_any() {
    let answer = |prompt: &str, others: Value, people: &str| {
        serde_json::json!({
            "prompt": prompt,
            "world": "a harbour town of slate roofs under low clouds",
            "others": others,
            "people": people,
        })
        .to_string()
    };
    let mut read = reading(GOOD).placed();
    let quay = "A quay of red boats in the rain, the narrator walking past";
    read.pictured(0, &answer(quay, true.into(), ""));
    let both = "The narrator and friend on a quay of red boats in the rain";
    let vague = "Various dockworkers, dark and light skin";
    read.pictured(1, &answer(both, "yes".into(), vague));
    let empty = "An empty quay of red boats in the rain";
    let dockers = "Dockworkers singing 'carry me home', Black Cape Verdean men, dark brown skin.";
    read.pictured(2, &answer(empty, false.into(), dockers));
    read.pictured(
        3,
        &answer("Father mending a net by a stove", Value::Null, "None."),
    );
    read.pictured(4, &answer(empty, true.into(), dockers));
    let (plan, notes) = read.plan();
    let world = "A harbour town of slate roofs under low clouds.";
    let breton = "The other people in it are fishing families, Breton, weathered light skin.";
    let prompts: Vec<&str> = plan.scenes.iter().map(|s| s.prompt.as_str()).collect();
    assert_eq!(
        prompts[..5],
        [
            format!("A quay of boats in the rain, the narrator walking past. {breton} {world}"),
            format!("The narrator and friend on a quay of boats in the rain. {breton} {world}"),
            format!("An empty quay of boats in the rain. {world}"),
            format!("Father mending a net by a stove. {world}"),
            format!(
                "An empty quay of boats in the rain. The people in it are Black Cape Verdean men, \
                 dark brown skin. {world}"
            ),
        ]
    );
    assert!(
        says(&notes, "scene 1's people say no one heritage"),
        "{notes:?}"
    );
    let drawn = pictures::pictures(&plan);
    assert!(
        drawn.scenes[0].prompt.contains(&format!(
            "{breton} A harbour town of slate roofs under low clouds, Woman, late 20s"
        )),
        "{}",
        drawn.scenes[0].prompt
    );
    // The picture is asked whether it shows any, told the song's people.
    let picture = super::prompt::scene(&song(), &story(), &reading(GOOD).placed().picture(4));
    assert!(picture.contains(
        "The song's people (anyone it shows besides the cast): fishing families, Breton, \
         weathered light skin"
    ));
    assert!(picture.contains("\"others\": \"true or false"));
    // The song's people that say no skin tone, or no one heritage, are
    // asked again; an answer that says who they are is taken.
    let parts =
        "{\"who\": \"fishing families\", \"heritage\": \"Breton\", \"skin\": \"weathered light\"}";
    let vagues = [
        "{\"who\": \"local fishermen\"}",
        "{\"who\": \"locals\", \"heritage\": \"various\", \"skin\": \"dark and light\"}",
        "{\"who\": \"city inhabitants\", \"heritage\": \"local\", \"skin\": \"unspecified\"}",
        "\"\"",
    ];
    for vague in vagues {
        let answer = GOOD.replacen(parts, vague, 1);
        assert_eq!(asked(&answer), [What::Crowd], "{vague}");
        let (_, notes) = settled(reading(&answer), &[Value::from("mixed crowds, all skin")]);
        let kept = "the song's crowd kept as it was";
        assert!(says(&notes, kept), "{notes:?}");
        let mut read = reading(&answer);
        let questions = read.questions();
        let pale =
            serde_json::json!({"who": "fishing families", "heritage": "Breton", "skin": "pale"});
        read.settle(&questions, &[Some(pale)]);
        let again = "the song's crowd written again: \"fishing families, Breton, pale skin\"";
        assert!(says(&read.notes, again), "{:?}", read.notes);
    }
    // Who they are not said: plain "people", the rest kept.
    let unnamed = "{\"heritage\": \"African American\", \"skin\": \"dark brown\"}";
    let read = reading(&GOOD.replacen(parts, unnamed, 1));
    assert!(read.questions().is_empty());
    let picture = super::prompt::scene(&song(), &story(), &read.placed().picture(0));
    assert!(picture.contains("besides the cast): people, African American, dark brown skin"));
}

/// Who a character is comes from the most specific source, the order
/// said to the model: the lyrics, a known story, the artist and the
/// cover's people (mainly the narrator), the song's world, the genre last
/// and never alone; the same order for who the song's people are, in a pattern of brackets
/// (no example to paste into a song of another land).
/// Looks the lyrics decided (a woman of Mexico for a song whose cover
/// shows a pale man) are taken as written, never mended toward the
/// cover; looks that say no skin tone are asked again, their quoted words
/// left out; the cover adds no
/// one (a song of no cast is not told who is on it).
#[test]
fn a_character_s_heritage_comes_from_the_most_specific_source() {
    let song = song();
    let cover = ["a man in his 50s with pale white skin, grey hair".to_owned()];
    let words = prompt(&song, &story(), &cover, None);
    let order = [
        "what the lyrics say of that person",
        "a known person or story the song is about",
        "the artist and the people on the cover (the cover shows: a man in his 50s",
        "mainly for the narrator, who looks like the artist unless the lyrics say otherwise",
        "the song's own world (its places, its era, its scene)",
        "the genre only as a weak tiebreak, never alone",
    ];
    let looks = &words[words
        .find("- \"characters\": the cast above")
        .expect("looks")..];
    let at: Vec<usize> = order.iter().map(|o| looks.find(o).expect(o)).collect();
    assert!(at.windows(2).all(|w| w[0] < w[1]), "{at:?}");
    assert!(looks.contains("a later one never overrules an earlier"));
    let unsure = "A source counts only where you know it: unsure, go on to the next";
    assert!(words.contains(unsure) && words.contains("Write one JSON answer: its characters and"));
    assert!(
        words.contains("What its file says of it: title: Harbour Song; artist: The Example Band")
    );
    // The song's people, the same order, in three parts, no example to paste.
    let rule = &words[words
        .find("- \"people\": the people of this song")
        .expect("its rule")..];
    let crowd = [
        "what the lyrics say of them or of their place",
        "then a known story the song is about",
        "then the artist's own people and those on the cover",
        "then the song's world",
        "the genre only as a weak tiebreak, never alone",
    ];
    let at: Vec<usize> = crowd.iter().map(|o| rule.find(o).expect(o)).collect();
    assert!(at.windows(2).all(|w| w[0] < w[1]), "{at:?}");
    assert!(rule.contains(unsure));
    assert!(rule.contains("three parts: \"who\", what they are in plain words of your own"));
    for pasted in ["Ghanaian", "Japanese", "Mexican", "Swedish"] {
        assert!(!words.contains(pasted), "{pasted}");
    }
    assert!(
        !prompt(&song, &read_as(reading::Category::Place), &cover, None).contains("pale white")
    );
    // The lyrics said otherwise: their looks are taken as written.
    let mexican =
        "Woman, 40s, sturdy, long black braid, warm brown skin, Mexican, embroidered blouse";
    let answer = bad(
        "Woman, late 20s, slender, long dark hair, light olive skin, yellow raincoat",
        mexican,
    );
    let read = reading(&answer);
    assert!(read.questions().is_empty());
    assert_eq!(planned(&answer).characters[0].looks, mexican);
    // No skin tone said: asked again.
    let unsaid = bad("light olive skin, ", "");
    assert_eq!(asked(&unsaid), [What::Looks { character: 0 }]);
    // The lyrics' words about a person quoted in the looks: left out (a
    // portrait would write them).
    let quoted = bad(
        "long dark hair, light olive skin",
        "long dark hair, called 'mighty fine', light olive skin",
    );
    let looks = &planned(&quoted).characters[0].looks;
    assert_eq!(
        looks,
        "Woman, late 20s, slender, long dark hair, light olive skin, yellow raincoat"
    );
}
