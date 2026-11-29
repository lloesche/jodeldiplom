//! The plan's conversations with writers that answer as told (taken at
//! once, a follow-up asked in the same conversation and its patch merged,
//! a patch wrong too, refused, cut off, failed), what is kept of them and
//! how, and the whole job on the model, end to end, where it is here.

use std::cell::RefCell;

use super::*;
use crate::core::story::reading;
use crate::core::story::tests::{posed, song, story, GOOD, READING};
use jodel_gpu::GemmaVision;

/// The context the tests' plans are written in.
const CONTEXT: usize = 32_752;

/// A writer that answers each turn with the next of its answers (said to
/// think first where the answer has a thought; out of them, short of room), its text streamed in
/// pieces of seven characters, and keeps each turn's words with its
/// conversation's number and its rooms.
struct Fake {
    answers: RefCell<Vec<Result<Written, Failure>>>,
    asked: RefCell<Vec<Turn>>,
    talks: RefCell<usize>,
}

/// A turn a fake writer was told: its conversation, its words, its rooms.
#[derive(Clone, Debug, PartialEq)]
struct Turn {
    talk: usize,
    words: String,
    rooms: (usize, usize),
}

impl Fake {
    fn new(answers: Vec<Result<Written, Failure>>) -> Fake {
        Fake {
            answers: RefCell::new(answers),
            asked: RefCell::new(Vec::new()),
            talks: RefCell::new(0),
        }
    }

    /// The words of every turn, in order.
    fn words(&self) -> Vec<String> {
        self.asked
            .borrow()
            .iter()
            .map(|t| t.words.clone())
            .collect()
    }
}

/// A conversation of a [`Fake`].
struct FakeTalk<'a> {
    fake: &'a Fake,
    talk: usize,
}

impl Writer for Fake {
    fn converse(&self, _context: usize, _thinking: bool) -> Box<dyn Conversation + '_> {
        let mut talks = self.talks.borrow_mut();
        *talks += 1;
        Box::new(FakeTalk {
            fake: self,
            talk: *talks,
        })
    }
}

impl Conversation for FakeTalk<'_> {
    fn say(
        &mut self,
        words: &str,
        rooms: (usize, usize),
        seen: &mut dyn FnMut(Writing),
    ) -> Result<Written, Failure> {
        self.fake.asked.borrow_mut().push(Turn {
            talk: self.talk,
            words: words.to_owned(),
            rooms,
        });
        // Out of answers (a scene's picture not told): no room for it.
        let mut answers = self.fake.answers.borrow_mut();
        if answers.is_empty() {
            return Err(Failure::Short("no answer".into()));
        }
        let answer = answers.remove(0)?;
        if answer.thought_tokens > 0 {
            seen(Writing::Thinking);
        }
        let chars: Vec<char> = answer.text.chars().collect();
        for piece in chars.chunks(7) {
            seen(Writing::Answer(&piece.iter().collect::<String>()));
        }
        Ok(answer)
    }

    /// A look kept as a turn of rooms (0, `most`), its words after
    /// `[picture]`.
    fn look(&mut self, _picture: &RgbImage, words: &str, most: usize) -> Result<Written, Failure> {
        self.fake.asked.borrow_mut().push(Turn {
            talk: self.talk,
            words: format!("[picture]{words}"),
            rooms: (0, most),
        });
        self.fake.answers.borrow_mut().remove(0)
    }
}

/// The answer of a model that does not know who the artist is.
const UNKNOWN: &str = "{\"known\": false}";

/// An answer that ended by itself.
fn says(text: &str) -> Result<Written, Failure> {
    Ok(Written {
        text: text.to_owned(),
        stopped: true,
        ..Written::default()
    })
}

/// [`GOOD`] with its friend's looks saying no skin tone and a scene's
/// first line past the song: two questions for the follow-up.
fn unsure() -> String {
    GOOD.replacen("pale freckled skin, ", "freckles, ", 1)
        .replacen("\"first_line\": 6,", "\"first_line\": 40,", 1)
}

/// The plan `fake` writes for [`song`], and what it told (its thinking
/// as `[thinking]`).
fn planned_by(fake: &Fake) -> (Planned, String) {
    let song = song();
    let mut told = String::new();
    let planned = plan(
        fake,
        &song,
        (&Looked::default(), CONTEXT),
        &mut |heard| match heard {
            Story::Words(words) => told.push_str(&words),
            Story::Thinking => told.push_str("[thinking]"),
            _ => {}
        },
    );
    (planned, told)
}

/// The model is asked first who the artist is, in a conversation of its
/// own, then looks at the cover in another, asked only who is on it; then
/// its reading and its plan in a new one, the artist told as the anchor of
/// the narrator and the song's people (outranking the cover for the
/// narrator), the cover's people for the cast's looks. Looks that share
/// neither the artist's heritage nor skin tone are asked again, told the
/// artist. An artist not known anchors nothing; with no room for the
/// picture, no one is on it; a model's failure is the job's.
#[test]
fn a_cover_is_looked_at_first_for_its_people() {
    let song = song();
    let artist = r#"{"known": true, "singer": "Ana", "heritage": "Breton", "skin": "light", "gender": "woman"}"#;
    let people = r#"{"people": ["a young man with light olive skin, long dark hair"]}"#;
    let fake = Fake::new(vec![says(artist), says(people)]);
    let cover = RgbImage::from_fn(64, 64, |x, _| match x < 40 {
        true => image::Rgb([83, 184, 247]),
        false => image::Rgb([249, 169, 249]),
    });
    let looked = before_plan(&fake, &song, Some(&cover), CONTEXT).expect("a look");
    let ask = crate::core::story::artist::ask(&song).expect("an artist");
    assert_eq!(
        fake.words(),
        [ask, format!("[picture]{}", cover::people_ask(&song))]
    );
    assert_eq!(
        looked.people,
        ["a young man with light olive skin, long dark hair"]
    );
    let known = looked.artist.as_ref().expect("known");
    assert_eq!(known.said(), "Ana, woman, Breton, light skin");
    let asked: Vec<&str> = looked.turns.iter().map(|(what, _)| *what).collect();
    assert_eq!(asked, ["artist", "cover"]);
    fake.answers.borrow_mut().push(says(READING));
    fake.answers.borrow_mut().push(says(GOOD));
    let planned = plan(&fake, &song, (&looked, CONTEXT), &mut |_| {});
    let turns = fake.asked.borrow();
    let talks: Vec<usize> = turns.iter().map(|t| t.talk).collect();
    assert_eq!(talks[..4], [1, 2, 3, 3]);
    assert_eq!(turns[2].words, reading::ask(&song));
    let words = &turns[3].words;
    assert_eq!(
        *words,
        prompt::prompt(&song, &story(), &looked.people, looked.artist.as_ref())
    );
    assert!(words.contains("the cover shows: a young man with light olive skin"));
    assert!(words.contains(
        "(as you know them: woman, Breton, light skin; for the narrator this outranks the \
         cover)"
    ));
    assert!(words.contains(
        "The narrator (the \"I\" of the song) has the artist's gender, heritage and skin \
         tone (woman, Breton, light skin), unless the lyrics say otherwise."
    ));
    assert!(words.contains("they are the artist's own people: Breton, light skin."));
    // The friend (pale) and the father (tan) share neither "Breton" nor
    // "light": asked again, told the artist (the song's people share both).
    let follow_up = &turns[4].words;
    assert!(
        follow_up.contains("The looks of the character \"father\"")
            && follow_up.contains(
                "share neither the heritage nor the skin tone of the song's artist as you know \
                 them (woman, Breton, light skin)"
            ),
        "{follow_up}"
    );
    assert!(planned.plan.is_ok());
    drop(turns);
    // Not known: no anchor; no room for the picture: no one on it.
    let fake = Fake::new(vec![says(UNKNOWN), Err(Failure::Short("no room".into()))]);
    let looked = before_plan(&fake, &song, Some(&cover), CONTEXT).unwrap();
    assert!(looked.people.is_empty() && looked.artist.is_none());
    assert!(looked.notes.iter().any(|n| n.contains("not asked")));
    // No cover: the artist alone.
    let fake = Fake::new(vec![says(UNKNOWN)]);
    let looked = before_plan(&fake, &song, None, CONTEXT).unwrap();
    assert_eq!(fake.words().len(), 1);
    assert!(looked.people.is_empty());
    // A model's failure is the job's.
    let fake = Fake::new(vec![Err(Failure::Model("lost".into()))]);
    assert!(before_plan(&fake, &song, Some(&cover), CONTEXT).is_err());
    // The cover alone, as look_at asks it.
    let fake = Fake::new(vec![says("{\"people\": []}")]);
    let looked = look_at(&fake, &song, &cover, CONTEXT).unwrap();
    assert!(looked.artist.is_none() && looked.people.is_empty());
    assert_eq!(
        fake.words(),
        [format!("[picture]{}", cover::people_ask(&song))]
    );
}
/// What a song is asked names its cover by its bytes: another cover is
/// another ask (planned again), the same bytes the same, none another.
#[test]
fn another_cover_is_another_ask() {
    let cover = |bytes: &[u8]| jodel_playback::Cover {
        data: bytes.into(),
        mime: "image/png".into(),
        origin: jodel_playback::CoverOrigin::Embedded,
    };
    let song = song();
    let one = asked::hash(&song, Some(&cover(b"one")));
    assert_eq!(one, asked::hash(&song, Some(&cover(b"one"))));
    assert_ne!(one, asked::hash(&song, Some(&cover(b"two"))));
    assert_ne!(one, asked::hash(&song, None));
}

/// The model thinks before it writes: "thinking…" told first, the
/// thought not in the answer read; the reading's prose before the plan's.
#[test]
fn a_thought_is_told_before_the_plan() {
    let thought = |text: &str| Written {
        thought_tokens: 900,
        ..says(text).unwrap()
    };
    let fake = Fake::new(vec![Ok(thought(READING)), Ok(thought(GOOD))]);
    let (planned, told) = planned_by(&fake);
    assert!(planned.plan.is_ok());
    assert!(told.starts_with("[thinking]A woman looks back"), "{told}");
    assert!(
        told.contains("A song of the kind: Story\n\n[thinking]narrator: "),
        "{told}"
    );
}

/// A thought that never ends is cut off: where the context filled its
/// room before its most, no story in this context (short of room); not
/// asked again (the model writes greedily: it would think as long again).
/// At its most, or ended within itself on a stop token, cut off for good.
#[test]
fn a_thought_that_never_ends_is_cut_off() {
    let endless = Written {
        thinking: true,
        thought_tokens: 3_000,
        thought_room: 3_000,
        ..Written::default()
    };
    let (planned, told) = planned_by(&Fake::new(vec![Ok(endless)]));
    let Err(Failure::Short(why)) = planned.plan else {
        panic!("cut off: {:?}", planned.plan);
    };
    assert_eq!(
        why,
        "the model's thought did not end (cut off after 3000 tokens)"
    );
    assert_eq!(planned.tries.len(), 1, "not asked again");
    assert!(told.starts_with("[thinking]") && told.contains("No story for this song"));
    // At its most, cut off for good (a larger context gives it no more).
    let runaway = Written {
        thinking: true,
        thought_tokens: MOST_THOUGHT,
        thought_room: MOST_THOUGHT,
        ..Written::default()
    };
    let (planned, _) = planned_by(&Fake::new(vec![says(READING), Ok(runaway)]));
    let Err(Failure::CutOff(why)) = planned.plan else {
        panic!("cut off: {:?}", planned.plan);
    };
    assert_eq!(
        why,
        format!("the model's thought did not end (cut off after {MOST_THOUGHT} tokens)")
    );
    assert_eq!(planned.tries.len(), 2, "not asked again");
    // Ended on a stop token within its room: for good too.
    let stopped = Written {
        thinking: true,
        thought_tokens: 100,
        thought_room: 3_000,
        ..Written::default()
    };
    let (planned, _) = planned_by(&Fake::new(vec![Ok(stopped)]));
    assert!(matches!(planned.plan, Err(Failure::CutOff(_))));
}

/// A good reading and a good answer are taken at once, their prose told
/// as it came, the model asked nothing more: the reading first, then the
/// plan in the same conversation, each with its rooms; then each scene's
/// picture in a conversation of its own, merged (its world after its
/// prompt).
#[test]
fn a_good_answer_is_taken_at_once() {
    let picture = |k: usize| {
        says(&format!(
            "{{\"focal\": \"focal {k}\", \"size\": \"a third\", \"motifs\": [\"gulls\"], \"world\": \"tiny boats in the bay\", \"prompt\": \"Picture {k} on the quay\"}}"
        ))
    };
    let mut answers = vec![says(READING), says(GOOD)];
    answers.extend((0..5).map(picture));
    let fake = Fake::new(answers);
    let (planned, told) = planned_by(&fake);
    let plan = planned.plan.expect("a plan");
    assert_eq!(plan.reading, story());
    assert_eq!(plan.scenes[3].focal, "focal 3");
    // Its cast in it, named or not by the answer.
    assert_eq!(
        plan.scenes[3].prompt,
        "Father in the foreground. Picture 3 on the quay. Tiny boats in the bay."
    );
    // A chorus the answer drew without its cast stays so: a breather.
    assert!(plan.scenes[2].characters.is_empty());
    assert_eq!(plan.scenes[5].same_as, Some(2), "shown again, not asked");
    assert_eq!(planned.tries.len(), 7);
    let notes: Vec<&String> = (planned.notes.iter())
        .filter(|n| !n.contains("its cast put in its prompt"))
        .collect();
    assert_eq!(
        notes,
        [
            "read: the song is of the kind \"Story (also Inner weather)\": cast \"people\" (the \
             narrator walking down to the harbour; a friend running with his coat undone; the \
             father mending nets all winter), world \"real\"",
            "read: scene 5 shows scene 2 again (same_as 4 read as a line of it)"
        ]
    );
    assert!(told.starts_with("A woman looks back") && told.contains("father: Man, 60s"));
    let asked = fake.asked.borrow();
    assert_eq!(asked[0].rooms, (READING_THOUGHT, READING_ANSWER));
    assert_eq!((asked[2].rooms, asked[2].talk), ((0, SCENE_ANSWER), 2));
    assert!(asked[2].words.contains("narrator: Woman, late 20s"));
    assert_eq!(
        (asked[1].rooms, asked[1].talk),
        ((MOST_THOUGHT, MOST_ANSWER), asked[0].talk)
    );
}

/// A scene's picture not answered (no room for it, its answer holds no
/// JSON) is drawn from its idea, said with its number: the plan stands; an
/// empty prompt for a cast's scene takes its idea's words after its cast,
/// the answer's own words kept as written. A cast's scene whose answer
/// shows its person by their looks (not their name) is not given them
/// again. A model's failure there fails the plan (tried again, as a look
/// at the cover is).
#[test]
fn a_picture_not_answered_is_drawn_from_its_idea() {
    let by_looks = r#"{"focal": "a woman at the rail", "prompt": "A slender woman, late 20s, at the rail of a rowing boat at nightfall"}"#;
    let empty = r#"{"focal": "a quay in the rain", "size": "a third", "prompt": ""}"#;
    // Scene 1 as the plan writes it now: its idea, no prompt.
    let unprompted = GOOD.replace(
        ", \"prompt\": \"Rain-soaked quay in the afternoon, friend running toward narrator with his coat open, both laughing, puddles in front, low clouds over the sea\"",
        "",
    );
    let fake = Fake::new(vec![
        says(READING),
        says(&unprompted),
        says(by_looks),
        says(empty),
        Err(Failure::Short("no room".into())),
        says("I see a net."),
    ]);
    let (planned, _) = planned_by(&fake);
    let plan = planned.plan.expect("the plan stands");
    let said = |s: &str| planned.notes.iter().any(|n| n.contains(s));
    assert!(
        said("scene 2's picture: not answered (no room): drawn from its idea"),
        "{:?}",
        planned.notes
    );
    assert!(said(
        "scene 3's picture: its answer holds no JSON: drawn from its idea"
    ));
    assert!(said(
        "scene 4's picture: not answered (no answer): drawn from its idea"
    ));
    assert_eq!(
        plan.scenes[1].prompt,
        "Narrator and friend in the foreground. A quay in the rain, a third, an open coat, low \
         clouds."
    );
    assert_eq!(plan.scenes[0].characters, ["narrator"]);
    assert!(
        plan.scenes[0]
            .prompt
            .starts_with("A slender woman, late 20s"),
        "{}",
        plan.scenes[0].prompt
    );
    // A model's failure in a picture's turn: no plan, nothing drawn from
    // ideas.
    let fake = Fake::new(vec![
        says(READING),
        says(GOOD),
        Err(Failure::Model("device lost".into())),
    ]);
    let (planned, _) = planned_by(&fake);
    assert_eq!(planned.plan, Err(Failure::Model("device lost".into())));
}
/// What needs judgement goes back to the model once, in the same
/// conversation: only what is wrong, its choices listed, a patch the
/// answer; the patch merged into the plan, the rest of it as it was; the
/// follow-up and every mending in the notes (for the trace).
#[test]
fn what_needs_judgement_is_asked_in_the_same_conversation() {
    let patch = "```json\n{\"1\": \"Man, late 20s, tall, curly red hair, pale freckled skin, open navy coat\", \"2\": 6}\n```";
    let fake = Fake::new(vec![says(READING), says(&unsure()), says(patch)]);
    let (planned, told) = planned_by(&fake);
    let plan = planned.plan.expect("a plan");
    assert!(plan.characters[1].looks.contains("pale freckled skin"));
    assert_eq!(plan.scenes[3].first_line, 6);
    assert_eq!(plan.scenes.len(), 6, "the rest as it was");
    let asked = fake.asked.borrow();
    assert_eq!(
        asked.len(),
        8,
        "the reading, the plan, the follow-up, a picture a scene"
    );
    assert_eq!(asked[2].talk, asked[0].talk, "the same conversation");
    assert_eq!(asked[2].rooms, (FOLLOW_UP_THOUGHT, MOST_PATCH));
    let follow_up = &asked[2].words;
    assert!(
        follow_up.contains("1. The looks of the character \"friend\""),
        "{follow_up}"
    );
    assert!(
        follow_up.contains(
            "2. Scene 4 of your plan (\"rough hands mending a fishing net\") starts at line 40"
        ),
        "{follow_up}"
    );
    assert!(!follow_up.contains("You plan"), "only what is wrong");
    assert_eq!(
        planned.tries[2].follow_up.as_deref(),
        Some(follow_up.as_str())
    );
    assert!(
        planned
            .notes
            .iter()
            .any(|n| n.contains("question 1: \"friend\"'s looks written again")),
        "{:?}",
        planned.notes
    );
    assert!(
        told.contains("(Settling 2 things with the model.)"),
        "{told}"
    );
    assert!(!told.contains("pale freckled"), "the patch is not prose");
}

/// A storyboard that reads as a portrait session (one character in more
/// than half the scenes drawn) is asked once in the same conversation,
/// some scenes to be rewritten; the scenes the patch rewrites are merged,
/// the rest as it was. A patch that rewrites none leaves the plan as it
/// was: never a refusal.
#[test]
fn a_portrait_session_is_asked_to_be_redrawn_in_the_same_conversation() {
    // The narrator near (a medium shot, a close-up of her face) in three
    // of five scenes drawn.
    let posed = posed();
    // A key each, as a model wrote them: both merged.
    let patch = "```json\n{\"1\": {\"scene\": 5, \"shot\": \"wide\", \"characters\": [], \"focal\": \"a lighthouse going dark\", \"prompt\": \"A lighthouse on a rocky point at night, its lamp going out, waves on the rocks\"}, \"2\": {\"scene\": 3, \"shot\": \"wide\", \"focal\": \"an empty mooring\", \"prompt\": \"An empty mooring on the sea at nightfall\"}}\n```";
    let fake = Fake::new(vec![says(READING), says(&posed), says(patch)]);
    let (planned, told) = planned_by(&fake);
    let plan = planned.plan.expect("a plan");
    let asked = fake.asked.borrow();
    assert_eq!(
        asked.len(),
        8,
        "the reading, the plan, the follow-up, a picture a scene"
    );
    assert_eq!(asked[2].talk, asked[0].talk, "the same conversation");
    assert!(
        asked[2]
            .words
            .contains("show \"narrator\" near and facing us"),
        "{}",
        asked[2].words
    );
    // Its every scene drawn shows the cast: which could show no one is
    // asked too (the patch answers it not: none chosen).
    assert!(
        told.contains("(Settling 2 things with the model.)"),
        "{told}"
    );
    let five = &plan.scenes[4];
    assert_eq!(five.focal, "a lighthouse going dark");
    let three = &plan.scenes[2];
    assert_eq!(three.focal, "an empty mooring");
    assert_eq!(
        plan.scenes[1].characters,
        ["narrator", "friend"],
        "the rest as it was"
    );
    // Not answered: the plan as the first answer had it.
    let fake = Fake::new(vec![
        says(READING),
        says(&posed),
        says("I would keep them."),
    ]);
    let plan = planned_by(&fake).0.plan.expect("a plan");
    assert_eq!(plan.scenes.len(), 6);
    assert_eq!(plan.scenes[4].characters, ["narrator"]);
}

/// A patch that is wrong too, a follow-up that fails to end its thought,
/// one with no room in the context, or a model that fails in it: the
/// nearest valid choices taken, the plan kept (the first answer is not
/// thrown away). Where the context left the follow-up short of room, the
/// plan says so (kept with that context: planned again in a larger
/// one).
#[test]
fn a_patch_wrong_too_takes_the_nearest_valid_choice() {
    let wrong = "{\"1\": \"a tall man\", \"2\": \"pastel crayon\"}";
    let unended = Written {
        thinking: true,
        ..Written::default()
    };
    for (second, cramped) in [
        (says(wrong), false),
        (Ok(unended), true),
        (Err(Failure::Short("no room".into())), true),
        (Err(Failure::Model("device lost".into())), false),
    ] {
        let fake = Fake::new(vec![says(READING), says(&unsure()), second]);
        let (planned, _) = planned_by(&fake);
        assert_eq!(planned.cramped, cramped);
        let plan = planned.plan.expect("a plan");
        assert_eq!(plan.scenes.len(), 6, "the scene placed nearest");
        assert!(
            !plan.characters[1].looks.contains("skin"),
            "the looks kept as they were"
        );
        assert!(
            planned.notes.iter().any(|n| n.contains("question 2")),
            "{:?}",
            planned.notes
        );
    }
}

/// An answer cut off at its room keeps every whole scene (nothing asked);
/// only one with nothing to
/// draw is refused (for good: kept as no story), and a song is never
/// asked twice from the start.
#[test]
fn only_an_answer_with_nothing_to_draw_is_refused() {
    let cut = Written {
        text: GOOD[..GOOD.find("Close view of father").unwrap()].to_owned(),
        stopped: false,
        ..Written::default()
    };
    let fake = Fake::new(vec![says(READING), Ok(cut)]);
    let (planned, _) = planned_by(&fake);
    let plan = planned.plan.expect("a plan");
    assert_eq!(plan.scenes.len(), 3);
    assert!(
        planned.tries.iter().all(|t| t.follow_up.is_none()),
        "nothing asked"
    );
    let cut_off = format!("cut off at {MOST_ANSWER} tokens");
    assert!(planned.notes.iter().any(|n| n.contains(&cut_off)));
    let fake = Fake::new(vec![says(READING), says("I would rather not say.")]);
    let (planned, told) = planned_by(&fake);
    let Err(Failure::Refused(why)) = &planned.plan else {
        panic!("refused: {:?}", planned.plan);
    };
    assert!(why.starts_with(check::NOTHING), "{why}");
    assert_eq!(fake.asked.borrow().len(), 2, "not asked again");
    assert!(told.ends_with(&format!("\nNo story for this song: {why}\n")));
    for failure in [
        Failure::Short("too long".into()),
        Failure::Model("device lost".into()),
    ] {
        let fake = Fake::new(vec![Err(failure.clone())]);
        let (planned, _) = planned_by(&fake);
        assert_eq!(planned.plan, Err(failure));
        assert!(planned.tries.is_empty());
    }
}

/// A song with no timed sung lines is not asked at all: it has no story,
/// and the writer is never called (it has no answer to give).
#[test]
fn a_song_with_no_lines_is_not_asked() {
    let mut silent = song();
    silent.lines.clear();
    let fake = Fake::new(vec![]);
    let mut told = String::new();
    let planned = plan(
        &fake,
        &silent,
        (&Looked::default(), CONTEXT),
        &mut |heard| {
            if let Story::Words(words) = heard {
                told.push_str(&words);
            }
        },
    );
    assert_eq!(planned.plan, Err(Failure::Refused(NO_LINES.into())));
    assert!(planned.tries.is_empty() && fake.words().is_empty());
    assert!(told.contains(NO_LINES));
}

/// What is kept is read back the same, a plan or that there is none; one
/// made by another version or for another ask is not read, nor one of
/// another schema; one short of room with the context it had.
#[test]
fn a_plan_is_kept_with_what_made_it() {
    let plan = crate::core::story::tests::planned(GOOD);
    let asked = "0123456789abcdef";
    let text = to_text(
        asked,
        &Kept::Plan {
            plan: Box::new(plan.clone()),
            settled_short_at: None,
        },
    );
    assert!(text.starts_with("jodeldiplom-cache story-plan 8 by "));
    for schema in [STORY_PLAN.version - 1, STORY_PLAN.version + 1] {
        let other = text.replacen("story-plan 8", &format!("story-plan {schema}"), 1);
        assert_eq!(from_text(&other, asked), None, "schema {schema}");
    }
    assert_eq!(
        from_text(&text, asked),
        Some(Kept::Plan {
            plan: Box::new(plan.clone()),
            settled_short_at: None
        })
    );
    // Settled short of room: with the context it was settled in.
    let settled = Kept::Plan {
        plan: Box::new(plan),
        settled_short_at: Some(CONTEXT),
    };
    assert_eq!(from_text(&to_text(asked, &settled), asked), Some(settled));
    assert_eq!(from_text(&text, "fedcba9876543210"), None, "another ask");
    let older = text.replace(&format!("{MADE} {VERSION}"), &format!("{MADE} 0"));
    assert_eq!(from_text(&older, asked), None, "another maker");
    let none = to_text(asked, &Kept::NoStory("too few\nscenes".into()));
    assert_eq!(
        from_text(&none, asked),
        Some(Kept::NoStory("too few scenes".into()))
    );
    let short = Kept::Short {
        context: CONTEXT,
        why: "the thought did not end".into(),
    };
    assert_eq!(from_text(&to_text(asked, &short), asked), Some(short));
}

/// A job runs its plan, tells it and keeps it, found again for the song
/// as it is asked (other words: planned again), whatever context wrote
/// it; a song that has no story is kept as such (nothing to draw, its
/// thought at its most too), one short of room with the context it had; a
/// model that failed is not kept.
#[test]
fn a_job_keeps_what_it_planned_for_the_song_as_asked() {
    let dir = jodel_testkit::TempDir::new("story");
    let file = dir.join("song.flac");
    durable::write_atomic(&file, b"not really a song").unwrap();
    let mut told = Vec::new();
    let tell = &mut |story: Story| told.push(story);
    let job = StoryJob::new(file.clone(), song(), None, dir.join("stories"));
    assert_eq!(job.kept(), None, "none kept yet");
    let failed = Fake::new(vec![Err(Failure::Model("device lost".into()))]);
    assert!(matches!(
        job.run(&failed, CONTEXT, tell),
        Err(Failure::Model(_))
    ));
    assert_eq!(job.kept(), None, "a model's failure is not kept");
    let plan = job
        .run(
            &Fake::new(vec![says(UNKNOWN), says(READING), says(GOOD)]),
            CONTEXT,
            tell,
        )
        .unwrap();
    assert_eq!(
        job.kept(),
        Some(Kept::Plan {
            plan: Box::new(plan),
            settled_short_at: None
        })
    );
    let mut other = song();
    other.lines[0].text = "I ran down to the harbour".into();
    let other = StoryJob::new(file.clone(), other, None, dir.join("stories"));
    assert_eq!(other.kept(), None, "other words, another ask");
    let refused = Fake::new(vec![says(UNKNOWN), says(READING), says("no plan")]);
    assert!(matches!(
        other.run(&refused, CONTEXT, tell),
        Err(Failure::Refused(_))
    ));
    assert!(told.iter().any(|s| matches!(s, Story::Words(_))));
    assert!(matches!(other.kept(), Some(Kept::NoStory(_))));
    // A thought cut off by the context: kept with that context.
    let job = |line: &str| {
        let mut song = song();
        song.lines[0].text = line.into();
        StoryJob::new(file.clone(), song, None, dir.join("stories"))
    };
    let endless = |tokens| Written {
        thinking: true,
        thought_tokens: tokens,
        thought_room: tokens,
        ..Written::default()
    };
    let fourth = job("I flew over the harbour");
    let short = fourth.run(
        &Fake::new(vec![says(UNKNOWN), Ok(endless(3_000))]),
        CONTEXT,
        &mut |_| {},
    );
    assert!(matches!(short, Err(Failure::Short(_))));
    assert!(matches!(
        fourth.kept(),
        Some(Kept::Short {
            context: CONTEXT,
            ..
        })
    ));
    // A thought that runs to its most: none, whatever the context.
    let fifth = job("I sailed out of the harbour");
    let cut = fifth.run(
        &Fake::new(vec![
            says(UNKNOWN),
            says(READING),
            Ok(endless(MOST_THOUGHT)),
        ]),
        CONTEXT,
        &mut |_| {},
    );
    assert!(matches!(cut, Err(Failure::CutOff(_))));
    assert!(matches!(fifth.kept(), Some(Kept::NoStory(_))));
}

/// The whole job on the model, end to end: `JODEL_GEMMA` names the
/// model's file, `JODEL_GEMMA_VISION` its vision tower's and
/// `JODEL_STORY_SONG` a song as the plan is made from it (a [`Song`] as
/// JSON), `JODEL_STORY_COVER` its cover (a PNG) where it has one; skipped
/// where any of the first three is not there. The song is planned twice,
/// the same answers both times (greedy), the plan read whole; the plan,
/// the answers (the
/// follow-up's too), what was mended and the times go to the folder
/// `JODEL_STORY_OUT` names, where it names one.
#[test]
#[ignore = "runs the language model: JODEL_GEMMA, JODEL_GEMMA_VISION, JODEL_STORY_SONG"]
fn a_song_is_planned_on_the_model() {
    let var = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let (Some(model), Some(vision), Some(input)) = (
        var("JODEL_GEMMA"),
        var("JODEL_GEMMA_VISION"),
        var("JODEL_STORY_SONG"),
    ) else {
        eprintln!("skipped: JODEL_GEMMA, JODEL_GEMMA_VISION and JODEL_STORY_SONG name them");
        return;
    };
    if !model.exists() || !vision.exists() {
        eprintln!(
            "skipped: no model at {} or {}",
            model.display(),
            vision.display()
        );
        return;
    }
    let song: Song =
        serde_json::from_str(&std::fs::read_to_string(&input).expect("the song")).expect("a song");
    let cover = var("JODEL_STORY_COVER").map(|c| image::open(c).expect("the cover").to_rgb8());
    let started = std::time::Instant::now();
    let file = jodel_tensors::gguf::Gguf::open(&vision).expect("its vision tower");
    let model_ = StoryModel {
        gemma: Gemma::open(&model, jodel_gpu::Precision::Fast).expect("the model"),
        eyes: GemmaVision::new(&file).expect("its vision tower"),
    };
    let loaded = started.elapsed();
    let eyes = GemmaVision::footprint(&file)
        .expect("its footprint")
        .total();
    let mut runs = Vec::new();
    for _ in 0..2 {
        let started = std::time::Instant::now();
        let mut prose = String::new();
        let context = context(&model, eyes).expect("its context");
        let looked = before_plan(&model_, &song, cover.as_ref(), context).expect("a look");
        let planned = plan(&model_, &song, (&looked, context), &mut |heard| {
            if let Story::Words(words) = heard {
                prose.push_str(&words);
            }
        });
        runs.push((looked, planned, prose, started.elapsed()));
    }
    let (looked, first, prose, took) = &runs[0];
    let mut report = format!(
        "models loaded in {:.1} s on {}; GPU memory held {:.0} MB\n",
        loaded.as_secs_f64(),
        model_.gemma.gpu_name(),
        (model_.gemma.held().total() + model_.eyes.gpu_bytes()) as f64 / f64::from(1 << 20)
    );
    for (k, (looked, planned, _, took)) in runs.iter().enumerate() {
        report.push_str(&format!("run {k}: {:.1} s\n", took.as_secs_f64()));
        for (what, w) in &looked.turns {
            report.push_str(&format!(
                "  the {what}: prompt {} tokens in {:.2} s (the cover's: the vision tower's time in \
                 it); answer {} tokens in {:.1} s\n",
                w.prompt_tokens,
                w.prompt_time.as_secs_f64(),
                w.answer_tokens,
                w.answer_time.as_secs_f64(),
            ));
        }
        for t in &planned.tries {
            let w = &t.written;
            report.push_str(&format!(
                "  {}prompt {} tokens in {:.2} s; thought {}; answer {} tokens in {:.1} s ({:.0} a second){}\n",
                if t.follow_up.is_some() { "follow-up: " } else { "" },
                w.prompt_tokens,
                w.prompt_time.as_secs_f64(),
                w.thought_tokens,
                w.answer_tokens,
                w.answer_time.as_secs_f64(),
                w.answer_tokens as f64 / w.answer_time.as_secs_f64().max(1e-9),
                if w.stopped { "" } else { "; cut off" },
            ));
        }
    }
    eprintln!("{report}");
    if let Some(out) = std::env::var_os("JODEL_STORY_OUT").map(PathBuf::from) {
        let put = |name: &str, text: &str| {
            durable::write_atomic(&out.join(name), text.as_bytes()).unwrap();
        };
        put("timings.txt", &report);
        put("prose.txt", prose);
        for (k, t) in first.tries.iter().enumerate() {
            put(&format!("answer-{k}.txt"), &t.written.text);
            if let Some(asked) = &t.follow_up {
                put(&format!("follow-up-{k}.txt"), asked);
            }
        }
        put(
            "mended.txt",
            &[&looked.notes[..], &first.notes[..]].concat().join("\n"),
        );
        for (what, w) in &looked.turns {
            put(&format!("{what}-answer.txt"), &w.text);
        }
        if let Ok(plan) = &first.plan {
            put("plan.json", &plan.to_json());
        }
    }
    let answers = |(looked, planned, _, _): &(Looked, Planned, String, Duration)| -> Vec<String> {
        let turns = looked.turns.iter().map(|(_, w)| w.text.clone());
        turns
            .chain(planned.tries.iter().map(|t| t.written.text.clone()))
            .collect()
    };
    assert_eq!(
        answers(&runs[0]),
        answers(&runs[1]),
        "the same song, the same plan"
    );
    let plan = first.plan.as_ref().expect("a plan");
    assert!(!prose.is_empty() && took.as_secs() < 600);
    assert!(!plan.scenes.is_empty());
}
