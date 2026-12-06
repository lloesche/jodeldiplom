//! The two steps on a stand-in writer (no GPU): each try with a seed of its
//! own, a failed try asked again up to [`TRIES`], every try kept in the
//! model's log, no story once a step's tries all fail, a model's failure
//! at once; what is kept for a song read back only for its version and ask.

use std::collections::VecDeque;
use std::sync::Mutex;

use super::*;
use crate::core::story::tests::{song, BOARD, SPLIT};

/// A stand-in writer: its answers in turn (an answer that ends by itself,
/// or a failure), and the words and seed of each ask.
struct Answers {
    answers: Mutex<VecDeque<Result<Written, Failure>>>,
    asked: Mutex<Vec<(String, u32)>>,
}

impl Answers {
    fn new(answers: Vec<Result<Written, Failure>>) -> Answers {
        Answers {
            answers: Mutex::new(answers.into()),
            asked: Mutex::new(Vec::new()),
        }
    }

    /// The words and seeds asked so far.
    fn asked(&self) -> Vec<(String, u32)> {
        self.asked.lock().unwrap().clone()
    }
}

/// An answer that ended by itself, after a thought.
fn said(answer: &str) -> Result<Written, Failure> {
    Ok(Written {
        thought: "Let me think.".into(),
        answer: answer.into(),
        stopped: true,
        ..Written::default()
    })
}

impl Writer for Answers {
    fn write(
        &self,
        words: &str,
        seed: u32,
        _: usize,
        thinking: &mut dyn FnMut(),
    ) -> Result<Written, Failure> {
        self.asked.lock().unwrap().push((words.to_owned(), seed));
        thinking();
        (self.answers.lock().unwrap().pop_front()).expect("an answer left")
    }
}

/// `writer`'s plan of [`song`], its log and what it told.
fn planned(writer: &Answers) -> (Result<Plan, Failure>, ModelLog, Vec<Story>) {
    let mut log = ModelLog::new(None);
    let mut told = Vec::new();
    let plan = Asked {
        writer,
        context: 8192,
        log: &mut log,
        tell: &mut |s| told.push(s),
    }
    .plan(&song());
    (plan, log, told)
}

/// Both steps answered at once: four scenes with their prompts and
/// times, each step's words the owner's, the second given the first's
/// scenes; both tries in the log with their words, seeds, thoughts and
/// answers; the prompts told.
#[test]
fn two_steps_make_a_plan() {
    let writer = Answers::new(vec![said(SPLIT), said(BOARD)]);
    let (plan, log, told) = planned(&writer);
    let plan = plan.expect("a plan");
    let firsts: Vec<usize> = plan.scenes.iter().map(|s| s.first_line).collect();
    assert_eq!(firsts, [0, 4, 6, 10]);
    assert_eq!(
        plan.scenes[1].prompt,
        "Two friends laughing under a grey sky"
    );
    let asked = writer.asked();
    assert_eq!(asked[0].0, ask::split(&song()));
    assert_eq!(asked[1].0, ask::board(&song(), &firsts));
    for (words, seed) in &asked {
        assert!(log.text().contains(words.as_str()));
        assert!(log.text().contains(&format!("seed {seed}")));
    }
    assert!(log.text().contains("Let me think.") && log.text().contains(BOARD.trim()));
    assert_eq!(log.notes().len(), 2);
    assert!(told.contains(&Story::Thinking));
    assert!(told.contains(&Story::Words(
        "4. A lighthouse turning over an empty sea\n".into()
    )));
}

/// A try that fails (unreadable, cut off, its thought unended, a count
/// wrong) is asked again with another seed; the third try's answer is
/// taken.
#[test]
fn a_failed_try_is_asked_again_with_another_seed() {
    let cut = Ok(Written {
        answer: "{\"scenes\": [{\"first_line\": 0}".into(),
        stopped: false,
        ..Written::default()
    });
    let unended = Ok(Written {
        thinking: true,
        thought_tokens: 12_288,
        ..Written::default()
    });
    let writer = Answers::new(vec![
        said("I cannot split this."),
        cut,
        said(SPLIT),
        unended,
        said("{\"prompts\": [\"a\", \"b\"]}"),
        said(BOARD),
    ]);
    let (plan, log, told) = planned(&writer);
    assert_eq!(plan.map(|p| p.scenes.len()), Ok(4));
    let asked = writer.asked();
    assert_eq!(asked.len(), 6);
    let seeds: std::collections::HashSet<u32> = asked.iter().map(|(_, s)| *s).collect();
    assert_eq!(seeds.len(), 6, "a seed of its own each: {asked:?}");
    for why in [
        "no JSON object",
        "its answer was cut off",
        "its thought did not end",
        "2 prompts for 4 scenes",
    ] {
        assert!(log.text().contains(why), "{why} not in the log");
    }
    let failed = told
        .iter()
        .filter(|s| matches!(s, Story::Words(w) if w.contains("try")))
        .count();
    assert_eq!(failed, 4);
}

/// A step whose tries all fail leaves the song with no story, why its
/// last failed said; the second step is never asked.
#[test]
fn three_failed_tries_are_no_story() {
    let many: Vec<String> = (0..20)
        .map(|n| format!("{{\"first_line\": {n}}}"))
        .collect();
    let many = format!("{{\"scenes\": [{}]}}", many.join(", "));
    let writer = Answers::new(vec![said("{}"), said("{\"scenes\": []}"), said(&many)]);
    let (plan, log, _) = planned(&writer);
    let failure = plan.expect_err("no story");
    assert!(failure.for_good());
    assert!(failure.why().contains("3 tries failed") && failure.why().contains("more than 16"));
    assert_eq!(writer.asked().len(), TRIES);
    assert_eq!(log.notes().len(), TRIES);
}

/// The model failing fails the plan at once, not kept; a song with no
/// lines asks nothing.
#[test]
fn a_model_s_failure_is_not_the_song_s() {
    let writer = Answers::new(vec![said(SPLIT), Err(Failure::Model("lost".into()))]);
    let (plan, log, _) = planned(&writer);
    assert_eq!(plan, Err(Failure::Model("lost".into())));
    assert!(!Failure::Model("lost".into()).for_good());
    assert!(log.text().contains("not answered: lost"));
    let writer = Answers::new(Vec::new());
    let none = Song {
        lines: Vec::new(),
        ..song()
    };
    let got = plan_of(&writer, &none);
    assert_eq!(got, Err(Failure::NoStory(NO_LINES.into())));
    assert!(writer.asked().is_empty());
}

/// [`plan`] of `song` with `writer`, its log let go.
fn plan_of(writer: &Answers, song: &Song) -> Result<Plan, Failure> {
    Asked {
        writer,
        context: 8192,
        log: &mut ModelLog::new(None),
        tell: &mut |_| {},
    }
    .plan(song)
}

/// What is kept reads back for its version and its ask only.
#[test]
fn what_is_kept_reads_back_for_its_ask() {
    let plan = crate::core::story::plan(&[0, 6], vec!["a".into(), "b".into()]);
    for kept in [
        Kept::Plan(Box::new(plan)),
        Kept::NoStory("the scenes: 3 tries failed".into()),
    ] {
        let text = to_text("abc", &kept);
        assert_eq!(from_text(&text, "abc"), Some(kept));
        assert_eq!(from_text(&text, "abd"), None, "another ask");
        let older = text.replace(&format!("{MADE} {VERSION}"), &format!("{MADE} 8"));
        assert_eq!(from_text(&older, "abc"), None, "another version");
    }
}

/// A plan kept for the song's lines as another timing had them (a line
/// left out that its words had no time for) is kept for its lines now:
/// what it was asked read back from its model log and checked against
/// its hash, its scenes' first lines found among the lines now, and kept
/// again for the ask now; no model asked. A log of another ask keeps
/// nothing.
#[test]
fn a_plan_kept_for_lines_timed_otherwise_is_kept() {
    let dir = jodel_testkit::TempDir::new("story-before");
    let now = song();
    let mut then = now.clone();
    then.lines.remove(3);
    let path = dir.join("a.flac");
    let old = StoryJob::new(path.clone(), then.clone(), dir.to_path_buf());
    let plan = crate::core::story::plan(&[0, 6], vec!["a".into(), "b".into()]);
    let write = |words: &str| {
        durable::write_atomic(
            &old.file(),
            to_text(&old.hash, &Kept::Plan(Box::new(plan.clone()))).as_bytes(),
        )
        .unwrap();
        let mut log = old.log();
        log.tried("scenes", 1, 7, words, &Written::default(), None);
        log.keep();
    };
    let job = StoryJob::new(path, now, dir.to_path_buf());
    write("other words");
    assert_eq!(job.kept(), None, "a log of another ask");
    write(&ask::split(&then));
    let Some(Kept::Plan(kept)) = job.kept() else {
        panic!("kept");
    };
    let firsts: Vec<usize> = kept.scenes.iter().map(|s| s.first_line).collect();
    assert_eq!(firsts, [0, 7]);
    let text = std::fs::read_to_string(job.file()).unwrap();
    assert_eq!(
        from_text(&text, &job.hash),
        Some(Kept::Plan(kept)),
        "kept for now"
    );
}

/// The model's log is written as it goes as the plan's unfinished one;
/// kept with a result, it becomes the song's, the one before set aside
/// once; a run that keeps nothing leaves the kept logs as they were.
#[test]
fn the_model_s_log_is_kept_beside_the_plan_with_its_result() {
    let dir = jodel_testkit::TempDir::new("story-log");
    let plan = dir.join("0123.txt");
    let read = |ext: &str| std::fs::read_to_string(plan.with_extension(ext)).unwrap_or_default();
    for run in ["first", "second"] {
        let mut log = ModelLog::new(Some(plan.clone()));
        log.none(run);
        assert!(read(log::UNFINISHED).contains(run), "written as it goes");
        log.keep();
    }
    assert!(read(log::EXTENSION).contains("second") && !read(log::EXTENSION).contains("first"));
    assert!(read(log::PREVIOUS).contains("first"));
    assert!(!plan.with_extension(log::UNFINISHED).exists());
    // A run cut short: its log unfinished, the kept ones untouched.
    let mut log = ModelLog::new(Some(plan.clone()));
    log.failed("scenes", 1, 7, "words", "the device was lost");
    assert!(read(log::UNFINISHED).contains("the device was lost"));
    assert!(read(log::EXTENSION).contains("second"));
    assert!(read(log::PREVIOUS).contains("first"));
}
