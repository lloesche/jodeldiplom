//! The two steps on a stand-in writer (no GPU): each try with a seed of its
//! own, a failed try asked again up to [`TRIES`], every try kept in the
//! model's log, no story once a step's tries all fail, a model's failure
//! at once; what is kept for a song read back, kept for its song and taken
//! over from before manifests.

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

/// What is kept reads back with the lines it was made from.
#[test]
fn what_is_kept_reads_back_with_its_lines() {
    let plan = crate::core::story::plan(&[0, 6], vec!["a".into(), "b".into()]);
    let lines = vec!["One \\ line".to_owned(), "Two\nlines".to_owned()];
    for kept in [
        Kept::Plan(Box::new(plan)),
        Kept::NoStory("the scenes: 3 tries failed".into()),
    ] {
        let text = kept::to_text(&lines, &kept);
        assert_eq!(kept::from_text(&text), Some((lines.clone(), kept)));
        let older = text.replace("story-plan 10", "story-plan 9");
        assert_eq!(kept::from_text(&older), None, "another version");
    }
}

/// The plan's input is its lines' text: other times for them (the words
/// timed anew) give the same view; another line does not.
#[test]
fn plan_ignores_times_and_untimed_lines() {
    let then = song();
    let mut now = song();
    for line in &mut now.lines {
        (line.start, line.end) = (line.start + 0.25, line.end + 1.0);
    }
    assert_eq!(
        kept::digests(Path::new("a"), &then).unwrap(),
        kept::digests(Path::new("a"), &now).unwrap()
    );
    now.lines.remove(3);
    assert_ne!(
        kept::digests(Path::new("a"), &then).unwrap()[1],
        kept::digests(Path::new("a"), &now).unwrap()[1]
    );
    assert_eq!(
        kept::digests(Path::new("a"), &then).unwrap()[0],
        kept::digests(Path::new("a"), &now).unwrap()[0]
    );
}

/// A plan in the song's folder, its scenes' pictures and parts beside it.
fn planted(dir: &Path) -> (StoryJob, Plan) {
    let job = StoryJob::new(dir.join("a.flac"), song(), dir.to_path_buf());
    let plan = crate::core::story::plan(&[0, 4, 10], vec!["a".into(), "b".into(), "c".into()]);
    let kept = Kept::Plan(Box::new(plan.clone()));
    kept::keep(job.folder(), job.song(), &kept, None).unwrap();
    let scenes = dir.join(crate::store::song::SCENES);
    for name in [
        "scene-00-x.png",
        "scene-00-x.parts",
        "scenes.txt",
        "seeds.txt",
    ] {
        durable::write_atomic(&scenes.join(name), b"x").unwrap();
    }
    (job, plan)
}

/// A song timed anew keeps its plan as it is, nothing written; lyrics
/// respelt keep it too, its scenes carried onto the new lines and kept
/// again; another song's lyrics purge it, its pictures and parts with it
/// (the pictures' seeds stay), to be planned again.
#[test]
fn a_story_stays_for_its_song_and_goes_for_another() {
    let dir = jodel_testkit::TempDir::new("story-same");
    let (job, plan) = planted(&dir);
    let manifest = crate::store::pieces::commit::manifest_path(
        &dir,
        crate::store::pieces::registry::piece(crate::store::pieces::registry::STORY_PLAN).id,
    );
    let before = std::fs::read(&manifest).unwrap();
    let mut timed = song();
    for line in &mut timed.lines {
        line.start += 0.5;
    }
    let again = StoryJob::new(job.path().to_owned(), timed, dir.to_path_buf());
    assert_eq!(
        again.kept().unwrap(),
        Some(Kept::Plan(Box::new(plan.clone())))
    );
    assert_eq!(std::fs::read(&manifest).unwrap(), before, "nothing written");
    let mut respelt = song();
    respelt.lines.insert(
        1,
        crate::core::story::Line {
            start: 10.0,
            end: 11.0,
            text: "Oh oh".into(),
        },
    );
    respelt.lines[5].text = "Carry me ova the water".into();
    let again = StoryJob::new(job.path().to_owned(), respelt, dir.to_path_buf());
    let Some(Kept::Plan(carried)) = again.kept().unwrap() else {
        panic!("kept");
    };
    let firsts: Vec<usize> = carried.scenes.iter().map(|s| s.first_line).collect();
    assert_eq!(firsts, [0, 5, 11]);
    assert_ne!(std::fs::read(&manifest).unwrap(), before, "kept again");
    assert_eq!(
        again.kept().unwrap(),
        Some(Kept::Plan(carried)),
        "and stands"
    );
    let scenes = dir.join(crate::store::song::SCENES);
    assert!(scenes.join("scene-00-x.png").is_file());
    let mut other = song();
    for (k, line) in other.lines.iter_mut().enumerate() {
        line.text = format!("Red dust rising number {k} on a highway far from here");
    }
    let another = StoryJob::new(job.path().to_owned(), other, dir.to_path_buf());
    assert_eq!(another.kept().unwrap(), None, "planned again");
    assert!(!manifest.exists());
    for gone in ["scene-00-x.png", "scene-00-x.parts", "scenes.txt"] {
        assert!(!scenes.join(gone).exists(), "{gone}");
    }
    assert!(scenes.join("seeds.txt").is_file());
}

/// A story purged with research mode off leaves research mode's Gaussians
/// alone, their files and their manifest; on, both go together, with
/// Flash3D's as always.
#[test]
fn a_purge_touches_research_mode_s_gaussians_only_in_research_mode() {
    use crate::store::pieces::commit::manifest_path;
    use crate::store::pieces::registry::{SCENE_SHARP, SCENE_SPLATS};
    let dir = jodel_testkit::TempDir::new("story-purge-research");
    let scenes = dir.join(crate::store::song::SCENES);
    let (sharp, flash) = (
        scenes.join("scene-00-x.sharp"),
        scenes.join("scene-00-x.splats"),
    );
    let manifests = [SCENE_SHARP, SCENE_SPLATS].map(|id| manifest_path(&dir, id));
    let plant = || {
        for file in [&sharp, &flash].into_iter().chain(&manifests) {
            durable::write_atomic(file, b"x").unwrap();
        }
    };
    plant();
    kept::purge_with(&dir, false).unwrap();
    assert!(!flash.exists() && !manifests[1].exists(), "Flash3D's go");
    assert!(
        sharp.is_file() && manifests[0].is_file(),
        "research mode's stay"
    );
    plant();
    kept::purge_with(&dir, true).unwrap();
    for gone in [&sharp, &flash].into_iter().chain(&manifests) {
        assert!(!gone.exists(), "{}", gone.display());
    }
}

/// Judging only reads: lyrics respelt are judged to be carried, another
/// song's to be purged, and nothing is written or removed until it is
/// applied; a plan kept before manifests left beside one goes once it is.
#[test]
fn judging_reads_only_and_a_leftover_old_plan_goes() {
    let dir = jodel_testkit::TempDir::new("story-judge");
    let (job, _) = planted(&dir);
    let manifest = crate::store::pieces::commit::manifest_path(
        &dir,
        crate::store::pieces::registry::piece(crate::store::pieces::registry::STORY_PLAN).id,
    );
    let before = std::fs::read(&manifest).unwrap();
    let mut respelt = song();
    respelt.lines[0].text = "We walked down to the harbour".into();
    let again = StoryJob::new(job.path().to_owned(), respelt, dir.to_path_buf());
    assert!(matches!(again.judge(), Ok(kept::Judged::Carry { .. })));
    let mut other = song();
    for line in &mut other.lines {
        line.text = "Neon cactus by the motel pool".into();
    }
    let another = StoryJob::new(job.path().to_owned(), other, dir.to_path_buf());
    assert!(matches!(another.judge(), Ok(kept::Judged::Purge { .. })));
    assert_eq!(std::fs::read(&manifest).unwrap(), before, "nothing written");
    let scenes = dir.join(crate::store::song::SCENES);
    assert!(scenes.join("scene-00-x.png").is_file(), "nothing purged");
    let old = dir.join(crate::store::song::STORY);
    durable::write_atomic(&old, b"an older plan").unwrap();
    assert!(job.kept().unwrap().is_some());
    assert!(!old.exists(), "the old plan beside a manifest goes");
}

/// A plan that cannot be read now (its manifest held, here a folder) is
/// an error, not a song to plan again: nothing is planned nor purged.
#[test]
fn a_plan_not_read_now_is_not_planned_again() {
    let dir = jodel_testkit::TempDir::new("story-held");
    let (job, _) = planted(&dir);
    let manifest = crate::store::pieces::commit::manifest_path(
        &dir,
        crate::store::pieces::registry::piece(crate::store::pieces::registry::STORY_PLAN).id,
    );
    std::fs::remove_file(&manifest).unwrap();
    durable::create_dir_all(&manifest).unwrap();
    assert!(job.judge().is_err());
    assert!(job.kept().is_err());
    let scenes = dir.join(crate::store::song::SCENES);
    assert!(scenes.join("scene-00-x.png").is_file());
}

/// A plan kept before manifests (`story.txt`) that still stands by the rule
/// it was kept by is taken over, not planned again: committed with a
/// manifest saying so, its old file gone. One of another ask is not.
#[test]
fn stale_story_is_adopted_not_planned_again() {
    let dir = jodel_testkit::TempDir::new("story-adopt");
    let job = StoryJob::new(dir.join("a.flac"), song(), dir.to_path_buf());
    let plan = crate::core::story::plan(&[0, 6], vec!["a".into(), "b".into()]);
    let legacy = |asked: &str| {
        crate::store::cache::Schema::cache("story-plan", 9).wrap(&format!(
            "made story 9\nasked {asked}\nplan\n{}\n",
            plan.to_json()
        ))
    };
    let old = dir.join(crate::store::song::STORY);
    durable::write_atomic(&old, legacy("0123456789abcdef").as_bytes()).unwrap();
    assert_eq!(job.kept().unwrap(), None, "another ask: planned again");
    assert!(old.is_file());
    let asked = kept::legacy_asked(job.song());
    durable::write_atomic(&old, legacy(&asked).as_bytes()).unwrap();
    assert_eq!(
        job.kept().unwrap(),
        Some(Kept::Plan(Box::new(plan.clone())))
    );
    assert!(!old.exists(), "taken over");
    let m = crate::store::pieces::commit::read(
        &dir,
        crate::store::pieces::registry::piece(crate::store::pieces::registry::STORY_PLAN).id,
    )
    .unwrap()
    .unwrap();
    assert_eq!(m.adopted.as_deref(), Some("story.txt, made story 9"));
    assert_eq!(job.kept().unwrap(), Some(Kept::Plan(Box::new(plan))));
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

/// A story's manifest as the first player with manifests (stage 1) wrote
/// it, whole. Today's registry reads it and judges it current, so the
/// upgrade plans no story again (a relabelled input, a view's bytes
/// changed, would plan every story again and let its pictures go); and
/// today's player writes the very same manifest for the same plan.
#[test]
fn a_stage_one_story_manifest_still_stands() {
    use crate::store::pieces::registry::{piece, STORY_PLAN};
    use crate::store::pieces::{check, commit, manifest::Manifest, State};
    let dir = jodel_testkit::TempDir::new("story-stage-one");
    let folder = dir.to_path_buf();
    let song = song();
    let m = Manifest::from_text(STAGE_ONE).expect("read by today's player");
    let now = kept::digests(&folder, &song).unwrap();
    assert_eq!(
        check::judge(piece(STORY_PLAN), Some(&m), &now),
        State::Current
    );
    let plan = crate::core::story::plan(&[0, 4], vec!["a quay".into(), "a boat".into()]);
    kept::keep(&folder, &song, &Kept::Plan(Box::new(plan)), None).unwrap();
    let text = std::fs::read_to_string(commit::manifest_path(&folder, STORY_PLAN)).unwrap();
    assert_eq!(text, STAGE_ONE);
}

/// [`a_stage_one_story_manifest_still_stands`]'s manifest, as stage 1 wrote
/// it for [`song`] and a plan of two scenes.
const STAGE_ONE: &str = "jodeldiplom-piece 1\n\
piece story-plan\n\
format story-plan 10\n\
maker story 9 xxh3=7db473dced38475c55058db6afc28aee\n\
input song title-artist/1 xxh3=42ff10e5e3c9d5f0522a4b50c3e4492c\n\
input lyrics-text sung-lines/1 xxh3=95f72211405c37ba8a1e0a4112729c12\n\
input model:gemma weights/1 sha256=85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87\n\
output story.dac25fc7be057162.txt xxh3=dac25fc7be057162b7ac056ea2e36856 bytes=608\n\
side story.model.txt\n\
side story.model-previous.txt\n\
side story.model-unfinished.txt\n\
end xxh3=e87dcfddc4d4ce46c0ff116017866dab\n";
