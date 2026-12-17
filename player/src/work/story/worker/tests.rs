//! Stories on stand-in models (no GPU): a round looking at every song,
//! then planning, then encoding, then drawing, then taking the scenes
//! apart, then each camera model's Gaussians and their limits, the models
//! asked only for work; each song told working in its turns and ready
//! only once all of it is made (a camera model failing or not there: not
//! now); what is kept and drawn again (a song of
//! a real length drawn once); the scenes described with their times; a
//! song no longer wanted given up between its pictures; no
//! models, or no timed lines, no story; the thread taking up the songs
//! wanted, in their order, their lyrics settled again too, each round once
//! the queue has settled. The models'
//! turns among threads are the stages' (`crate::work::stages`); the whole
//! of it on the real models, from the app, is `tests/story.rs`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use jodel_gpu::image::{Embeds, Picture};
use jodel_gpu::vision::prep::Rgb;
use jodel_gpu::vision::Depth;
use jodel_lyrics::{Line as Sung, Source, Word};
use jodel_testkit::TempDir;

use super::*;
use crate::clock::AppClock;
use crate::core::story::tests::{song, BOARD, SPLIT};
use crate::core::story::SCENE;
use crate::work::scenes::ByRed;
use crate::work::story::draw::{Encoder, Painter};
use crate::work::story::{Writer, Written};

/// A song's length, seconds: not a round one, as no real song's is.
const LENGTH: f64 = 213.4567;

/// The songs' rate: one their length in seconds has no end of decimals at.
const RATE: u32 = 7_000;

/// The songs' frames: [`LENGTH`] at [`RATE`], as near as there are.
fn frames() -> usize {
    (LENGTH * f64::from(RATE)) as usize
}

/// What the stand-in models did, in order.
type Log = Arc<Mutex<Vec<String>>>;

/// Stand-in models: the language model answers step 1 with `split` and
/// step 2 with `board` (no thought), the encoder encodes a prompt as its
/// length, the image model paints a picture of its seed's colour
/// (`painted` counting them; where `gate` says, it waits after its picture
/// of that count until let go), the scenes are taken apart by their red;
/// each logs what it does (a song's plan once); none runs where `none`
/// (and the language model has no context), the encoder fails where
/// `no_encoder`. They take their turns in stages of their own (made on
/// their first turn, with no card to plan by), so that a test's turns wait
/// for no other test's.
struct Fakes {
    stages: OnceLock<Stages>,
    log: Log,
    split: Mutex<String>,
    board: Mutex<String>,
    painted: AtomicUsize,
    gate: Mutex<Option<(usize, Receiver<()>)>>,
    none: bool,
    no_encoder: bool,
    /// The camera models there, whose Gaussians are made too (every one,
    /// as setup gets them with a GPU); one not there says so.
    cameras: &'static [Maker],
    /// The camera models that fail while they are listed ("out of
    /// memory", each logged "SHARP fails").
    failing: Mutex<Vec<Maker>>,
    /// Whether the moods are heard too.
    moods: bool,
    /// Whether the scenes' limits are measured too (each logged
    /// "SHARP limits").
    measures: bool,
}

impl Fakes {
    fn new() -> Fakes {
        Fakes {
            stages: OnceLock::new(),
            log: Log::default(),
            split: Mutex::new(SPLIT.to_owned()),
            board: Mutex::new(BOARD.to_owned()),
            painted: AtomicUsize::new(0),
            gate: Mutex::new(None),
            none: false,
            no_encoder: false,
            cameras: &Maker::ALL,
            failing: Mutex::new(Vec::new()),
            moods: false,
            measures: true,
        }
    }

    /// The pictures painted so far.
    fn painted(&self) -> usize {
        self.painted.load(Ordering::SeqCst)
    }

    /// Runs where there are models.
    fn up(&self) -> Result<(), String> {
        if self.none {
            return Err("no GPU".into());
        }
        Ok(())
    }

    /// The log, emptied.
    fn took(&self) -> Vec<String> {
        std::mem::take(&mut *self.log.lock().unwrap())
    }

    /// `what` logged.
    fn did(&self, what: String) {
        self.log.lock().unwrap().push(what);
    }
}

/// The stand-ins as their kinds of model.
struct Writes<'a>(&'a Fakes);
struct Encodes<'a>(&'a Fakes);
struct Paints<'a>(&'a Fakes);

impl Writer for Writes<'_> {
    fn write(
        &self,
        words: &str,
        _: u32,
        _: usize,
        _: &mut dyn FnMut(),
    ) -> Result<Written, Failure> {
        let answer = match words.starts_with(crate::core::story::ask::SPLIT) {
            true => self.0.split.lock().unwrap().clone(),
            false => self.0.board.lock().unwrap().clone(),
        };
        Ok(Written {
            answer,
            stopped: true,
            ..Written::default()
        })
    }
}

impl Encoder for Encodes<'_> {
    fn encode(&mut self, prompt: &str) -> Result<Embeds, String> {
        self.0.did("encode".into());
        Ok(Embeds {
            values: vec![prompt.len() as f32],
        })
    }
}

impl Painter for Paints<'_> {
    fn paint(
        &mut self,
        _: &Embeds,
        seed: u64,
        (width, height): (usize, usize),
    ) -> Result<Picture, String> {
        // As the image model's first submission would be: refused where the
        // job was stopped for the song sung.
        jodel_gpu::pace::checkpoint()?;
        self.0.did(paint((width, height)));
        let n = self.0.painted.fetch_add(1, Ordering::SeqCst) + 1;
        if let Some((at, go)) = &*self.0.gate.lock().unwrap() {
            if n == *at {
                go.recv().expect("let go");
            }
        }
        // A sixteenth of the size asked: the drawing keeps the picture it
        // is given, and a small one keeps its file, its reading back and
        // its taking apart cheap (a debug build's PNG of
        // 1344 × 768 took most of these tests' time).
        let (width, height) = (width.div_ceil(SMALL), height.div_ceil(SMALL));
        Ok(Picture {
            width,
            height,
            rgb: vec![seed as u8; width * height * 3],
        })
    }
}

/// How much smaller the stand-in painter paints than asked.
const SMALL: usize = 16;

/// The scenes' stand-in nets ([`ByRed`]'s depth) finding no
/// faces: the built-in face detector is the scenes' own to test, and on
/// every scene of a round it was most of these tests' time (a debug
/// build's network on the processor, slower still on a loaded machine).
struct Faceless(ByRed);

impl scenes::SceneNets for Faceless {
    fn depth(&self, picture: &Rgb) -> Result<Depth, String> {
        self.0.depth(picture)
    }

    fn faces(&self, _: &image::RgbImage) -> Vec<scenes::Face> {
        Vec::new()
    }
}

/// One Gaussian of the picture of `hash`.
fn one_gaussian(hash: &str) -> scenes::splats::Splats {
    scenes::splats::Splats {
        picture: hash.into(),
        focal_x: 0.96,
        focal_y: 1.68,
        surface: 1,
        grid: (4, 4),
        means: vec![[0.0, 0.0, 2.0]],
        opacity: vec![1.0],
        scales: vec![[0.01; 3]],
        rotations: vec![[1.0, 0.0, 0.0, 0.0]],
        colours: vec![[1, 2, 3]],
    }
}

/// The fakes as a camera model's network.
struct OneCamera<'a>(&'a Fakes, Maker);

/// One Gaussian a picture as the camera model's, each logged ("SHARP
/// splats").
impl scenes::camera::CameraNets for OneCamera<'_> {
    fn gaussians(&self, _: &Rgb, hash: &str) -> Result<scenes::splats::Splats, String> {
        self.0.did(format!("{} splats", self.1.label()));
        Ok(one_gaussian(hash))
    }
}

/// How a picture painted is logged.
fn paint((w, h): (usize, usize)) -> String {
    format!("paint {w}x{h}")
}

/// What the stand-ins log of the camera models' turns for `songs` songs,
/// `n` scenes each owed every model's Gaussians: each model's turn for
/// every song (named, then each scene's Gaussians made and measured), the
/// models in their order.
fn three_d_log(songs: usize, n: usize) -> Vec<String> {
    let mut log = Vec::new();
    for maker in camera::CAMERAS.map(|c| c.maker) {
        let label = maker.label();
        for _ in 0..songs {
            log.push(label.to_owned());
            for _ in 0..n {
                log.extend([format!("{label} splats"), format!("{label} limits")]);
            }
        }
    }
    log
}

/// What a song of `n` scenes, each owed every model's Gaussians, is told
/// of the camera models' turns: working in each, each scene begun.
fn three_d_news(n: usize) -> Vec<String> {
    let mut news = Vec::new();
    for maker in camera::CAMERAS.map(|c| c.maker) {
        news.push("on".to_owned());
        news.extend((1..=n).map(|k| format!("{} {k} of {n}", maker.label())));
        news.push("off".to_owned());
    }
    news
}

/// Songs of their own (not the same silence) at `paths`: each its own
/// folder.
fn own_songs(paths: &[PathBuf]) {
    for (k, path) in paths.iter().enumerate() {
        let mut samples = vec![0i16; frames()];
        samples[0] = k as i16 + 1;
        durable::write_atomic(path, &jodel_dsp::wav::pcm16(RATE, 1, &samples)).unwrap();
    }
}

impl Models for Fakes {
    fn stages(&self) -> &Stages {
        self.stages
            .get_or_init(|| Stages::planned(AppClock::default(), || None))
    }

    fn context(&self) -> Result<usize, String> {
        self.up()?;
        Ok(jodel_gpu::llm::LEAST_CONTEXT)
    }

    fn plan(&self, job: &StoryJob, tell: &mut dyn FnMut(Story)) -> Result<Plan, Failure> {
        self.up().map_err(Failure::Model)?;
        let context = self.context().map_err(Failure::Model)?;
        self.did("plan".into());
        job.run(&Writes(self), context, tell)
    }

    fn encode(&self, drawing: &Drawing) -> Result<Encoded, String> {
        self.up()?;
        if self.no_encoder {
            self.did("no encoder".into());
            return Err("out of memory".into());
        }
        drawing.encode(&mut Encodes(self))
    }

    fn draw(
        &self,
        drawing: &Drawing,
        encoded: &mut Encoded,
        still: &dyn Fn() -> bool,
        tell: &mut dyn FnMut(Story),
    ) -> Result<Drawn, String> {
        self.up()?;
        drawing.draw(encoded, &mut Paints(self), still, tell)
    }

    fn take_apart(
        &self,
        scenes: &Scenes,
        store: &SceneStore,
        still: &dyn Fn() -> bool,
    ) -> Result<TakenApart, String> {
        self.up()?;
        self.did("cut".into());
        let nets = Faceless(ByRed::default());
        scenes::take_apart(scenes, store, &nets, still)
    }

    fn makes(&self, maker: Maker) -> Result<(), String> {
        match self.cameras.contains(&maker) {
            true => Ok(()),
            false => Err(format!("{}'s model is not set up", maker.label())),
        }
    }

    fn hears(&self) -> bool {
        self.moods
    }

    fn moods(&self, clips: &[jodel_gpu::clap::Patches]) -> Result<Vec<Vec<f32>>, String> {
        self.up()?;
        self.did(format!("moods {}", clips.len()));
        Ok(clips
            .iter()
            .map(|c| jodel_gpu::clap::normalised(c.values[..512].to_vec()))
            .collect())
    }

    fn gaussians(
        &self,
        maker: Maker,
        scenes: &Scenes,
        still: &dyn Fn() -> bool,
        made: &mut scenes::OnSplatted<'_>,
    ) -> Result<TakenApart<Duration>, String> {
        self.up()?;
        self.did(maker.label().into());
        if self.failing.lock().unwrap().contains(&maker) {
            self.did(format!("{} fails", maker.label()));
            return Err("out of memory".into());
        }
        scenes::camera::make_gaussians(maker, scenes, &OneCamera(self, maker), still, made)
    }

    fn measures(&self) -> Result<(), String> {
        match self.measures {
            true => Ok(()),
            false => Err("nothing measures its 3D's limits".into()),
        }
    }

    fn measure(
        &self,
        what: &scenes::limits::Measuring<'_>,
    ) -> Result<crate::core::story_limits::Limits, String> {
        assert!(what.splats.count() > 0 && !what.subjects.is_empty());
        self.did(format!("{} limits", what.maker.label()));
        Ok(crate::core::story_limits::Limits {
            least: crate::core::story_limits::LEAST,
            most: crate::core::story_limits::MOST,
            dolly: scenes::limits::DOLLY,
            rest: 0.0,
            from: 0.0,
        })
    }
}

/// The lyrics of [`song`], every word of a line between its start and
/// its end; `timed` false: none timed at all; `first` the first word.
/// Another song's lyrics, timed: as many lines, none of their words.
fn another() -> Lyrics {
    let mut other = lyrics(true, "Red");
    for (k, line) in other.lines.iter_mut().enumerate() {
        let text = format!("Red dust rising number {k} far from here");
        let (start, end) = (line.words[0].start, line.words.last().and_then(|w| w.end));
        line.words = text.split(' ').map(Word::new).collect();
        line.words[0].start = start;
        line.words.last_mut().expect("a word").end = end;
    }
    other
}

fn lyrics(timed: bool, first: &str) -> Lyrics {
    let mut lines: Vec<Sung> = (song().lines.iter())
        .map(|l| {
            let mut words: Vec<Word> = l.text.split(' ').map(Word::new).collect();
            if timed {
                words[0].start = Some(l.start);
                words.last_mut().expect("a word").end = Some(l.end);
            }
            Sung {
                words,
                ..Sung::default()
            }
        })
        .collect();
    lines[0].words[0].text = first.into();
    Lyrics {
        lines,
        source: Source::Lrclib,
        timing: Default::default(),
    }
}

/// The songs' lyrics as the stand-in lyrics worker settled them: every
/// song's the same, changed by the test.
type Settled = Arc<Mutex<Result<Option<Lyrics>, String>>>;

/// A data folder's places in a new folder for `tag`, and `songs` songs
/// in it ([`frames`] of silence), their lyrics timed; what settles their
/// lyrics.
fn setting(tag: &str, songs: usize) -> (TempDir, Places, Vec<PathBuf>, Settled) {
    let silence = vec![0i16; frames()];
    let dir = TempDir::new(&format!("stories-{tag}"));
    let settled: Settled = Arc::new(Mutex::new(Ok(Some(lyrics(true, "I")))));
    let read = Arc::clone(&settled);
    let kept = crate::store::song::Songs::open(dir.join("songs"));
    let places = Places {
        songs: kept.clone(),
        scenes: SceneStore::new(kept),
        lyrics: Arc::new(move |_| read.lock().unwrap().clone()),
    };
    let paths = (0..songs)
        .map(|k| {
            let path = dir.join(format!("{k:02}.wav"));
            durable::write_atomic(&path, &jodel_dsp::wav::pcm16(RATE, 1, &silence)).unwrap();
            path
        })
        .collect();
    (dir, places, paths, settled)
}

/// The song at `path` with its lyrics settled the first time.
fn wanted(path: &Path) -> StorySong {
    StorySong {
        path: path.to_owned(),
        lyrics: 1,
        extras: crate::work::status::Extras::NONE,
    }
}

/// An outbox, and what it is sent.
fn outbox() -> (Outbox, Receiver<Action>) {
    let (tx, rx) = std::sync::mpsc::channel();
    (Outbox::new(tx, Arc::new(|| {})), rx)
}

/// What `rx` was told, of each song: each scene drawn ("N/M"), a scene
/// begun ("drawing scene N of M"), the steps begun, working ("on",
/// "off") and ready ("story", "none", or "not now: why"); none of its
/// words.
fn told(rx: &Receiver<Action>) -> Vec<(PathBuf, String)> {
    rx.try_iter()
        .filter_map(|action| match action {
            Action::Heard {
                path,
                part: Heard::Story(story),
            } => {
                let said = match story {
                    Story::Words(_) => return None,
                    Story::Scene { index, of, .. } => format!("{index}/{of}"),
                    Story::Drawing(n, of) => format!("drawing scene {n} of {of}"),
                    Story::Planning => "planning".into(),
                    Story::Reading => "reading".into(),
                    Story::Thinking => "thinking".into(),
                    Story::Cutting => "cutting".into(),
                    Story::Moods(m) => format!("moods {} of {}", m.done, m.of),
                    Story::Gaussians(maker, n, of) => format!("{} {n} of {of}", maker.label()),
                    Story::Limits => "limits".into(),
                };
                Some((path, said))
            }
            Action::Working { path, job, on } => {
                assert_eq!(job, Job::Story);
                Some((path, if on { "on" } else { "off" }.into()))
            }
            Action::Ready {
                path, job, facts, ..
            } => {
                assert_eq!(job, Job::Story);
                let said = match facts {
                    Some(Facts::Story {
                        fact: StoryFact::Made,
                        ..
                    }) => "story".into(),
                    Some(Facts::Story {
                        fact: StoryFact::NoStory,
                        ..
                    }) => "none".into(),
                    Some(Facts::Story {
                        fact: StoryFact::NotNow(why),
                        ..
                    }) => format!("not now: {why}"),
                    other => panic!("{other:?}"),
                };
                Some((path, said))
            }
            _ => None,
        })
        .collect()
}

/// What `news` says of the song at `path`.
fn of(news: &[(PathBuf, String)], path: &Path) -> Vec<String> {
    (news.iter())
        .filter(|(p, _)| p == path)
        .map(|(_, n)| n.clone())
        .collect()
}

/// The plan [`SPLIT`] and [`BOARD`] make of [`timed`].
fn good() -> Plan {
    let firsts = crate::core::story::read_split(SPLIT, timed().lines.len()).expect("scenes");
    let prompts = crate::core::story::read_board(BOARD, firsts.len()).expect("prompts");
    crate::core::story::plan(&firsts, prompts)
}

/// [song] as long as the songs written.
fn timed() -> Song {
    Song {
        duration: frames() as f64 / f64::from(RATE),
        ..song()
    }
}

/// The pictures `plan` draws: one a scene.
fn pictures_of(plan: &Plan) -> usize {
    plan.scenes.len()
}

/// The folder of the song at `path`'s scenes in `places`.
fn folder(places: &Places, path: &Path) -> PathBuf {
    places
        .songs
        .folder(path)
        .unwrap()
        .join(crate::store::song::SCENES)
}

/// One round of `songs`, each wanted while `still` says, with `tried`
/// from the rounds before; the songs told to the song playing's story
/// (each once, in the order they first were: their scenes taken apart, or
/// their Gaussians made), and what comes next.
fn next_round(
    songs: &[StorySong],
    (models, places, out): (&Fakes, &Places, &Outbox),
    still: &dyn Fn(&StorySong) -> bool,
    tried: &mut Tried,
) -> (Vec<PathBuf>, Next) {
    let drawn = Mutex::new(Vec::new());
    let on_drawn = |path: &Path| {
        let mut drawn = drawn.lock().unwrap();
        if !drawn.iter().any(|p| p == path) {
            drawn.push(path.to_owned());
        }
    };
    let ask = Ask {
        models,
        places,
        still,
        outbox: out,
        on_drawn: &on_drawn,
        preview: None,
    };
    let next = round(songs, &ask, tried);
    (drawn.into_inner().unwrap(), next)
}

/// [`next_round`]'s songs told finished.
fn round_with(
    songs: &[StorySong],
    with: (&Fakes, &Places, &Outbox),
    still: &dyn Fn(&StorySong) -> bool,
    tried: &mut Tried,
) -> Vec<PathBuf> {
    next_round(songs, with, still, tried).0
}

/// One round of `songs`, each always wanted, as a thread's first.
fn round_of(songs: &[StorySong], models: &Fakes, places: &Places, out: &Outbox) -> Vec<PathBuf> {
    round_with(
        songs,
        (models, places, out),
        &|_| true,
        &mut Tried::default(),
    )
}

/// A round plans every song wanted, then encodes their prompts, then
/// draws their pictures (a song's scenes in order), then takes their scenes
/// apart, then makes each camera model's Gaussians of them (each scene's
/// limits measured as they are made): each song told working in each of
/// its turns with the step begun, each scene begun and told as it lands,
/// and told ready only once every camera model's Gaussians are made. Its
/// folder then holds a picture a scene (as painted), with the plan's
/// times, and its scenes' parts are kept.
#[test]
fn a_round_plans_every_song_then_encodes_then_draws_then_takes_apart() {
    let (_dir, places, paths, _) = setting("order", 2);
    own_songs(&paths);
    let fakes = Fakes::new();
    let (out, rx) = outbox();
    let songs: Vec<StorySong> = paths.iter().map(|p| wanted(p)).collect();
    assert_eq!(round_of(&songs, &fakes, &places, &out), paths);
    let plan = good();
    let pictures = pictures_of(&plan);
    let mut want = vec!["plan".to_owned(); paths.len()];
    want.extend(vec!["encode".to_owned(); paths.len() * pictures]);
    for _ in &paths {
        want.extend(vec![paint(SCENE); pictures]);
    }
    want.extend(vec!["cut".to_owned(); paths.len()]);
    want.extend(three_d_log(paths.len(), pictures));
    assert_eq!(fakes.took(), want);
    let news = told(&rx);
    let n = pictures;
    let mut drawing = Vec::new();
    for k in 0..n {
        drawing.push(format!("drawing scene {} of {n}", k + 1));
        drawing.push(format!("{k}/{n}"));
    }
    for path in &paths {
        let mut want: Vec<String> = ["on", "planning", "off", "on", "reading", "off", "on"]
            .map(String::from)
            .into();
        want.extend(drawing.iter().cloned());
        want.extend(["off", "on", "cutting", "off"].map(String::from));
        want.extend(three_d_news(n));
        want.push("story".into());
        assert_eq!(of(&news, path), want);
        // Its scenes as the plan times them.
        let kept = Scenes::read(&folder(&places, path)).expect("described");
        let spans: Vec<(f64, f64)> = kept.scenes.iter().map(|s| (s.start, s.end)).collect();
        let planned: Vec<(f64, f64)> = (crate::core::story::spans(&timed(), &plan).iter())
            .map(|&(from, to)| (millis(from), millis(to)))
            .collect();
        assert_eq!(spans, planned);
        let first = image::open(&kept.scenes[0].picture).unwrap();
        let painted = (SCENE.0.div_ceil(SMALL), SCENE.1.div_ceil(SMALL));
        assert_eq!((first.width() as usize, first.height() as usize), painted);
        assert_eq!(scenes::taken_apart(&kept, &places.scenes), Ok(true));
    }
}

/// With the moods' model there, a round hears each song's moods first,
/// before any plan: a batch of windows at a time, each told as it comes,
/// kept in its folder with the model's log. A round after hears them no
/// more; without the model none are heard.
#[test]
fn a_round_hears_each_song_s_moods_first_and_once() {
    let (_dir, places, paths, _) = setting("moods", 1);
    let fakes = Fakes {
        moods: true,
        ..Fakes::new()
    };
    let (out, rx) = outbox();
    let song = [wanted(&paths[0])];
    round_of(&song, &fakes, &places, &out);
    let folder = places.songs.folder(&paths[0]).unwrap();
    let kept = crate::work::moods::load(&folder).expect("kept");
    let n = kept.windows.len();
    let batch = jodel_gpu::clap::BATCH;
    assert!(n > batch, "{n} windows");
    let took = fakes.took();
    let heard: Vec<String> = (0..n.div_ceil(batch))
        .map(|k| format!("moods {}", batch.min(n - k * batch)))
        .collect();
    assert_eq!(took[..heard.len()], heard[..]);
    assert_eq!(took[heard.len()], "plan");
    let mut want = vec!["on".to_owned(), format!("moods 0 of {n}")];
    want.extend((1..=n.div_ceil(batch)).map(|k| format!("moods {} of {n}", (k * batch).min(n))));
    want.extend(["off", "on", "planning"].map(String::from));
    assert_eq!(of(&told(&rx), &paths[0])[..want.len()], want[..]);
    assert!(folder.join(crate::work::moods::LOG).is_file());
    round_of(&song, &fakes, &places, &out);
    assert!(fakes.took().iter().all(|t| !t.starts_with("moods")));
    let (_dir, places, paths, _) = setting("no-moods", 1);
    round_of(&[wanted(&paths[0])], &Fakes::new(), &places, &out);
    let folder = places.songs.folder(&paths[0]).unwrap();
    assert!(crate::work::moods::load(&folder).is_none());
}

/// One song queued three times (three files of the same audio: one song's
/// folder) is heard once in a round, though the next one's audio is read
/// while the one before is heard.
#[test]
fn a_song_queued_again_is_heard_once() {
    let (_dir, places, paths, _) = setting("moods-again", 3);
    let folder = places.songs.folder(&paths[0]).unwrap();
    assert!((paths.iter()).all(|p| places.songs.folder(p).as_ref() == Some(&folder)));
    let fakes = Fakes {
        moods: true,
        ..Fakes::new()
    };
    let (out, rx) = outbox();
    let songs: Vec<StorySong> = paths.iter().map(|p| wanted(p)).collect();
    round_of(&songs, &fakes, &places, &out);
    assert!(crate::work::moods::load(&folder).is_some());
    let heard: Vec<PathBuf> = (told(&rx).into_iter())
        .filter(|(_, said)| said.starts_with("moods 0 of"))
        .map(|(path, _)| path)
        .collect();
    assert_eq!(heard, paths[..1]);
}

/// A song whose story was made before the moods' model came (a round
/// without it) has its moods heard by the next round with it, though its
/// story is not made again.
#[test]
fn a_song_with_its_story_made_has_its_moods_heard() {
    let (_dir, places, paths, _) = setting("moods-made", 1);
    let (out, _rx) = outbox();
    let song = [wanted(&paths[0])];
    round_of(&song, &Fakes::new(), &places, &out);
    let folder = places.songs.folder(&paths[0]).unwrap();
    assert!(crate::work::moods::load(&folder).is_none());
    let fakes = Fakes {
        moods: true,
        ..Fakes::new()
    };
    round_of(&song, &fakes, &places, &out);
    assert!(crate::work::moods::load(&folder).is_some());
    let took = fakes.took();
    assert!(took.iter().any(|t| t.starts_with("moods")), "{took:?}");
    assert!(!took.iter().any(|t| t == "plan"), "{took:?}");
}

/// `t` as a description keeps it, to the millisecond.
fn millis(t: f64) -> f64 {
    (t * 1000.0).round() / 1000.0
}

/// A song made is not made again (whatever its length): its plan kept,
/// its pictures there, its description made as its plan makes it, its
/// scenes taken apart; it is told ready at once, no model asked, and a
/// thread's next round does not look at it again. A picture gone is drawn
/// again alone and taken apart; a plan made again draws again only the pictures it
/// changed, and lets the old ones go.
#[test]
fn a_song_made_is_not_made_again() {
    let (_dir, places, paths, settled) = setting("kept", 1);
    let fakes = Fakes::new();
    let (out, rx) = outbox();
    let song = [wanted(&paths[0])];
    let mut tried = Tried::default();
    let always = |_: &StorySong| true;
    let ask = (&fakes, &places, &out);
    round_with(&song, ask, &always, &mut tried);
    fakes.took();
    told(&rx);
    assert!(round_of(&song, &fakes, &places, &out).is_empty());
    assert_eq!(fakes.took(), Vec::<String>::new());
    assert_eq!(of(&told(&rx), &paths[0]), ["story"], "ready at once");
    // With no GPU (no context to be had) too.
    let gone = Fakes {
        none: true,
        ..Fakes::new()
    };
    assert!(round_of(&song, &gone, &places, &out).is_empty());
    assert_eq!(of(&told(&rx), &paths[0]), ["story"], "made, with no GPU");
    assert!(round_with(&song, ask, &always, &mut tried).is_empty());
    assert!(rx.try_iter().next().is_none(), "not looked at again");
    // The second scene's picture gone: it alone.
    let folder = folder(&places, &paths[0]);
    let second = Scenes::read(&folder).unwrap().scenes[1].picture.clone();
    std::fs::remove_file(&second).unwrap();
    assert_eq!(round_of(&song, &fakes, &places, &out), paths);
    let cut = "cut".to_owned();
    assert_eq!(
        fakes.took(),
        ["encode".to_owned(), paint(SCENE), cut.clone()]
    );
    assert_eq!(told(&rx).iter().filter(|(_, n)| n.contains('/')).count(), 1);
    assert!(second.is_file());
    // Lyrics respelt (the same song's): the plan kept, no model asked.
    let before = std::fs::read_dir(&folder).unwrap().count();
    *fakes.board.lock().unwrap() = BOARD.replace("A lighthouse", "A tall lighthouse");
    *settled.lock().unwrap() = Ok(Some(lyrics(true, "We")));
    let respelt = StorySong {
        lyrics: 2,
        ..song[0].clone()
    };
    round_with(&[respelt], ask, &always, &mut tried);
    assert_eq!(fakes.took(), Vec::<String>::new(), "the same song's");
    // Another song's lyrics: its story purged and planned again, every
    // picture drawn again, the old ones gone.
    *settled.lock().unwrap() = Ok(Some(another()));
    let again = StorySong {
        lyrics: 3,
        ..song[0].clone()
    };
    round_with(&[again], ask, &always, &mut tried);
    let scenes = Scenes::read(&folder).unwrap().scenes.len();
    let mut want = vec!["plan".to_owned()];
    want.extend(std::iter::repeat_n("encode".to_owned(), scenes));
    want.extend(std::iter::repeat_n(paint(SCENE), scenes));
    want.push(cut);
    want.extend(three_d_log(1, scenes));
    assert_eq!(fakes.took(), want);
    assert_eq!(std::fs::read_dir(&folder).unwrap().count(), before);
    let kept = Scenes::read(&folder).unwrap();
    assert!(kept.scenes.iter().all(|s| s.picture.is_file()));
}

/// A story the worker made is made as the checker reads it too, its song
/// built the one way ([`crate::store::song::info`]): also where the song's
/// info.txt was kept before it said the song's length (read from its
/// file's headers once, and kept); the worker then makes nothing again.
#[test]
fn a_story_made_is_made_as_the_checker_reads_it_without_a_length_kept() {
    let (_dir, places, paths, _) = setting("checked", 1);
    let fakes = Fakes::new();
    let (out, rx) = outbox();
    let song = [wanted(&paths[0])];
    assert_eq!(round_of(&song, &fakes, &places, &out), paths);
    told(&rx);
    fakes.took();
    let folder = places.songs.folder(&paths[0]).unwrap();
    let info = folder.join(crate::store::song::INFO);
    assert!(std::fs::read_to_string(&info)
        .unwrap()
        .contains("Length-Ms: "));
    // As an older player kept it: no length.
    durable::write_atomic(&info, b"Title: 00\n").unwrap();
    let checked = |path: &Path| {
        let info = crate::store::song::info(&folder, path).expect("its headers");
        let song = Song::of(&info, path, &lyrics(true, "I"));
        stand::stand(&folder, Some(&song)).unwrap()
    };
    assert!(matches!(checked(&paths[0]), stand::Stand::Made { .. }));
    assert!(std::fs::read_to_string(&info)
        .unwrap()
        .contains("Length-Ms: "));
    assert!(round_of(&song, &fakes, &places, &out).is_empty());
    assert_eq!(fakes.took(), Vec::<String>::new(), "nothing made again");
    assert_eq!(of(&told(&rx), &paths[0]), ["story"]);
}

/// Lyrics timed anew (other times for its words, a line's words with none
/// at all) keep a song's story: told ready, no model asked, its plan and
/// pictures as they were, only its scenes' spans set again from the lines'
/// new times.
#[test]
fn a_song_timed_anew_keeps_its_story() {
    let (_dir, places, paths, settled) = setting("timed-anew", 1);
    let fakes = Fakes::new();
    let (out, rx) = outbox();
    let mut tried = Tried::default();
    let always = |_: &StorySong| true;
    let ask = (&fakes, &places, &out);
    round_with(&[wanted(&paths[0])], ask, &always, &mut tried);
    fakes.took();
    told(&rx);
    let folder = places.songs.folder(&paths[0]).unwrap();
    let files = |folder: &Path| -> Vec<(PathBuf, Vec<u8>)> {
        let mut all: Vec<(PathBuf, Vec<u8>)> = (std::fs::read_dir(folder).unwrap().flatten())
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .map(|p| (p.clone(), std::fs::read(&p).unwrap()))
            .collect();
        all.sort();
        all
    };
    let (plan, pictures) = (
        files(&folder),
        files(&folder.join(crate::store::song::SCENES)),
    );
    let spans = |folder: &Path| -> Vec<f64> {
        let kept = Scenes::read(&folder.join(crate::store::song::SCENES)).unwrap();
        kept.scenes.iter().map(|s| s.start).collect()
    };
    let before = spans(&folder);
    let mut timed = lyrics(true, "I");
    for line in &mut timed.lines {
        for word in &mut line.words {
            word.start = word.start.map(|t| t + 0.25);
            word.end = word.end.map(|t| t + 0.25);
        }
    }
    for word in &mut timed.lines[2].words {
        (word.start, word.end) = (None, None);
    }
    *settled.lock().unwrap() = Ok(Some(timed));
    let again = StorySong {
        lyrics: 2,
        ..wanted(&paths[0])
    };
    round_with(&[again], ask, &always, &mut tried);
    assert_eq!(fakes.took(), Vec::<String>::new(), "no model asked");
    assert_eq!(of(&told(&rx), &paths[0]), ["story"]);
    assert_eq!(files(&folder), plan, "its plan as it was");
    let now = files(&folder.join(crate::store::song::SCENES));
    let png = |all: &[(PathBuf, Vec<u8>)]| -> Vec<(PathBuf, Vec<u8>)> {
        (all.iter())
            .filter(|(p, _)| p.extension().is_some_and(|x| x == "png"))
            .cloned()
            .collect()
    };
    assert!(
        !png(&now).is_empty() && png(&now) == png(&pictures),
        "its pictures"
    );
    let after = spans(&folder);
    assert_eq!(after[0], before[0]);
    assert!(
        (after[1..].iter().zip(&before[1..])).all(|(a, b)| (a - b - 0.25).abs() < 1e-3),
        "{before:?} → {after:?}"
    );
}

/// A picture damaged (cut off: not a picture any more) is let go when it
/// is read, the song not made now; the next time that picture alone is
/// drawn again, and the song is made: never left without its story.
#[test]
fn a_damaged_picture_is_drawn_again_alone() {
    let (_dir, places, paths, _) = setting("damaged", 1);
    let fakes = Fakes::new();
    let (out, rx) = outbox();
    let song = [wanted(&paths[0])];
    assert_eq!(round_of(&song, &fakes, &places, &out), paths);
    fakes.took();
    told(&rx);
    let second = Scenes::read(&folder(&places, &paths[0])).unwrap().scenes[1]
        .picture
        .clone();
    let bytes = std::fs::read(&second).unwrap();
    durable::write_atomic(&second, &bytes[..bytes.len() / 2]).unwrap();
    assert!(round_of(&song, &fakes, &places, &out).is_empty());
    assert!(!second.exists(), "let go");
    assert!(of(&told(&rx), &paths[0])
        .iter()
        .any(|n| n.starts_with("not now")));
    assert_eq!(round_of(&song, &fakes, &places, &out), paths);
    let cut = "cut".to_owned();
    assert_eq!(
        fakes.took(),
        [cut.clone(), "encode".into(), paint(SCENE), cut]
    );
    assert!(image::open(&second).is_ok());
}

/// A song no longer wanted is given up between its pictures: those drawn
/// kept, no description, not told ready; the next round draws only the
/// rest.
#[test]
fn a_song_no_longer_wanted_is_given_up_between_its_pictures() {
    let (_dir, places, paths, _) = setting("given-up", 1);
    let fakes = Fakes::new();
    let (out, rx) = outbox();
    let song = [wanted(&paths[0])];
    // Wanted until its third picture is painted.
    const DRAWN: usize = 3;
    let still = |_: &StorySong| fakes.painted() < DRAWN;
    let drawn = round_with(
        &song,
        (&fakes, &places, &out),
        &still,
        &mut Tried::default(),
    );
    assert_eq!(fakes.painted(), DRAWN);
    assert!(drawn.is_empty());
    assert!(!of(&told(&rx), &paths[0]).iter().any(|n| n == "story"));
    let folder = folder(&places, &paths[0]);
    assert!(Scenes::read(&folder).is_none());
    assert_eq!(std::fs::read_dir(&folder).unwrap().count(), DRAWN);
    assert_eq!(round_of(&song, &fakes, &places, &out), paths);
    assert_eq!(fakes.painted(), pictures_of(&good()));
}

/// A story's drawing stopped for the song sung (Karaoke mode taking the
/// card: its next picture's first submission refused) keeps the pictures
/// it drew, waits while the mode holds the card, and once it lets go draws
/// only the rest, none twice; the song is made.
#[test]
fn a_drawing_stopped_for_the_song_sung_keeps_its_pictures() {
    let (_dir, places, paths, _) = setting("stopped", 1);
    let fakes = Fakes::new();
    let (go, gate) = std::sync::mpsc::channel();
    const DRAWN: usize = 2;
    *fakes.gate.lock().unwrap() = Some((DRAWN, gate));
    let (out, rx) = outbox();
    let song = [wanted(&paths[0])];
    let guard = Instant::now() + Duration::from_secs(20);
    let made = std::thread::scope(|s| {
        let round = s.spawn(|| round_of(&song, &fakes, &places, &out));
        while fakes.painted() < DRAWN {
            assert!(Instant::now() < guard, "never painted {DRAWN}");
            std::thread::sleep(Duration::from_millis(1));
        }
        let singing = fakes.stages().sing();
        go.send(()).unwrap();
        while fakes.stages().queued(Stage::StoryDraw) == 0 {
            assert!(Instant::now() < guard, "never queued again");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(fakes.painted(), DRAWN, "nothing drawn while sung");
        let folder = folder(&places, &paths[0]);
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), DRAWN, "kept");
        drop(singing);
        round.join().unwrap()
    });
    assert_eq!(made, paths);
    assert_eq!(fakes.painted(), pictures_of(&good()), "none drawn twice");
    assert!(of(&told(&rx), &paths[0]).iter().any(|n| n == "story"));
}

/// No models to run (no GPU): nothing kept, the song told ready as not
/// made now and why, and the round asks to be tried again after a pause;
/// its lyrics not read now, the same, no model asked. A song with no timed
/// lines, or no lyrics, asks no model at all and is told ready with none
/// for good, nothing to try again.
#[test]
fn without_models_or_timed_lines_there_is_no_story() {
    let (dir, places, paths, settled) = setting("none", 1);
    let (out, rx) = outbox();
    let fakes = Fakes {
        none: true,
        ..Fakes::new()
    };
    let song = [wanted(&paths[0])];
    let with = (&fakes, &places, &out);
    let always = |_: &StorySong| true;
    let (drawn, next) = next_round(&song, with, &always, &mut Tried::default());
    assert!(drawn.is_empty() && matches!(next, Next::At(_)));
    assert!(crate::store::song::folders(&dir.join("songs")).is_empty());
    let news = of(&told(&rx), &paths[0]);
    assert_eq!(news, ["on", "planning", "off", "not now: no GPU"]);
    let fakes = Fakes::new();
    let with = (&fakes, &places, &out);
    *settled.lock().unwrap() = Err("the network drive is asleep".into());
    let (_, next) = next_round(&song, with, &always, &mut Tried::default());
    assert!(matches!(next, Next::At(_)));
    let news = of(&told(&rx), &paths[0]);
    assert_eq!(news, ["not now: the network drive is asleep"]);
    for lyrics in [Some(lyrics(false, "I")), None] {
        *settled.lock().unwrap() = Ok(lyrics);
        let (drawn, next) = next_round(&song, with, &always, &mut Tried::default());
        assert!(drawn.is_empty() && next == Next::Wait);
        assert_eq!(fakes.took(), Vec::<String>::new());
        assert_eq!(of(&told(&rx), &paths[0]), ["none"]);
    }
    assert!(crate::store::song::folders(&dir.join("songs")).is_empty());
}

/// A round plans only as many songs as their prompts would fill
/// [`ENCODED_AHEAD_MB`] with, then draws them, and leaves the rest for the
/// next round (at once): the songs wanted first are made first.
#[test]
fn a_round_plans_no_more_songs_than_it_can_draw() {
    let pictures = pictures_of(&good());
    let per_song = pictures * PROMPT_BYTES;
    let songs = AHEAD.div_ceil(per_song) + 1;
    let (_dir, places, paths, _) = setting("bounded", songs);
    let fakes = Fakes::new();
    let (out, _rx) = outbox();
    let wanted_all: Vec<StorySong> = paths.iter().map(|p| wanted(p)).collect();
    let mut tried = Tried::default();
    let always = |_: &StorySong| true;
    let with = (&fakes, &places, &out);
    let (drawn, next) = next_round(&wanted_all, with, &always, &mut tried);
    assert_eq!(next, Next::Round);
    assert_eq!(drawn, paths[..songs - 1], "the first, in order");
    let plans = |log: Vec<String>| log.iter().filter(|e| *e == "plan").count();
    assert_eq!(plans(fakes.took()), songs - 1);
    let (drawn, next) = next_round(&wanted_all, with, &always, &mut tried);
    assert_eq!((drawn, next), (paths[songs - 1..].to_vec(), Next::Wait));
    assert_eq!(plans(fakes.took()), 1);
}

/// The camera models' turns are part of the preparation: in each round,
/// right after the scenes', SHARP's then InfiniSplat's, for every song made
/// in it, even where songs are left to plan; each song's made once.
#[test]
fn the_camera_models_turns_come_with_the_story() {
    let pictures = pictures_of(&good());
    let songs = AHEAD.div_ceil(pictures * PROMPT_BYTES) + 1;
    let (_dir, places, paths, _) = setting("sharp-settled", songs);
    own_songs(&paths);
    let fakes = Fakes::new();
    let (out, rx) = outbox();
    let wanted_all: Vec<StorySong> = paths.iter().map(|p| wanted(p)).collect();
    let mut tried = Tried::default();
    let always = |_: &StorySong| true;
    let with = (&fakes, &places, &out);
    let turns = |log: &[String], what: &str| log.iter().filter(|e| *e == what).count();
    let (_, next) = next_round(&wanted_all, with, &always, &mut tried);
    assert_eq!(next, Next::Round, "songs left to plan");
    let log = fakes.took();
    for maker in [Maker::Sharp, Maker::InfiniSplat] {
        let label = maker.label();
        assert_eq!(turns(&log, label), songs - 1, "while the queue fills");
        assert_eq!(
            turns(&log, &format!("{label} splats")),
            (songs - 1) * pictures
        );
    }
    let last_sharp = log.iter().rposition(|e| e == "SHARP");
    let first_infinisplat = log.iter().position(|e| e == "InfiniSplat");
    assert!(
        last_sharp < first_infinisplat,
        "each model's turn whole: {log:?}"
    );
    let made = |news: Vec<(PathBuf, String)>| news.iter().filter(|(_, n)| n == "story").count();
    assert_eq!(made(told(&rx)), songs - 1);
    let (_, next) = next_round(&wanted_all, with, &always, &mut tried);
    assert_eq!(next, Next::Wait);
    assert_eq!(made(told(&rx)), 1, "the made not told again");
    let log = fakes.took();
    assert_eq!(
        (turns(&log, "SHARP"), turns(&log, "InfiniSplat")),
        (1, 1),
        "the last song's"
    );
    let (_, next) = next_round(&wanted_all, with, &always, &mut tried);
    assert_eq!(next, Next::Wait);
    let log = fakes.took();
    assert_eq!(
        (turns(&log, "SHARP"), turns(&log, "InfiniSplat")),
        (0, 0),
        "made once"
    );
}

/// Each scene's Gaussians, of every maker, are told as they are made: one
/// telling a scene, each maker's count gone up by one (1, 2, … of the
/// scenes, the others' as they stand), with that scene's preview (whose,
/// which scene of how many) as the preview draws it.
#[test]
fn each_scene_s_gaussians_are_told_as_they_are_made() {
    let (_dir, places, paths, _) = setting("told-each", 1);
    let fakes = Fakes::new();
    let (out, rx) = outbox();
    let preview = |made: &scenes::Splatted<'_>| {
        assert!(made.splats.count() > 0);
        Some(image::RgbaImage::new(2, 1))
    };
    let ask = Ask {
        models: &fakes,
        places: &places,
        still: &|_| true,
        outbox: &out,
        on_drawn: &|_| {},
        preview: Some(&preview),
    };
    round(&[wanted(&paths[0])], &ask, &mut Tried::default());
    // As they are made, before it is made: the last told with its pictures
    // as it is made, its counts whole.
    let mut told: Vec<crate::core::GaussiansTold> = rx
        .try_iter()
        .take_while(|a| !matches!(a, Action::Ready { .. }))
        .filter_map(|a| match a {
            Action::Heard {
                part: Heard::Gaussians(g),
                ..
            } => g.latest.is_some().then_some(g),
            _ => None,
        })
        .collect();
    let scenes = pictures_of(&good());
    let order = [Maker::Sharp, Maker::InfiniSplat];
    let made = told.pop().expect("told as it is made");
    assert!(made.whole(), "{made:?}");
    assert_eq!(
        told.len(),
        order.len() * scenes,
        "one telling a scene a maker"
    );
    for (k, g) in told.iter().enumerate() {
        let (maker, index) = (order[k / scenes], k % scenes);
        let latest = g.latest.as_ref().expect("its preview");
        assert_eq!(
            (latest.maker, latest.index, latest.of),
            (maker, index, scenes)
        );
        for &(name, n) in &g.made {
            let at = order.iter().position(|m| m.label() == name).unwrap();
            let want = match at.cmp(&(k / scenes)) {
                std::cmp::Ordering::Less => scenes,
                std::cmp::Ordering::Equal => index + 1,
                std::cmp::Ordering::Greater => 0,
            };
            assert_eq!(n, want, "{name} after {maker:?}'s scene {index}");
        }
    }
}

/// A story whose Gaussians were made in an earlier run (none of them in
/// memory) is told to the queue with a preview all the same: the last
/// scene's, of the later maker, read from its file and drawn as they are
/// the moment they are made.
#[test]
fn a_story_made_before_is_told_with_its_latest_scene_s_preview() {
    let (_dir, places, paths, _) = setting("told-kept", 1);
    let fakes = Fakes::new();
    let (out, _rx) = outbox();
    let preview = |made: &scenes::Splatted<'_>| {
        assert!(made.splats.count() > 0);
        Some(image::RgbaImage::new(2, 1))
    };
    let ask = Ask {
        models: &fakes,
        places: &places,
        still: &|_| true,
        outbox: &out,
        on_drawn: &|_| {},
        preview: Some(&preview),
    };
    let song = wanted(&paths[0]);
    round(std::slice::from_ref(&song), &ask, &mut Tried::default());
    let (_, told) = stand::said_of(&song, &ask).expect("its story made");
    let latest = told.latest.expect("a preview of what is kept");
    let scenes = pictures_of(&good());
    // `ensure_preview` adopts `SCENE_SHARP`/`SCENE_INFINISPLAT` manifests before
    // committing `SCENE_PREVIEW`, so `load_splat_preview` deterministically
    // reports `Maker::Sharp` (never mislabeling SHARP as InfiniSplat).
    assert_eq!(
        (latest.maker, latest.index, latest.of),
        (Maker::Sharp, scenes - 1, scenes)
    );
    // Cached `SCENE_PREVIEW` loads from disk even when no live preview renderer
    // is configured (zero GPU work).
    let none = Ask {
        preview: None,
        ..ask
    };
    let (_, told) = stand::said_of(&song, &none).expect("its story made");
    assert_eq!(
        told.latest.as_ref().map(|p| (p.maker, p.index, p.of)),
        Some((Maker::Sharp, scenes - 1, scenes))
    );
    // Once `SCENE_PREVIEW` is removed: none told, the counts all the same.
    let song_folder = places.songs.folder(&paths[0]).unwrap();
    crate::store::pieces::commit::remove(
        &song_folder,
        crate::store::pieces::registry::SCENE_PREVIEW,
    )
    .unwrap();
    let (_, told) = stand::said_of(&song, &none).expect("its story made");
    assert!(told.latest.is_none());
    assert_eq!(told.made, [("SHARP", scenes), ("InfiniSplat", scenes)]);
}

/// A song left without its story now (its encoder failing) is left out
/// of the rounds until it is to be tried again: it neither runs again at
/// once nor fills the round's room, so the songs after it are planned in
/// the next round; once every song waits so, the round asks for none at
/// once, but for one when the first is to be tried again.
#[test]
fn a_song_not_made_now_rests_and_holds_no_other_off() {
    let pictures = pictures_of(&good());
    let songs = AHEAD.div_ceil(pictures * PROMPT_BYTES) + 1;
    let (_dir, places, paths, _) = setting("resting", songs);
    let fakes = Fakes {
        no_encoder: true,
        ..Fakes::new()
    };
    let (out, _rx) = outbox();
    let wanted_all: Vec<StorySong> = paths.iter().map(|p| wanted(p)).collect();
    let mut tried = Tried::default();
    let always = |_: &StorySong| true;
    let with = (&fakes, &places, &out);
    let count = |log: &[String], what: &str| log.iter().filter(|e| *e == what).count();
    // Every failure from here on rests from no sooner than now.
    let before = Instant::now();
    let (_, next) = next_round(&wanted_all, with, &always, &mut tried);
    assert_eq!(next, Next::Round, "songs left for the next");
    let log = fakes.took();
    assert_eq!(count(&log, "plan"), songs - 1);
    assert_eq!(count(&log, "no encoder"), songs - 1);
    // The songs that failed rest: the last is planned, and fails too.
    let (_, next) = next_round(&wanted_all, with, &always, &mut tried);
    let after = Instant::now();
    let log = fakes.took();
    assert_eq!((count(&log, "plan"), count(&log, "no encoder")), (1, 1));
    let Next::At(at) = next else {
        panic!("tried again later, not at once: {next:?}");
    };
    // The first to fail rested from between the two, one whole rest.
    assert!(
        before + RETRY <= at && at <= after + RETRY,
        "one whole rest"
    );
    // All resting: no model asked.
    let (_, again) = next_round(&wanted_all, with, &always, &mut tried);
    assert_eq!(fakes.took(), Vec::<String>::new());
    assert_eq!(again, Next::At(at));
}

/// A song left without its story now is left out for [`RETRY`], twice as
/// long each time again in a row for the same lyrics, at most
/// [`MOST_RETRY`]; other lyrics, or the song finished, start afresh.
#[test]
fn a_song_not_made_now_waits_longer_each_time_again() {
    let mut tried = Tried::default();
    let song = wanted(Path::new("a.flac"));
    let now = Instant::now();
    assert_eq!(tried.fail(&song, now), RETRY);
    assert!(tried.rests(&song, now) && !tried.rests(&song, now + RETRY));
    assert_eq!(tried.fail(&song, now), RETRY * 2);
    let waits: Vec<Duration> = (0..6).map(|_| tried.fail(&song, now)).collect();
    assert_eq!(waits.last(), Some(&MOST_RETRY));
    assert!(waits.windows(2).all(|w| w[0] <= w[1]));
    let other = StorySong {
        lyrics: 2,
        ..song.clone()
    };
    assert!(!tried.rests(&other, now), "other lyrics are looked at");
    assert_eq!(tried.fail(&other, now), RETRY);
    tried.finish(&other);
    assert!(tried.rests(&other, now + MOST_RETRY), "finished for them");
    assert_eq!(tried.due([&song].into_iter()), None);
}

/// A step whose every try fails is the song's for good: told ready with no
/// story once, kept so, and never planned again for the same ask, the
/// round asking for no retry; a round after (a run after) finds it kept.
#[test]
fn a_plan_whose_tries_all_fail_is_refused_once_and_not_tried_again() {
    let (_dir, places, paths, _) = setting("nothing", 1);
    let fakes = Fakes {
        split: Mutex::new("I cannot plan this song.".to_owned()),
        ..Fakes::new()
    };
    let (out, rx) = outbox();
    let song = [wanted(&paths[0])];
    let with = (&fakes, &places, &out);
    let always = |_: &StorySong| true;
    let (drawn, next) = next_round(&song, with, &always, &mut Tried::default());
    assert!(drawn.is_empty());
    assert_eq!(next, Next::Wait, "not tried again");
    assert_eq!(fakes.took(), ["plan"], "asked once, not twice");
    assert_eq!(of(&told(&rx), &paths[0]), ["on", "planning", "off", "none"]);
    let (_, next) = next_round(&song, with, &always, &mut Tried::default());
    assert_eq!(next, Next::Wait);
    assert_eq!(
        fakes.took(),
        Vec::<String>::new(),
        "kept: not planned again"
    );
    assert_eq!(of(&told(&rx), &paths[0]), ["none"]);
}

/// A round is due where the songs were asked anew, a round left songs for
/// the next, or a song is to be tried again; it starts once the queue has
/// settled, [`SETTLE`] after the last ask (each ask moving it later), and
/// takes up the asks to then. With none due, the thread looks again at the
/// next ask, or when a song is to be tried again.
#[test]
fn a_round_is_due_once_the_queue_has_settled() {
    let t0 = Instant::now();
    let song = wanted(Path::new("a.flac"));
    let mut asked = Asked::new(SETTLE);
    let mut seen = 0;
    assert_eq!(
        asked.round_due(Next::Wait, &mut seen, t0),
        Err(None),
        "none asked"
    );
    asked.ask(vec![song.clone()], false, t0);
    let half = t0 + SETTLE / 2;
    assert_eq!(
        asked.round_due(Next::Wait, &mut seen, half),
        Err(Some(t0 + SETTLE))
    );
    asked.ask(vec![song.clone()], false, half);
    assert_eq!(asked.settles(), half + SETTLE, "from the last ask");
    let settled = half + SETTLE;
    let early = settled - Duration::from_millis(1);
    assert_eq!(
        asked.round_due(Next::Wait, &mut seen, early),
        Err(Some(settled))
    );
    let songs = asked.round_due(Next::Wait, &mut seen, settled);
    assert_eq!(
        (songs, seen),
        (Ok(vec![song.clone()]), 2),
        "both asks taken up"
    );
    let later = settled + SETTLE;
    assert_eq!(asked.round_due(Next::Wait, &mut seen, later), Err(None));
    // Songs left for the next round: at once, unless just asked anew.
    assert!(asked.round_due(Next::Round, &mut seen, later).is_ok());
    asked.ask(vec![song.clone()], false, later);
    let fresh = asked.round_due(Next::Round, &mut seen, later);
    assert_eq!(
        fresh,
        Err(Some(later + SETTLE)),
        "a fresh ask settles first"
    );
    asked
        .round_due(Next::Wait, &mut seen, later + SETTLE)
        .unwrap();
    // A song to be tried again: looked at then, and then once settled.
    let retry = later + RETRY;
    let at = Next::At(retry);
    assert_eq!(
        asked.round_due(at, &mut seen, later + SETTLE),
        Err(Some(retry))
    );
    assert!(asked.round_due(at, &mut seen, retry).is_ok());
    asked.ask(vec![song], false, retry);
    assert_eq!(
        asked.round_due(at, &mut seen, retry),
        Err(Some(retry + SETTLE))
    );
}

/// A song is still wanted while it is in the list of the very same
/// lyrics: not of others (settled again), nor out of it.
#[test]
fn a_song_is_still_wanted_with_its_very_lyrics() {
    let (a, b) = (wanted(Path::new("a.flac")), wanted(Path::new("b.flac")));
    let mut asked = Asked::new(SETTLE);
    asked.ask(vec![a.clone()], false, Instant::now());
    assert!(asked.still(&a));
    let again = StorySong { lyrics: 2, ..a };
    assert!(!asked.still(&again), "other lyrics");
    assert!(!asked.still(&b));
}

/// A round under way gives way only to the song held to play that it did
/// not begin with: no song is still wanted in it, until the next round
/// begins with that song. The songs in another order with none held, or
/// held the song the round began with, cut nothing.
#[test]
fn a_round_gives_way_only_to_the_song_held_to_play() {
    let [a, b, c] = ["a.flac", "b.flac", "c.flac"].map(|p| wanted(Path::new(p)));
    let (mut asked, mut seen, now) = (Asked::new(Duration::ZERO), 0, Instant::now());
    asked.ask(vec![a.clone(), b.clone()], false, now);
    asked.round_due(Next::Wait, &mut seen, now).unwrap();
    asked.ask(vec![c.clone(), b.clone(), a.clone()], false, now);
    assert!(asked.still(&a) && asked.still(&b), "another order");
    asked.ask(vec![a.clone(), b.clone()], true, now);
    assert!(
        asked.still(&a) && asked.still(&b),
        "begun with the song held"
    );
    let held = vec![c.clone(), a.clone(), b.clone()];
    asked.ask(held.clone(), true, now);
    assert!(!asked.still(&a) && !asked.still(&b), "gives way");
    assert_eq!(asked.round_due(Next::Wait, &mut seen, now), Ok(held));
    assert!([a, b, c].iter().all(|s| asked.still(s)), "begun with it");
}

/// The song held to play asked for while the thread draws another: the
/// round gives way between its pictures, those drawn kept, and the next
/// begins with the song held, made first; nothing planned or drawn twice.
/// The same songs asked for with none held wait for the round's end.
#[test]
fn the_worker_gives_way_to_the_song_held_to_play() {
    for held in [true, false] {
        let (_dir, places, paths, _) = setting(&format!("thread-held-{held}"), 3);
        own_songs(&paths);
        let fakes = Arc::new(Fakes::new());
        // Its first song's painter waits as it paints its second scene.
        let (go, gate) = std::sync::mpsc::channel();
        *fakes.gate.lock().unwrap() = Some((2, gate));
        let (worker, told, drawn) = started(&fakes, places);
        let [a, b, c] = [0, 1, 2].map(|k| wanted(&paths[k]));
        worker.want(vec![a.clone(), b.clone()], false);
        loop {
            let news = told.recv_timeout(WAIT).expect("told");
            if let Action::Heard {
                part: Heard::Story(Story::Scene { .. }),
                ..
            } = news
            {
                break;
            }
        }
        worker.want(vec![c, a, b], held);
        go.send(()).unwrap();
        let made: Vec<PathBuf> = (0..3).map(|_| drawn.recv_timeout(WAIT).unwrap()).collect();
        let order = match held {
            true => [2, 0, 1],
            false => [0, 1, 2],
        };
        assert_eq!(made, order.map(|k| paths[k].clone()), "held: {held}");
        let log = fakes.took();
        assert_eq!(log.iter().filter(|e| *e == "plan").count(), 3);
        assert_eq!(fakes.painted(), 3 * pictures_of(&good()), "none twice");
        drop(worker);
    }
}

/// The thread takes up the songs wanted in their order (the first planned
/// first), each made once; asked again with a song's lyrics settled anew
/// as another song's, it plans and draws that song again, the other not
/// looked at again.
#[test]
fn the_worker_takes_up_the_songs_wanted_in_order_and_their_new_lyrics() {
    let (_dir, places, paths, settled) = setting("thread", 2);
    let fakes = Arc::new(Fakes::new());
    let (worker, told_rx, drawn) = started(&fakes, places);
    let wait = || drawn.recv_timeout(WAIT).expect("drawn");
    let songs: Vec<StorySong> = paths.iter().rev().map(|p| wanted(p)).collect();
    worker.want(songs.clone(), false);
    assert_eq!([wait(), wait()], [paths[1].clone(), paths[0].clone()]);
    let plans = |log: Vec<String>| log.iter().filter(|e| *e == "plan").count();
    assert_eq!(plans(fakes.took()), 2);
    let planning: Vec<PathBuf> = (told(&told_rx).into_iter())
        .filter(|(_, n)| n == "planning")
        .map(|(p, _)| p)
        .collect();
    assert_eq!(planning, [paths[1].clone(), paths[0].clone()], "in order");
    *settled.lock().unwrap() = Ok(Some(another()));
    *fakes.board.lock().unwrap() = BOARD.replace("A lighthouse", "A tall lighthouse");
    let again = StorySong {
        lyrics: 2,
        ..songs[1].clone()
    };
    worker.want(vec![songs[0].clone(), again], false);
    assert_eq!(wait(), paths[0]);
    assert_eq!(plans(fakes.took()), 1);
    drop(worker);
}

/// How long a test waits for the thread.
const WAIT: Duration = Duration::from_secs(60);

/// The thread on `fakes`, its stories kept in `places`, each round at once
/// after its ask (the queue's settling is
/// [`a_round_starts_once_the_queue_has_settled`]'s); what it tells on its
/// outbox, and the songs it tells finished.
fn started(
    fakes: &Arc<Fakes>,
    places: Places,
) -> (StoryWorker, Receiver<Action>, Receiver<PathBuf>) {
    settling(fakes, places, Duration::ZERO)
}

/// [`started`], each round `settle` after the last ask. The songs told
/// finished are those told made, each as it is (passed on, as all it
/// tells, by a thread of the test's own until the worker is let go).
fn settling(
    fakes: &Arc<Fakes>,
    places: Places,
    settle: Duration,
) -> (StoryWorker, Receiver<Action>, Receiver<PathBuf>) {
    let (out, all) = outbox();
    let (to_told, told) = std::sync::mpsc::channel();
    let (to_made, drawn) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        // Each passed on before it is told finished: all told before it is
        // there to be read by then.
        for action in all {
            let made = match &action {
                Action::Ready {
                    path,
                    facts:
                        Some(Facts::Story {
                            fact: StoryFact::Made,
                            ..
                        }),
                    ..
                } => Some(path.clone()),
                _ => None,
            };
            let _ = to_told.send(action);
            if let Some(path) = made {
                let _ = to_made.send(path);
            }
        }
    });
    let on_drawn: OnDrawn = Arc::new(|_: &Path| {});
    let models = Arc::clone(fakes) as Arc<dyn Models>;
    let worker = StoryWorker::start(models, places, out, (on_drawn, Arc::new(|_| None)));
    worker.asked.change(|a| a.settle = settle);
    (worker, told, drawn)
}

/// The queue's songs asked for one after another (their lyrics come back
/// from the cache so) are made in one round once the queue has settled:
/// every song planned, then every prompt encoded, then every picture
/// drawn, each model's turns together. No round starts before
/// [`Asked::settle`] has passed since the last ask, and none is asked for
/// while asks keep coming (here: the settling held for an hour, then let
/// go); once the queue has settled, the round starts by itself.
#[test]
fn a_round_starts_once_the_queue_has_settled() {
    let (_dir, places, paths, _) = setting("settling", 3);
    let fakes = Arc::new(Fakes::new());
    const HOUR: Duration = Duration::from_secs(3600);
    let (worker, told, drawn) = settling(&fakes, places, HOUR);
    let (a, b, c) = (wanted(&paths[0]), wanted(&paths[1]), wanted(&paths[2]));
    // The second song's lyrics a moment after the first's (the thread let
    // run meanwhile: nothing told, whatever the moment's length).
    worker.want(vec![a.clone()], false);
    let moment = Duration::from_millis(100);
    assert!(
        told.recv_timeout(moment).is_err(),
        "no round while it settles"
    );
    worker.want(vec![a.clone(), b.clone()], false);
    worker.asked.change(|a| a.settle = Duration::ZERO);
    assert_eq!(
        [drawn.recv_timeout(WAIT), drawn.recv_timeout(WAIT)],
        [Ok(paths[0].clone()), Ok(paths[1].clone())]
    );
    let log = fakes.took();
    let pictures = pictures_of(&good());
    assert_eq!(log[..2], ["plan", "plan"], "{log:?}");
    assert!(log[2..2 + 2 * pictures].iter().all(|e| e == "encode"));
    assert_eq!(log.iter().filter(|e| *e == "encode").count(), 2 * pictures);
    // By itself, no sooner than it settles after the last ask (the first
    // round's news, all told before its last song was, left behind).
    told.try_iter().for_each(drop);
    let settle = Duration::from_millis(50);
    worker.asked.change(|a| a.settle = settle);
    let before = Instant::now();
    worker.want(vec![a, b, c], false);
    let first = loop {
        let news = told.recv_timeout(WAIT).expect("told");
        if let Action::Working { path, .. } = news {
            assert_eq!(path, paths[2], "the new song alone worked on");
            break Instant::now();
        }
    };
    assert!(first >= before + settle, "settled first");
    assert_eq!(drawn.recv_timeout(WAIT), Ok(paths[2].clone()));
    drop(worker);
}

/// A song no longer wanted while the thread draws it is given up there,
/// and the song still wanted made: the one given up never told finished.
#[test]
fn the_worker_gives_up_a_song_no_longer_wanted() {
    let (_dir, places, paths, _) = setting("thread-given-up", 2);
    let fakes = Arc::new(Fakes::new());
    // Its first song's painter waits as it paints its second scene (the
    // first told).
    let (go, gate) = std::sync::mpsc::channel();
    *fakes.gate.lock().unwrap() = Some((2, gate));
    let (worker, told, drawn) = started(&fakes, places);
    let (a, b) = (wanted(&paths[0]), wanted(&paths[1]));
    worker.want(vec![a, b.clone()], false);
    loop {
        let news = told.recv_timeout(WAIT).expect("told");
        if let Action::Heard {
            path,
            part: Heard::Story(Story::Scene { .. }),
        } = news
        {
            assert_eq!(path, paths[0], "the first song drawn first");
            break;
        }
    }
    worker.want(vec![b], false);
    go.send(()).unwrap();
    assert_eq!(drawn.recv_timeout(WAIT), Ok(paths[1].clone()));
    drop(worker);
    assert!(drawn.try_iter().all(|p| p != paths[0]), "given up");
}

/// A round on other stand-ins waits for no turn of these: while one round
/// is held in its image model's turn (its painter waiting), a round on
/// other stand-ins draws in full ([`Fakes`]: their stages are their own).
#[test]
fn a_round_on_other_stand_ins_waits_for_no_turn_of_these() {
    let (_dir, places, paths, _) = setting("held", 1);
    let (_free_dir, free_places, free_paths, _) = setting("free", 1);
    let held = Fakes::new();
    let (go, gate) = std::sync::mpsc::channel();
    *held.gate.lock().unwrap() = Some((1, gate));
    let (out, rx) = outbox();
    std::thread::scope(|s| {
        let holding = s.spawn(|| round_of(&[wanted(&paths[0])], &held, &places, &out));
        // Its first picture begun: in the image model's turn until let go.
        loop {
            let news = rx.recv_timeout(WAIT).expect("the held round draws");
            if let Action::Heard {
                part: Heard::Story(Story::Drawing(..)),
                ..
            } = news
            {
                break;
            }
        }
        let (free_out, _free_rx) = outbox();
        let free = Fakes::new();
        let song = [wanted(&free_paths[0])];
        assert_eq!(round_of(&song, &free, &free_places, &free_out), free_paths);
        go.send(()).unwrap();
        assert_eq!(holding.join().unwrap(), paths);
    });
}

/// A song left without its story now rests, and the thread waits to try
/// it again; a new ask meanwhile is taken up at once: the other song
/// wanted is made while the first still rests (had the thread waited out
/// the rest, the round that made it would have looked at the first again,
/// told not now, before it).
#[test]
fn the_worker_takes_up_a_new_ask_while_a_song_rests() {
    let (_dir, places, paths, _) = setting("thread-resting", 2);
    let asleep = paths[0].clone();
    let places = Places {
        lyrics: Arc::new(move |path: &Path| {
            if path == asleep {
                Err("the network drive is asleep".into())
            } else {
                Ok(Some(lyrics(true, "I")))
            }
        }),
        ..places
    };
    let fakes = Arc::new(Fakes::new());
    let (worker, told, drawn) = started(&fakes, places);
    let (a, b) = (wanted(&paths[0]), wanted(&paths[1]));
    worker.want(vec![a.clone()], false);
    loop {
        if let Action::Ready {
            facts:
                Some(Facts::Story {
                    fact: StoryFact::NotNow(_),
                    ..
                }),
            ..
        } = told.recv_timeout(WAIT).expect("told")
        {
            break;
        }
    }
    worker.want(vec![a, b], false);
    assert_eq!(drawn.recv_timeout(WAIT), Ok(paths[1].clone()));
    let looked_again = told.try_iter().any(|action| {
        matches!(action, Action::Ready {
            path,
            facts: Some(Facts::Story { fact: StoryFact::NotNow(_), .. }),
            ..
        } if path == paths[0])
    });
    assert!(
        !looked_again,
        "taken up at once, the resting song left alone"
    );
    drop(worker);
}

/// The story's pieces after the plan: pictures, spans, parts.
mod pieces;

/// Every file under `dir` and its bytes, by its path.
fn files_under(dir: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
    let mut files = std::collections::BTreeMap::new();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            files.extend(files_under(&path));
        } else {
            files.insert(path.clone(), std::fs::read(&path).unwrap());
        }
    }
    files
}

/// The scenes of the song at `path` in `places`: each picture with the hash
/// of its bytes.
fn pictures_hashed(places: &Places, path: &Path) -> Vec<(PathBuf, String)> {
    (Scenes::read(&folder(places, path)).unwrap().scenes.iter())
        .map(|s| {
            let hash = scenes::picture_hash(&std::fs::read(&s.picture).unwrap());
            (s.picture.clone(), hash)
        })
        .collect()
}

/// A song drawn and taken apart in an earlier run, its 3D owed (its plan,
/// pictures, seeds and parts kept; its camera models not there then: not
/// made, why told, never told made) is not made until its 3D is: once
/// their models are there it gets every camera model's Gaussians and their
/// limits from its pictures as they are, told working scene by scene, and
/// only then told made; no plan, no prompt encoded, no picture painted,
/// nothing cut again; every file it had byte for byte as it was; then
/// nothing more.
#[test]
fn a_song_drawn_before_is_made_only_once_its_3d_is() {
    let (_dir, places, paths, _) = setting("splats", 1);
    let flat = Fakes {
        cameras: &[],
        measures: false,
        ..Fakes::new()
    };
    let (out, rx) = outbox();
    let song = [wanted(&paths[0])];
    round_of(&song, &flat, &places, &out);
    flat.took();
    let news = of(&told(&rx), &paths[0]);
    assert!(!news.iter().any(|n| n == "story"), "{news:?}");
    assert_eq!(
        news.last().map(String::as_str),
        Some("not now: SHARP's model is not set up")
    );
    // Without them still: not made, nothing asked.
    round_of(&song, &flat, &places, &out);
    assert_eq!(flat.took(), Vec::<String>::new());
    assert_eq!(
        of(&told(&rx), &paths[0]),
        ["not now: SHARP's model is not set up"]
    );
    // The song's whole folder: its plan, seeds, pictures, parts, manifests.
    let song_folder = folder(&places, &paths[0]).parent().unwrap().to_path_buf();
    let before = files_under(&song_folder);
    let pictures = pictures_hashed(&places, &paths[0]);
    assert!(pictures.iter().all(|(p, _)| !Maker::Sharp.file(p).exists()));
    // Their models come.
    let fakes = Fakes::new();
    assert_eq!(round_of(&song, &fakes, &places, &out), paths);
    assert_eq!(
        fakes.took(),
        three_d_log(1, pictures.len()),
        "only the 3D made"
    );
    let mut want = three_d_news(pictures.len());
    want.push("story".into());
    assert_eq!(of(&told(&rx), &paths[0]), want, "made once its 3D is");
    let after = files_under(&song_folder);
    for (path, bytes) in &before {
        assert!(after.get(path) == Some(bytes), "{} changed", path.display());
    }
    for (picture, hash) in &pictures {
        for maker in Maker::ALL {
            assert!(maker.kept(picture, hash).is_some());
            assert!(scenes::limits::kept(maker, picture, hash).is_some());
        }
    }
    // Then nothing more.
    assert!(round_of(&song, &fakes, &places, &out).is_empty());
    assert_eq!(fakes.took(), Vec::<String>::new());
    assert_eq!(of(&told(&rx), &paths[0]), ["story"]);
}

/// A camera model failing on a song (out of memory) leaves its story not
/// made now, why told, after its working turn; the song rests, then a
/// later round makes its 3D and only then tells it made. The limits'
/// measure not there leaves it not made either, once its Gaussians are.
#[test]
fn a_camera_model_failing_leaves_the_story_not_made_now() {
    let (_dir, places, paths, _) = setting("failing", 1);
    let fakes = Fakes::new();
    fakes.failing.lock().unwrap().push(Maker::InfiniSplat);
    let (out, rx) = outbox();
    let song = [wanted(&paths[0])];
    let mut tried = Tried::default();
    let always = |_: &StorySong| true;
    let with = (&fakes, &places, &out);
    let (_, next) = next_round(&song, with, &always, &mut tried);
    assert!(matches!(next, Next::At(_)), "tried again later: {next:?}");
    let n = pictures_of(&good());
    let news = of(&told(&rx), &paths[0]);
    assert!(!news.iter().any(|n| n == "story"), "never made: {news:?}");
    // SHARP's turn whole, then InfiniSplat's begun and failed.
    let mut want = three_d_news(n)[..n + 2].to_vec();
    want.extend([
        "on".to_owned(),
        format!("InfiniSplat 1 of {n}"),
        "off".to_owned(),
        "not now: InfiniSplat's 3D: out of memory".to_owned(),
    ]);
    assert_eq!(news[news.len() - want.len()..], want[..], "{news:?}");
    assert!(fakes.took().iter().any(|t| t == "InfiniSplat fails"));
    // Resting: not looked at.
    next_round(&song, with, &always, &mut tried);
    assert_eq!(fakes.took(), Vec::<String>::new());
    // Its model well again, a later round (its rest over): made then.
    fakes.failing.lock().unwrap().clear();
    let mut tried = Tried::default();
    next_round(&song, with, &always, &mut tried);
    let mut want = vec!["InfiniSplat".to_owned()];
    for _ in 0..n {
        want.extend(["InfiniSplat splats", "InfiniSplat limits"].map(String::from));
    }
    assert_eq!(fakes.took(), want);
    let news = of(&told(&rx), &paths[0]);
    assert_eq!(news.last().map(String::as_str), Some("story"));
    // No measure for its limits: drawn and made into 3D, not made.
    let (_dir, places, paths, _) = setting("unmeasured", 1);
    let fakes = Fakes {
        measures: false,
        ..Fakes::new()
    };
    let song = [wanted(&paths[0])];
    round_of(&song, &fakes, &places, &out);
    let news = of(&told(&rx), &paths[0]);
    assert_eq!(
        news[news.len() - 2..],
        ["off", "not now: nothing measures its 3D's limits"]
    );
}

/// Each scene's limits are measured as its Gaussians are made, and kept
/// beside them; then nothing more. Measured by another measure (a newer
/// one), they are measured again alone, in a turn of their own told
/// working: no model's turn, nothing cut, painted or made, the Gaussians
/// byte for byte as they were; the song made only after; then nothing
/// more.
#[test]
fn each_scene_s_limits_are_measured_with_its_gaussians_and_again_alone() {
    let (_dir, places, paths, _) = setting("limits", 1);
    let fakes = Fakes::new();
    let (out, rx) = outbox();
    let song = [wanted(&paths[0])];
    round_of(&song, &fakes, &places, &out);
    told(&rx);
    let log = fakes.took();
    let pictures = pictures_hashed(&places, &paths[0]);
    let from = (log.iter().position(|e| e == "SHARP")).expect("made");
    assert_eq!(
        log[from..],
        three_d_log(1, pictures.len())[..],
        "each measured as it is made"
    );
    for (picture, hash) in &pictures {
        assert!(scenes::limits::kept(Maker::Sharp, picture, hash).is_some());
    }
    assert!(round_of(&song, &fakes, &places, &out).is_empty());
    assert_eq!(fakes.took(), Vec::<String>::new(), "then nothing more");
    told(&rx);
    // Measured by another measure: each file as the one before kept it.
    let gaussians: Vec<Vec<u8>> = (pictures.iter())
        .map(|(p, _)| std::fs::read(Maker::Sharp.file(p)).unwrap())
        .collect();
    for (picture, hash) in &pictures {
        let older = scenes::limits::Kept {
            measure: "quality-1".into(),
            made: Maker::Sharp.version().into(),
            picture: hash.clone(),
            limits: scenes::limits::kept(Maker::Sharp, picture, hash).unwrap(),
        };
        let file = scenes::limits::file(Maker::Sharp, picture);
        durable::write_atomic(&file, scenes::limits::to_text(&older).as_bytes()).unwrap();
        assert!(scenes::limits::kept(Maker::Sharp, picture, hash).is_none());
    }
    round_of(&song, &fakes, &places, &out);
    assert_eq!(
        fakes.took(),
        vec!["SHARP limits".to_owned(); pictures.len()],
        "measured again alone"
    );
    assert_eq!(
        of(&told(&rx), &paths[0]),
        ["on", "limits", "off", "story"],
        "working, then made"
    );
    for ((picture, hash), bytes) in pictures.iter().zip(&gaussians) {
        assert_eq!(&std::fs::read(Maker::Sharp.file(picture)).unwrap(), bytes);
        assert!(scenes::limits::kept(Maker::Sharp, picture, hash).is_some());
    }
    assert!(round_of(&song, &fakes, &places, &out).is_empty());
    assert_eq!(fakes.took(), Vec::<String>::new(), "then nothing more");
}

/// U2: A song whose story is already made and sitting in `tried.rests` still
/// runs an extras-only round when `StorySong::extras` owes `SCENE_PREVIEW`,
/// emitting `Action::ExtrasDone` with `SCENE_PREVIEW` in `cleared` or `failed`.
#[test]
fn extras_only_round_runs_preview_for_rested_song_and_emits_extras_done() {
    use crate::work::status::{Extra, Extras};

    let (_dir, places, paths, _) = setting("extras-preview", 1);
    let fakes = Fakes::new();
    let (out, rx) = outbox();
    let mut tried = Tried::default();

    // First round makes the full story and records the song in `tried.rests`.
    let base = [wanted(&paths[0])];
    let _ = round_with(&base, (&fakes, &places, &out), &|_| true, &mut tried);
    while rx.try_recv().is_ok() {}

    // Second round requests `SCENE_PREVIEW` extra on the rested song with no
    // preview renderer (`None`): `ensure_preview` still runs and emits `failed`.
    let mut with_extra = wanted(&paths[0]);
    with_extra.extras = Extras::of(&[Extra::ScenePreview]);
    let _ = round_with(
        std::slice::from_ref(&with_extra),
        (&fakes, &places, &out),
        &|_| true,
        &mut tried,
    );
    let actions: Vec<Action> = rx.try_iter().collect();
    assert!(
        actions.iter().any(|a| matches!(
            a,
            Action::ExtrasDone { path, cleared, failed }
                if path == &paths[0]
                    && cleared.is_empty()
                    && failed.has(Extra::ScenePreview)
        )),
        "extras-only round without preview renderer must emit failed SCENE_PREVIEW: {actions:?}"
    );

    // Third round with a live preview renderer runs `turn_of` (emitting
    // `Action::Working`), adopts 3D manifests, commits `SCENE_PREVIEW`, and
    // emits `Action::ExtrasDone { cleared: SCENE_PREVIEW }`.
    let draw = |_: &scenes::Splatted<'_>| Some(image::RgbaImage::new(2, 1));
    let ask = Ask {
        models: &fakes,
        places: &places,
        still: &|_| true,
        outbox: &out,
        on_drawn: &|_| {},
        preview: Some(&draw),
    };
    let _ = round(&[with_extra], &ask, &mut tried);
    let actions: Vec<Action> = rx.try_iter().collect();
    assert!(
        actions.iter().any(|a| matches!(
            a,
            Action::Working { path, job: Job::Story, on: true } if path == &paths[0]
        )),
        "ensure_preview must emit Working via turn_of: {actions:?}"
    );
    assert!(
        actions.iter().any(|a| matches!(
            a,
            Action::ExtrasDone { path, cleared, failed }
                if path == &paths[0]
                    && cleared.has(Extra::ScenePreview)
                    && failed.is_empty()
        )),
        "extras-only round with renderer must emit cleared SCENE_PREVIEW: {actions:?}"
    );
    let song_folder = places.songs.folder(&paths[0]).unwrap();
    assert!(scenes::preview_standing(&song_folder).unwrap());
}
