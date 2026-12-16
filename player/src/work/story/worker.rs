//! The stories' thread: every song of the queue whose lyrics are settled
//! ([`StoryWorker::want`], in the queue's order from the song playing)
//! gets its story made in the background, as a step of its preparation
//! beside its analysis and its lyrics, told to the app as [`Job::Story`]
//! (working in each of its turns, then ready: [`Facts::Story`]). It goes
//! in rounds ([`round`]), by model, each turn a job of the GPU's stages
//! ([`crate::work::stages`]). A round starts once the queue has settled,
//! no song asked for in [`SETTLE`] (the songs' lyrics come one after
//! another as the queue is got ready, and a round begun with the first
//! alone would plan the next only after it drew the first: each model
//! loaded twice where once does); a song wanted while a round is under
//! way waits for the next, but for the song held to play: a round that
//! did not begin with it gives way to it where it would give up a song
//! no longer wanted (below), and the next begins with it:
//!
//! 0. every song looked at, no model run: one whose story is made (its
//!    plan kept, its pictures drawn, its scenes taken apart, every camera
//!    model's Gaussians of them kept and their limits measured), or that
//!    has none for good (no lyrics or no timed sung lines, or a plan whose
//!    tries all failed), is told ready at once ([`StoryFact`]); one drawn
//!    and taken apart whose 3D is owed has its pictures told to the queue,
//!    and waits for its 3D's turns below;
//!    then every song's moods heard where none stand for it, story or
//!    not, by CLAP2-S ([`Stage::Moods`], [`crate::work::moods`]): kept in
//!    its folder with its model log, each window's words told as they come
//!    ([`Story::Moods`]); moods not heard now leave the story as it is (it
//!    is not made from them yet), and are heard in a round after;
//! 1. the plans of the songs still to plan, by the language model
//!    ([`Stage::StoryPlan`], [`crate::work::story::StoryJob`]; a plan kept
//!    is not asked again), in order, while the drawings planned would hold
//!    less than [`ENCODED_AHEAD_MB`] of prompts encoded;
//! 2. then every song's prompts of its pictures still to draw, by the
//!    image model's text encoder ([`Stage::StoryEncode`],
//!    [`Drawing::encode`]);
//! 3. then every song's pictures, by the image model ([`Stage::StoryDraw`],
//!    [`Drawing::draw`]), and its scenes described ([`Drawing::keep`]);
//! 4. then every song's scenes taken apart for the backdrop by the depth
//!    model ([`Stage::Scenes`], [`scenes::take_apart`]), its pictures told
//!    to the queue and the song playing's story told of them ([`OnDrawn`]);
//! 5. then every song's scenes made into each camera model's Gaussians,
//!    SHARP's then InfiniSplat's, each model in its own turn
//!    ([`camera::CameraModel::stage`], [`camera::make_gaussians`]) in the
//!    same round, told working and scene by scene like every step
//!    ([`Story::Gaussians`]), the song playing's story told of them; each
//!    scene's limits measured as its Gaussians are made, on the stories'
//!    own device ([`scenes::limits`]);
//! 6. then the limits still owed (not measured as their Gaussians were
//!    made, or by another measure) in a turn of their own, no model loaded
//!    for it, told working too ([`Story::Limits`]).
//!
//! A song is made, told ready ([`StoryFact::Made`]: the game may start
//! on it), only past its last step: its pictures, its scenes taken apart,
//! every camera model's Gaussians and their limits all kept. A camera
//! model or the limits' measure that is not there ([`Models::makes`],
//! [`Models::measures`]: setup did not get it) or that fails on a song
//! leaves that song not made now, like any model's failure below; a
//! model that failed is held off for the rest of its round, and tried
//! again in the next ([`Models::anew`]).
//!
//! The turns of a model follow each other, so it stays loaded through
//! them, and on a small card no model is loaded twice in a round. A song
//! no longer wanted (out of the queue, or other lyrics of it), or the
//! worker stopped, is given up before each of its turns and between its
//! pictures, what is done kept; the songs wanted then are taken up in the
//! next round. So is every song of a round that gives way to the song
//! held to play ([`StoryWorker::want`]): the one case a model is loaded
//! once more for songs one round would have taken together, as the player
//! waits for that song.
//! Each step begun is told to the app ([`Story`]: the queue's caption and
//! the preparation view say it).
//!
//! Between the encoder's turns and the image model's, a round holds its
//! songs' prompts encoded, about 16 MB a picture still to draw
//! ([`PROMPT_BYTES`]): some 400 MB a song of 25 pictures, a queue's worth
//! far more. A round plans only as many songs as would fill
//! [`ENCODED_AHEAD_MB`], and encodes until the prompts held do; the rest
//! wait for the next round, at once (on a small card, each model loaded
//! once more for them), so the song playing next is finished first and the
//! most held is that and one song's more.
//!
//! The models are held each in a [`jodel_gpu::Kept`] registered for its
//! stage ([`GpuModels`]): set up on its first use in a turn, let go by the
//! stages as they plan. A model that cannot be set up, or fails, or a file
//! that cannot be read, leaves the song without its story now (told ready
//! as not made now, [`StoryFact::NotNow`], and noted in the trace): it is
//! left out of the rounds for [`RETRY`], twice as long each time again in
//! a row up to [`MOST_RETRY`] ([`Tried`]), so it neither holds the songs
//! after it off nor loads the models again and again; the thread waits
//! for it ([`Next::At`]), and takes up a new ask at once meanwhile. A
//! model that cannot be set up is told to setup's repair
//! ([`crate::setup::Repair`]), which gets it again where its files are
//! gone or damaged, and has it tried again at once on the song's next
//! try. A picture that is not one
//! any more (damaged) is let go as it is read, and drawn again alone.

mod cut;
mod rounds;
mod stand;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use jodel_gpu::clap::{GpuClap, Patches};
use jodel_gpu::image::{Drawer, TextEncoder};
use jodel_gpu::{Gemma, Precision, Resident};
use jodel_lyrics::Lyrics;

use super::draw::{Drawing, Drawn, Encoded, PROMPT_BYTES};
use super::{Failure, Kept, StoryJob, StoryModel};
use crate::core::prep::{MoodsSoFar, Story};
use crate::core::story::{Plan, Song};
use crate::core::story_limits::Limits;
use crate::core::{Action, Facts, Heard, Job, StoryFact, StorySong, StoryTold, STORY_THUMB_WIDTH};
use crate::setup::Unreadable;
use crate::store::mover::locate;
use crate::work::outbox::Outbox;
use crate::work::scenes::camera::{self, GpuCameraNet};
use crate::work::scenes::limits::{Measure, Measuring};
use crate::work::scenes::splats::Maker;
use crate::work::scenes::{
    self, GpuNets, OnSplatted, SceneModels, SceneStore, Scenes, Splatted, TakenApart,
};
use crate::work::stages::{Stage, Stages};
use crate::work::story_models::StoryModels;
use crate::work::{song_name, Queue};
use cut::{cut, gaussians, limits};
use rounds::Asked;
pub use rounds::{Next, Tried};
use stand::{said_of, stands_of};

/// What is told as a song's story's scenes are taken apart, and again as
/// each camera model's Gaussians of them are made: the song playing's
/// story, which takes them up if it is that song
/// ([`crate::work::scenes::PlayingStory::on_drawn`]).
pub type OnDrawn = Arc<dyn Fn(&Path) + Send + Sync>;

/// What draws the queue's preview of a scene's Gaussians the moment a
/// maker made them (`crate::gui::backdrop::preview::SplatPreviews`, on
/// the stories' thread); none where it cannot.
pub type Preview = Arc<dyn Fn(&Splatted<'_>) -> Option<image::RgbaImage> + Send + Sync>;

/// A song's lyrics as settled (for its story): none where it has none,
/// why not where they cannot be read now
/// ([`crate::work::lyrics::settled`] in the app).
pub type LyricsOf = Arc<dyn Fn(&Path) -> Result<Option<Lyrics>, String> + Send + Sync>;

/// The prompts a round holds encoded, in megabytes, and plans as many
/// songs as would fill that, before it leaves the rest of its songs to the
/// next round: about one song's.
pub const ENCODED_AHEAD_MB: usize = 512;

/// How long a song left without its story now (a model failed, a file
/// could not be read) is left out of the rounds the first time; each time
/// again in a row (for the same lyrics) twice as long, up to
/// [`MOST_RETRY`].
pub const RETRY: Duration = Duration::from_secs(60);

/// The longest a song left without its story now is left out.
pub const MOST_RETRY: Duration = Duration::from_secs(15 * 60);

/// How long the thread waits after the last ask before it starts a round:
/// the queue settled, every song whose lyrics came one after another is
/// in the round, each model loaded once for them all. The wait needs no
/// cap: the app asks only when the songs wanted or their lyrics change
/// (`crate::core::work::want_stories`), so it ends once the queue's lyrics
/// are in.
pub const SETTLE: Duration = Duration::from_secs(2);

/// The story's models, each run in its stage's turn.
pub trait Models: Send + Sync {
    /// The GPU's stages whose turns the models take, where they are
    /// registered.
    fn stages(&self) -> &Stages;
    /// The context the language model writes in on this card
    /// ([`super::context`]); why there is none now.
    fn context(&self) -> Result<usize, String>;
    /// `job` planned, its news told to `tell`.
    fn plan(&self, job: &StoryJob, tell: &mut dyn FnMut(Story)) -> Result<Plan, Failure>;
    /// The prompts of `drawing`'s pictures still to draw, encoded.
    fn encode(&self, drawing: &Drawing) -> Result<Encoded, String>;
    /// `drawing`'s pictures of `encoded` drawn while `still` wanted, each
    /// picture begun and each scene told to `tell`.
    fn draw(
        &self,
        drawing: &Drawing,
        encoded: &mut Encoded,
        still: &dyn Fn() -> bool,
        tell: &mut dyn FnMut(Story),
    ) -> Result<Drawn, String>;
    /// `scenes` (kept in `store`) taken apart while `still` wanted
    /// ([`scenes::take_apart`]).
    fn take_apart(
        &self,
        scenes: &Scenes,
        store: &SceneStore,
        still: &dyn Fn() -> bool,
    ) -> Result<TakenApart, String>;
    /// Whether the camera model of `maker` makes its Gaussians now (its
    /// model there, not failed this round); why not, in a few words naming
    /// it, where it does not: the story waits for them, not made now.
    fn makes(&self, maker: Maker) -> Result<(), String>;
    /// Whether the moods are heard (their model there).
    fn hears(&self) -> bool;
    /// The embeddings of a song's windows' `clips` ([`crate::work::moods`]),
    /// by the moods' model.
    fn moods(&self, clips: &[Patches]) -> Result<Vec<Vec<f32>>, String>;
    /// The Gaussians of `scenes` made by the camera model of `maker` while
    /// `still` wanted ([`scenes::camera::make_gaussians`]), each scene's
    /// handed to `made`; nothing where it is not made.
    fn gaussians(
        &self,
        maker: Maker,
        scenes: &Scenes,
        still: &dyn Fn() -> bool,
        made: &mut OnSplatted<'_>,
    ) -> Result<TakenApart<Duration>, String>;
    /// Whether a scene's limits are measured now ([`scenes::limits`]: a
    /// device to measure on, not failed this round); why not where they are
    /// not (none by default): the story waits for them, not made now.
    fn measures(&self) -> Result<(), String> {
        Err("nothing measures its 3D's limits".into())
    }
    /// A round begins: a model that failed in a round before (held off for
    /// the rest of that round, [`Models::makes`], [`Models::measures`]) is
    /// tried again; nothing by default.
    fn anew(&self) {}
    /// The limits of `what`, measured on the stories' own device (no model
    /// loaded for it); why not where they cannot be.
    fn measure(&self, what: &Measuring<'_>) -> Result<Limits, String> {
        let _ = what;
        Err("nothing measures the limits".into())
    }
}

/// The language model's file and its context on this card, decided once
/// (the first time it can be: the file there, a GPU) and kept: the stages'
/// count of its room and the room each answer makes take the same value
/// ([`super::context`] works it out from a budget that moves).
struct Language {
    file: PathBuf,
    context: OnceLock<usize>,
}

impl Language {
    /// Its context, decided on the first ask that can.
    fn context(&self) -> Result<usize, String> {
        if let Some(&context) = self.context.get() {
            return Ok(context);
        }
        let context = super::context(&self.file())?;
        Ok(*self.context.get_or_init(|| context))
    }

    /// Its file, where it is now.
    fn file(&self) -> PathBuf {
        locate(&self.file)
    }

    /// What the model takes on the GPU with its context; none while it
    /// cannot be worked out.
    fn footprint(&self) -> Option<jodel_gpu::Footprint> {
        Gemma::planned(&self.file(), self.context().ok()?).ok()
    }
}

/// The room the picture model makes its pictures in ([`Drawer::within`]):
/// what the story's models may hold on the card ([`super::models_room`]),
/// decided on the first ask and kept, so that what the stages count
/// ([`super::draw::memory`], planned once) and what it plans stay the same.
#[derive(Default)]
struct PictureRoom(OnceLock<Option<u64>>);

impl PictureRoom {
    fn get(&self) -> Option<u64> {
        *self.0.get_or_init(super::models_room)
    }

    /// What the picture model takes in it, said in the trace.
    fn footprint(&self) -> jodel_gpu::Footprint {
        let room = self.get();
        let planned = super::draw::memory(room);
        crate::trace::note(format_args!(
            "story: the drawer in a room of {} MB plans {} MB",
            room.map_or(0, |r| r >> 20),
            planned.total() >> 20
        ));
        planned
    }
}

/// The story's models on the GPU, where setup put them: each held for
/// its stage and registered there, set up on its first use in a turn.
pub struct GpuModels {
    /// The language model's file and the context decided for it.
    language: Arc<Language>,
    /// The language model, held for the story's plans.
    writer: Arc<jodel_gpu::Kept<StoryModel>>,
    encoder: Arc<jodel_gpu::Kept<TextEncoder>>,
    drawer: Arc<jodel_gpu::Kept<Drawer>>,
    /// The moods' model, CLAP2-S's audio tower.
    moods: Arc<jodel_gpu::Kept<GpuClap>>,
    nets: GpuNets,
    /// The camera models whose weights setup gets (where there is a GPU).
    cameras: Vec<(Maker, GpuCameraNet)>,
    /// What measures a scene's limits (none: nothing), and whether it
    /// failed this run (none asked again until the next start).
    measure: Option<(Measure, AtomicBool)>,
    /// The stages the models are registered in, and take their turns in:
    /// the process's.
    stages: &'static Stages,
}

impl GpuModels {
    /// The models in `files`, and the scenes' in `scenes`, registered for
    /// their stages; one that cannot be set up told to `unreadable`
    /// (checked, and said where it is gone or damaged).
    pub fn new(files: &StoryModels, scenes: SceneModels, unreadable: Unreadable) -> GpuModels {
        use crate::work::story_models::{
            ENCODER_DIR, LANGUAGE_FILE, PIPELINE_DIR, STYLE_FILE, TRANSFORMER_DIR,
        };
        let language = Arc::new(Language {
            file: files.language.clone(),
            context: OnceLock::new(),
        });
        let (planned, opened) = (Arc::clone(&language), Arc::clone(&language));
        let told = unreadable.clone();
        let writer = Arc::new(jodel_gpu::Kept::new(
            move || planned.footprint(),
            Box::new(move || {
                let gemma =
                    told.report(LANGUAGE_FILE, Gemma::open(&opened.file(), Precision::Fast))?;
                let name = gemma.gpu_name().to_owned();
                Ok((StoryModel { gemma }, name))
            }),
        ));
        let encoder = files.encoder.clone();
        let told = unreadable.clone();
        let encoder = Arc::new(jodel_gpu::Kept::new(
            || Some(TextEncoder::planned()),
            Box::new(move || {
                let loaded = TextEncoder::load(&locate(&encoder), Precision::Fast);
                let model = told.report(ENCODER_DIR, loaded)?;
                let name = model.gpu_name().to_owned();
                Ok((model, name))
            }),
        ));
        let (transformer, style) = (files.transformer.clone(), files.style.clone());
        let pipeline = files.pipeline.clone();
        let told = unreadable.clone();
        let room = Arc::new(PictureRoom::default());
        let planned = Arc::clone(&room);
        let drawer = Arc::new(jodel_gpu::Kept::new(
            move || Some(planned.footprint()),
            Box::new(move || {
                let (t, s, p) = (locate(&transformer), locate(&style), locate(&pipeline));
                // Any of the three may be the one at fault: each checked.
                let loaded =
                    Drawer::load(&t, &p, Some(&s), Precision::Fast).map(|d| d.within(room.get()));
                let loaded = told.report(STYLE_FILE, told.report(TRANSFORMER_DIR, loaded));
                let model = told.report(PIPELINE_DIR, loaded)?;
                let name = model.gpu_name().to_owned();
                Ok((model, name))
            }),
        ));
        let (counted, opened) = (files.moods.clone(), files.moods.clone());
        let told = unreadable.clone();
        let moods = Arc::new(jodel_gpu::Kept::new(
            move || {
                let t = jodel_tensors::SafeTensors::open(&locate(&counted)).ok()?;
                GpuClap::footprint(&t, Precision::Fast).ok()
            },
            Box::new(move || {
                let loaded = jodel_tensors::SafeTensors::open(&locate(&opened))
                    .and_then(|t| GpuClap::new(&t, Precision::Fast));
                let model = told.report(crate::work::moods::MODEL_FILE, loaded)?;
                let name = model.name();
                Ok((model, name))
            }),
        ));
        let stages = Stages::global();
        stages.register(Stage::Moods, Arc::clone(&moods) as Arc<dyn Resident>);
        stages.register(Stage::StoryPlan, Arc::clone(&writer) as Arc<dyn Resident>);
        stages.register(
            Stage::StoryEncode,
            Arc::clone(&encoder) as Arc<dyn Resident>,
        );
        stages.register(Stage::StoryDraw, Arc::clone(&drawer) as Arc<dyn Resident>);
        let cameras = (scenes.cameras.iter())
            .map(|(maker, file)| {
                let model = camera::camera(*maker);
                (*maker, GpuCameraNet::new(model, file.clone(), &unreadable))
            })
            .collect();
        GpuModels {
            language,
            writer,
            encoder,
            drawer,
            moods,
            nets: GpuNets::new(scenes, unreadable),
            cameras,
            measure: None,
            stages,
        }
    }

    /// Them, a scene's limits measured by `measure`.
    pub fn measuring(self, measure: Measure) -> GpuModels {
        GpuModels {
            measure: Some((measure, AtomicBool::new(false))),
            ..self
        }
    }

    /// The camera model of `maker` on the GPU, where setup gets it.
    fn camera(&self, maker: Maker) -> Option<&GpuCameraNet> {
        (self.cameras.iter()).find_map(|(m, net)| (*m == maker).then_some(net))
    }
}

/// A model that cannot be set up fails the song's plan as a model's
/// failure does ([`Failure::Model`]: not kept). A plan whose model failed
/// with its device lost is made again on the model set up anew
/// ([`jodel_gpu::Kept::run`]), told begun again first ([`Story::Planning`]),
/// so the preparation view starts the story afresh and tells nothing twice.
impl Models for GpuModels {
    fn stages(&self) -> &Stages {
        self.stages
    }

    fn context(&self) -> Result<usize, String> {
        self.language.context()
    }

    fn plan(&self, job: &StoryJob, tell: &mut dyn FnMut(Story)) -> Result<Plan, Failure> {
        let context = self.context().map_err(Failure::Model)?;
        let mut again = false;
        let planned = (self.writer).run(|gemma| {
            if std::mem::replace(&mut again, true) {
                tell(Story::Planning);
            }
            match job.run(gemma, context, &mut *tell) {
                Err(Failure::Model(why)) => Err(why),
                done => Ok(done),
            }
        });
        planned.unwrap_or_else(|why| Err(Failure::Model(why)))
    }

    fn encode(&self, drawing: &Drawing) -> Result<Encoded, String> {
        self.encoder.run(|encoder| drawing.encode(encoder))
    }

    fn draw(
        &self,
        drawing: &Drawing,
        encoded: &mut Encoded,
        still: &dyn Fn() -> bool,
        tell: &mut dyn FnMut(Story),
    ) -> Result<Drawn, String> {
        (self.drawer).run(|drawer| drawing.draw(encoded, drawer, still, &mut *tell))
    }

    fn take_apart(
        &self,
        scenes: &Scenes,
        store: &SceneStore,
        still: &dyn Fn() -> bool,
    ) -> Result<TakenApart, String> {
        scenes::take_apart(scenes, store, &self.nets, still)
    }

    /// Not there: setup did not get it (with a GPU it always does, so a
    /// setup left unfinished, or its file gone): the story not made now,
    /// said why, until it is.
    fn makes(&self, maker: Maker) -> Result<(), String> {
        let label = maker.label();
        match self.camera(maker).map(GpuCameraNet::why_not) {
            None => Err(format!("{label}'s model is not set up (setup gets it)")),
            Some(Some(why)) => Err(format!("{label}'s model: {why}")),
            Some(None) => Ok(()),
        }
    }

    fn hears(&self) -> bool {
        true
    }

    fn moods(&self, clips: &[Patches]) -> Result<Vec<Vec<f32>>, String> {
        self.moods.run(|model| model.embed(clips))
    }

    fn gaussians(
        &self,
        maker: Maker,
        scenes: &Scenes,
        still: &dyn Fn() -> bool,
        made: &mut OnSplatted<'_>,
    ) -> Result<TakenApart<Duration>, String> {
        // Only asked where it makes them ([`Models::makes`]).
        match self.camera(maker) {
            Some(net) => camera::make_gaussians(maker, scenes, net, still, made),
            None => Ok(TakenApart::All(Vec::new())),
        }
    }

    fn measures(&self) -> Result<(), String> {
        match &self.measure {
            None => Err("nothing measures its 3D's limits here".into()),
            Some((_, failed)) if failed.load(Ordering::Relaxed) => {
                Err("measuring its 3D's limits failed this round".into())
            }
            Some(_) => Ok(()),
        }
    }

    fn anew(&self) {
        for (_, net) in &self.cameras {
            net.again();
        }
        if let Some((_, failed)) = &self.measure {
            failed.store(false, Ordering::Relaxed);
        }
    }

    /// A failure holds it off until the next round ([`Models::anew`]).
    fn measure(&self, what: &Measuring<'_>) -> Result<Limits, String> {
        let (measure, failed) = self.measure.as_ref().ok_or("nothing measures the limits")?;
        let measured = measure(what);
        if measured.is_err() {
            failed.store(true, Ordering::Relaxed);
        }
        measured
    }
}

/// Where the stories are kept and what they are made from: the songs'
/// folders (their plans), the songs' scenes, and the songs' lyrics.
pub struct Places {
    /// The songs' folders ([`crate::store::dirs::Data::songs`]).
    pub songs: crate::store::song::Songs,
    /// The songs' scenes.
    pub scenes: SceneStore,
    /// The songs' lyrics.
    pub lyrics: LyricsOf,
}

/// The stories' thread.
pub struct StoryWorker {
    asked: Arc<Queue<Asked>>,
}

impl Drop for StoryWorker {
    fn drop(&mut self) {
        self.asked.stop();
    }
}

impl StoryWorker {
    /// Starts the thread: the stories made with `models`, kept in
    /// `places`, told on `outbox` (each scene's Gaussians as `preview`
    /// draws them), and each finished told to `on_drawn`.
    pub fn start(
        models: Arc<dyn Models>,
        places: Places,
        outbox: Outbox,
        (on_drawn, preview): (OnDrawn, Preview),
    ) -> StoryWorker {
        let asked = Arc::new(Queue::new(Asked::new(SETTLE)));
        let thread = Arc::clone(&asked);
        std::thread::Builder::new()
            .name("stories".into())
            .spawn(move || {
                jodel_gpu::pace::background();
                // A round once one is due and the queue has settled
                // ([`Asked::round_due`]).
                let (mut seen, mut next, mut tried) = (0, Next::Wait, Tried::default());
                while let Some(songs) =
                    thread.next_by(|a: &mut Asked| a.round_due(next, &mut seen, Instant::now()))
                {
                    let still = |song: &StorySong| !thread.stopped() && thread.lock().still(song);
                    let ask = Ask {
                        models: &*models,
                        places: &places,
                        still: &still,
                        outbox: &outbox,
                        on_drawn: &*on_drawn,
                        preview: &*preview,
                    };
                    next = round(&songs, &ask, &mut tried);
                }
            })
            .expect("a thread");
        StoryWorker { asked }
    }

    /// The stories of exactly `songs` wanted, in this order, the first
    /// `held` to play or not: the round under way gives up the songs no
    /// longer wanted (all of them where it did not begin with the song
    /// held), and the next takes these up once the queue has settled
    /// ([`SETTLE`]).
    pub fn want(&self, songs: Vec<StorySong>, held: bool) {
        self.asked.change(|a| a.ask(songs, held, Instant::now()));
    }
}

/// What a round works with: the models, where the stories are kept,
/// whether a song is still wanted, where its news go, what is told of
/// each song finished, and what draws each scene's Gaussians' preview.
pub struct Ask<'a> {
    /// The models.
    pub models: &'a dyn Models,
    /// Where the stories are kept.
    pub places: &'a Places,
    /// Whether a song is still wanted.
    pub still: &'a dyn Fn(&StorySong) -> bool,
    /// Where its news go.
    pub outbox: &'a Outbox,
    /// Told of each song finished.
    pub on_drawn: &'a dyn Fn(&Path),
    /// Draws each scene's Gaussians' preview as they are made ([`Preview`]).
    pub preview: &'a dyn Fn(&Splatted<'_>) -> Option<image::RgbaImage>,
}

/// Where a song's story stands in a round: to be planned, drawn (its
/// prompts encoded, or none to encode), its scenes taken apart, made into
/// each camera model's Gaussians, their limits measured. It is made (told
/// so) only past the last.
enum Stands {
    /// To be planned.
    Plan(StoryJob),
    /// Planned, its prompts to be encoded.
    Encode(Drawing),
    /// Its prompts encoded (none: every picture drawn), to be drawn.
    Draw(Drawing, Option<Encoded>),
    /// Drawn, its scenes to be taken apart.
    Cut(Scenes),
    /// Drawn and taken apart (its pictures told), its scenes' Gaussians of
    /// this camera model (and those after it) to be made.
    Gaussians(Maker, Scenes),
    /// Drawn and taken apart, every camera model's Gaussians made, some of
    /// their limits still to be measured ([`scenes::limits`]).
    Limits(Scenes),
}

/// The songs of a round, each where its story stands.
type Songs<'a> = Vec<(&'a StorySong, Stands)>;

/// The bytes of prompts a round holds encoded, and plans for, at most
/// ([`ENCODED_AHEAD_MB`]).
const AHEAD: usize = ENCODED_AHEAD_MB << 20;

/// One round: the stories of `songs` (those still wanted that `tried` does
/// not leave out: finished for their lyrics, or left without their story
/// now not long ago; each given up once the ask says it is no longer
/// wanted) looked at, then planned (while the songs planned would hold
/// less than [`ENCODED_AHEAD_MB`] of prompts encoded), then their prompts
/// encoded (while those held are less), then their pictures drawn and
/// described, then their scenes taken apart, then made into each camera
/// model's Gaussians, then their limits still owed measured, by the ask's
/// models in their turns (each model that failed in a round before tried
/// again: [`Models::anew`]); each song finished (made, past its limits, or
/// none for good) told ready and kept in `tried`, each left without its
/// story now told so and kept there to be tried again later. What comes
/// next: a round at once for the songs it left, else one when the first
/// song still wanted and left without its story now is to be tried again,
/// else none.
pub fn round(songs: &[StorySong], ask: &Ask, tried: &mut Tried) -> Next {
    let now = Instant::now();
    ask.models.anew();
    let looked: Vec<&StorySong> = (songs.iter())
        .filter(|s| !tried.rests(s, now) && (ask.still)(s))
        .collect();
    // The moods first, before the look below marks the songs whose story is
    // already made as finished: theirs are heard too.
    if ask.models.hears() {
        hear_all(ask, &looked);
    }
    let mut stands = Songs::new();
    for song in looked.into_iter().filter(|s| (ask.still)(s)) {
        match stands_of(song, ask) {
            Ok(stand @ (Stands::Gaussians(..) | Stands::Limits(_))) => {
                // Drawn and taken apart before: its pictures told to the
                // queue while its 3D waits its turn (not made yet).
                tell_pictures(ask, song);
                stands.push((song, stand));
            }
            Ok(stand) => stands.push((song, stand)),
            Err(fact) => finish(ask, tried, song, fact),
        }
    }
    let (mut planned, mut held, mut left) = (0, 0, false);
    let stands = step(stands, ask, |song, stand| {
        plan(ask, tried, (song, stand), (&mut planned, &mut left))
    });
    let stands = step(stands, ask, |song, stand| {
        encode(ask, tried, (song, stand), (&mut held, &mut left))
    });
    let stands = step(stands, ask, |song, stand| draw(ask, tried, song, stand));
    let mut stands = step(stands, ask, |song, stand| cut(ask, tried, song, stand));
    // The camera models as part of the preparation: each one's turn right
    // after the scenes' (SHARP's, then InfiniSplat's), in every round, each
    // model loaded once for all the round's songs; the story is made only
    // once they are.
    for model in camera::CAMERAS {
        stands = step(stands, ask, |song, stand| {
            gaussians(ask, tried, (song, stand), model)
        });
    }
    // Then the limits still owed (where they could not be measured as their
    // Gaussians were made, or were measured by another measure), no model
    // loaded for them; each song made past them.
    step(stands, ask, |song, stand| limits(ask, tried, song, stand));
    if left {
        return Next::Round;
    }
    match tried.due(songs.iter().filter(|s| (ask.still)(s))) {
        Some(at) => Next::At(at),
        None => Next::Wait,
    }
}

/// `songs` still wanted, each on through `then` (none: no further this
/// round).
fn step<'a>(
    songs: Songs<'a>,
    ask: &Ask,
    mut then: impl FnMut(&StorySong, Stands) -> Option<Stands>,
) -> Songs<'a> {
    (songs.into_iter())
        .filter(|(song, _)| (ask.still)(song))
        .filter_map(|(song, stand)| Some((song, then(song, stand)?)))
        .collect()
}

/// The language model's turn for `song` where it is to be planned (while
/// the prompts of the drawings planned this round, `planned` bytes once
/// encoded, are less than [`ENCODED_AHEAD_MB`]: else `left` for the next
/// round): on to its drawing; finished where its plan did not hold or was
/// cut off (kept as having none: [`Failure::for_good`]), not now where the
/// model failed. A drawing planned before counts its prompts as it
/// passes.
fn plan(
    ask: &Ask,
    tried: &mut Tried,
    (song, stand): (&StorySong, Stands),
    (planned, left): (&mut usize, &mut bool),
) -> Option<Stands> {
    let job = match stand {
        Stands::Plan(job) if *planned < AHEAD => job,
        Stands::Plan(_) => {
            *left = true;
            return None;
        }
        Stands::Encode(drawing) => {
            *planned += drawing.to_encode() * PROMPT_BYTES;
            return Some(Stands::Encode(drawing));
        }
        stand => return Some(stand),
    };
    let made = turn(ask, song, Stage::StoryPlan, Some(Story::Planning), |tell| {
        ask.models.plan(&job, tell)
    });
    match made {
        Ok(plan) => match Drawing::new(
            song.path.clone(),
            (
                job.song(),
                &plan,
                &crate::store::pieces::views::lines(job.song()),
            ),
            job.folder(),
        ) {
            Ok(drawing) => {
                *planned += drawing.to_encode() * PROMPT_BYTES;
                Some(Stands::Encode(drawing))
            }
            Err(e) => {
                not_now(
                    ask,
                    tried,
                    song,
                    format!("its pictures' seeds could not be read: {e}"),
                );
                None
            }
        },
        Err(failure) if failure.for_good() => {
            finish(ask, tried, song, StoryFact::NoStory);
            None
        }
        Err(failure) => {
            not_now(ask, tried, song, failure.why().into());
            None
        }
    }
}

/// The text encoder's turn for `song` where its prompts are to be
/// encoded, the prompts the round holds counted in `held`; none where it
/// holds [`ENCODED_AHEAD_MB`] already (`left` for the next round).
fn encode(
    ask: &Ask,
    tried: &mut Tried,
    (song, stand): (&StorySong, Stands),
    (held, left): (&mut usize, &mut bool),
) -> Option<Stands> {
    let Stands::Encode(drawing) = stand else {
        return Some(stand);
    };
    if *held >= AHEAD {
        *left = true;
        return None;
    }
    if drawing.to_encode() == 0 {
        return Some(Stands::Draw(drawing, None));
    }
    let read = turn(ask, song, Stage::StoryEncode, Some(Story::Reading), |_| {
        ask.models.encode(&drawing)
    });
    match read {
        Ok(prompts) => {
            *held += prompts.bytes();
            Some(Stands::Draw(drawing, Some(prompts)))
        }
        Err(why) => {
            not_now(ask, tried, song, why);
            None
        }
    }
}

/// The image model's turn for `song` where its pictures are to be drawn
/// (each picture begun and each scene told), then its scenes described:
/// on to taking them apart; none where it was given up (what is drawn
/// kept) or not done now.
fn draw(ask: &Ask, tried: &mut Tried, song: &StorySong, stand: Stands) -> Option<Stands> {
    let Stands::Draw(drawing, prompts) = stand else {
        return Some(stand);
    };
    let still = || (ask.still)(song);
    let drawn = match prompts {
        Some(mut prompts) => turn(ask, song, Stage::StoryDraw, None, |tell| {
            ask.models.draw(&drawing, &mut prompts, &still, tell)
        }),
        None => Ok(Drawn::All),
    };
    tell_driver_fault(ask.outbox, jodel_gpu::image::attention_fault());
    let kept = match drawn {
        Ok(Drawn::All) => drawing.keep(),
        Ok(Drawn::GivenUp) => return None,
        Err(why) => Err(why),
    };
    match kept.and_then(|()| drawing.scenes()) {
        Ok(scenes) => Some(Stands::Cut(scenes)),
        Err(why) => {
            not_now(ask, tried, song, why);
            None
        }
    }
}

/// The moods of `songs` heard, each still wanted when its turn comes
/// ([`hear`]): the next song's audio read on a thread of its own while this
/// one's is heard on the GPU, so the reading (most of a song's time) does
/// not stand between the songs.
fn hear_all(ask: &Ask, songs: &[&StorySong]) {
    let places = ask.places;
    std::thread::scope(|scope| {
        let read = |song: &StorySong| {
            let path = song.path.clone();
            std::thread::Builder::new()
                .name("moods reader".into())
                .spawn_scoped(scope, move || to_hear(places, &path))
                .expect("a thread")
        };
        // A cleared queue must also stop the read-ahead decoder.
        let mut next = songs
            .first()
            .filter(|s| (ask.still)(s))
            .map(|&song| read(song));
        for (i, &song) in songs.iter().enumerate() {
            let audio = next.take().and_then(|r| r.join().unwrap_or(None));
            next = songs
                .get(i + 1)
                .filter(|s| (ask.still)(s))
                .map(|&song| read(song));
            if let Some(audio) = audio {
                if (ask.still)(song) {
                    hear(ask, song, audio);
                }
            }
        }
    });
}

/// A song's audio read for its moods ([`to_hear`]).
struct ToHear {
    /// The song's folder.
    folder: PathBuf,
    /// Where the audio came from, for the model log.
    source: &'static str,
    /// The song mono at the model's rate.
    audio: Vec<f32>,
    /// When its reading began.
    started: Instant,
}

/// The audio of the song at `path` for its moods where none stand for it
/// in its folder: its kept stems, else its file. None where its moods are
/// kept, or it cannot be read now (noted in the trace, nothing more: a
/// round after hears it).
fn to_hear(places: &Places, path: &Path) -> Option<ToHear> {
    let name = song_name(path);
    let not_now = |why: String| {
        crate::trace::note(format_args!("moods: {name}: none now: {why}"));
        None
    };
    let Some(folder) = places.songs.folder(path) else {
        return not_now("its file could not be read".into());
    };
    match crate::work::moods::kept(&folder) {
        Ok(Some(_)) => return None,
        Ok(None) => {}
        Err(e) => return not_now(format!("its moods could not be read: {e}")),
    }
    let started = Instant::now();
    let source = match crate::store::stems::is_kept(&folder) {
        true => "its stems",
        false => "its file",
    };
    match crate::work::moods::audio_of(Some(&folder), path) {
        Ok(audio) => Some(ToHear {
            folder,
            source,
            audio,
            started,
        }),
        Err(e) => not_now(format!("{source} could not be read: {e}")),
    }
}

/// The moods' turn for `song`, its audio read ([`to_hear`]): heard window
/// by window, each batch told ([`Story::Moods`]); kept with its model log.
/// Moods not heard now are noted in the trace, nothing more: a round after
/// hears them.
fn hear(ask: &Ask, song: &StorySong, read: ToHear) {
    let name = song_name(&song.path);
    let not_now = |why: String| crate::trace::note(format_args!("moods: {name}: none now: {why}"));
    let ToHear {
        folder,
        source,
        audio,
        started,
    } = read;
    // Read while the song before was heard: that may have been this same
    // song, queued twice.
    if matches!(crate::work::moods::kept(&folder), Ok(Some(_))) {
        return;
    }
    let of = crate::work::moods::windows(audio.len()).len();
    let begun = Story::Moods(Arc::new(MoodsSoFar::of(0, of, &[])));
    let heard = turn(ask, song, Stage::Moods, Some(begun), |tell| {
        let mut said = |done, of, so_far: &[crate::work::moods::Summary]| {
            tell(Story::Moods(Arc::new(MoodsSoFar::of(done, of, so_far))));
        };
        let mut model = |clips: &[Patches]| ask.models.moods(clips);
        crate::work::moods::listen(&audio, &mut model, &mut said)
    });
    let moods = match heard {
        Ok(moods) => moods,
        Err(e) => return not_now(e),
    };
    let log = crate::work::moods::log_text(&moods, source, started.elapsed());
    crate::work::moods::log(&folder, &log);
    if let Err(e) = crate::work::moods::store(&folder, &moods) {
        not_now(format!("not kept: {e}"));
    }
}

/// What the status line says where the graphics driver computes the/// pictures' fast attention wrongly.
const DRIVER_NOTE: &str = "The graphics driver gets part of the fast picture drawing wrong, \
     so pictures are drawn the slower way. Updating the graphics driver fixes it.";

/// Whether [`DRIVER_NOTE`] was said (once a process, as the check is made).
static DRIVER_TOLD: AtomicBool = AtomicBool::new(false);

/// Where the picture models' check found their fast attention wrong
/// (`fault`: why, naming the GPU and its driver), the first time: why noted
/// in the trace, and [`DRIVER_NOTE`] said on the status line.
fn tell_driver_fault(outbox: &Outbox, fault: Option<&str>) {
    let Some(fault) = fault else {
        return;
    };
    if !DRIVER_TOLD.swap(true, Ordering::Relaxed) {
        crate::trace::note(format_args!(
            "story: {fault}; pictures use the f32 attention"
        ));
        outbox.send(Action::Info(DRIVER_NOTE.to_owned()));
    }
}

/// `job` for `song`, in `stage`'s turn in the models' stages
/// ([`Models::stages`]): told working while it runs, with
/// the step `begun` (where the job does not tell its own) and the news it
/// tells (given `tell`), noted in the trace with how long it took (its
/// model's setup included) and whether it was done (why not is the
/// caller's to say).
fn turn<T, E>(
    ask: &Ask,
    song: &StorySong,
    stage: Stage,
    begun: Option<Story>,
    job: impl FnMut(&mut dyn FnMut(Story)) -> Result<T, E>,
) -> Result<T, E> {
    turn_of(ask, song, (&[stage], &format!("{stage:?}")), begun, job)
}

/// [`turn`] in a turn of `stages` (none: one that loads no model), noted
/// in the trace as `what`.
fn turn_of<T, E>(
    ask: &Ask,
    song: &StorySong,
    (stages, what): (&[Stage], &str),
    begun: Option<Story>,
    mut job: impl FnMut(&mut dyn FnMut(Story)) -> Result<T, E>,
) -> Result<T, E> {
    let name = song_name(&song.path);
    ask.models.stages().run(stages, &name, || {
        let started = Instant::now();
        let working = |on| {
            ask.outbox.send(Action::Working {
                path: song.path.clone(),
                job: Job::Story,
                on,
            });
        };
        working(true);
        let tell = &mut teller(ask.outbox, &song.path);
        if let Some(begun) = begun.clone() {
            tell(begun);
        }
        let made = job(tell);
        working(false);
        let how = if made.is_ok() { "done" } else { "not done" };
        crate::trace::took(format_args!("story: {name}: {what} {how}"), started, true);
        made
    })
}

/// `song` told ready with `fact`: made, or none for good, kept in `tried`
/// as finished for its lyrics; or not now ([`not_now`]).
fn finish(ask: &Ask, tried: &mut Tried, song: &StorySong, fact: StoryFact) {
    if let StoryFact::NotNow(why) = fact {
        return not_now(ask, tried, song, why);
    }
    tried.finish(song);
    told(ask, song, fact);
}

/// `song` left without its story now, for `why`: told so, noted in the
/// trace, and kept in `tried` to be tried again later ([`Tried::fail`]).
fn not_now(ask: &Ask, tried: &mut Tried, song: &StorySong, why: String) {
    let wait = tried.fail(song, Instant::now());
    let name = song_name(&song.path);
    crate::trace::note(format_args!(
        "story: {name}: no story now: {why} (tried again in {} s)",
        wait.as_secs()
    ));
    told(ask, song, StoryFact::NotNow(why));
}

/// `song`'s story told ready with `fact`; made, its pictures told before
/// it ([`tell_pictures`]).
fn told(ask: &Ask, song: &StorySong, fact: StoryFact) {
    if fact == StoryFact::Made {
        tell_pictures(ask, song);
    }
    ask.outbox.send(Action::Ready {
        path: song.path.clone(),
        job: Job::Story,
        facts: Some(Facts::Story {
            lyrics: song.lyrics,
            fact,
        }),
    });
}

/// `song`'s pictures, drawn and taken apart, told for the queue's icons:
/// its scenes in a few words and small, and its scenes in 3D so far
/// ([`said_of`]); nothing where they are not read.
fn tell_pictures(ask: &Ask, song: &StorySong) {
    if let Some((said, gaussians)) = said_of(song, ask) {
        for part in [Heard::Told(Arc::new(said)), Heard::Gaussians(gaussians)] {
            let path = song.path.clone();
            ask.outbox.send(Action::Heard { path, part });
        }
    }
}

/// What tells the story of the song at `path` on `outbox`.
fn teller<'a>(outbox: &'a Outbox, path: &'a Path) -> impl FnMut(Story) + 'a {
    move |story| {
        outbox.send(Action::Heard {
            path: path.to_owned(),
            part: Heard::Story(story),
        });
    }
}

#[cfg(test)]
mod tests;
