//! What goes into [`crate::core::update`] and what comes out.

use std::path::PathBuf;
use std::sync::Arc;

use jodel_playback::{Command, Event};

use crate::browser::{Details, Entry};
use crate::core::keymap::Op;
use crate::core::prep::SplatPreview;
use crate::core::story_limits::Limits;
use crate::core::{DeviceChoice, SettingsRow, Side};
use crate::work::scenes::splats::Maker;

/// Work the workers do on a file in the background.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Job {
    /// Its beats, bars and stems analysed.
    Rhythm,
    /// Its lyrics looked up, or their words timed.
    Lyrics,
    /// Its karaoke story planned, its pictures drawn, its scenes taken
    /// apart, made into every camera model's 3D Gaussians and their limits
    /// measured ([`crate::work::story`]).
    Story,
}

impl Job {
    /// Every job.
    pub const ALL: [Job; 3] = [Job::Rhythm, Job::Lyrics, Job::Story];

    /// The job whose result this one is made from (the story from the
    /// lyrics): another result of it makes this one's to be made again.
    pub fn needs(self) -> Option<Job> {
        match self {
            Job::Story => Some(Job::Lyrics),
            Job::Rhythm | Job::Lyrics => None,
        }
    }
}

/// What a file's analysis found, as the queue's icons show it.
#[derive(Clone, Debug, PartialEq)]
pub struct RhythmFacts {
    /// Its tempo, when its beat is clear.
    pub bpm: Option<f64>,
    /// Its key on the Camelot wheel (`8A`), when found.
    pub key: Option<String>,
    /// Whether its stems were separated (and kept).
    pub stems: bool,
}

impl RhythmFacts {
    /// The facts of `analysis`.
    pub fn of(analysis: &jodel_rhythm::Analysis) -> RhythmFacts {
        RhythmFacts {
            bpm: analysis.summary.map(|s| s.bpm).filter(|b| *b > 0.0),
            key: analysis.key.as_ref().map(|k| k.camelot()),
            stems: analysis.stems,
        }
    }
}

/// How a file's lyrics were settled, as the queue's icons show it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LyricsFacts {
    /// Found, and their words timed by us.
    Timed,
    /// Found, their words not timed (no speech model, or it failed).
    Untimed,
    /// None found anywhere: heard from the voice by a speech recogniser
    /// (and timed), so they may be wrong.
    Heard,
    /// The track has no words.
    Instrumental,
    /// None found.
    NotFound,
    /// They could not be looked up (asked again later).
    Failed,
}

/// A file's lyrics as settled: how, as the queue's icons show it, and
/// which they are (a fingerprint of them as shown: settled again the same,
/// the same fingerprint), what the story is made from; and what the
/// queue's lyrics icon says of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SettledLyrics {
    /// How.
    pub how: LyricsFacts,
    /// Which: [`SettledLyrics::print`] of them as shown, 0 with none.
    pub print: u64,
    /// In a few words ([`crate::core::karaoke::describe_answer`]).
    pub said: String,
}

impl SettledLyrics {
    /// How `answer` settles them, and which they are.
    pub fn of(answer: &crate::work::lyrics::Answer) -> SettledLyrics {
        use crate::work::lyrics::Answer;
        let print = match answer {
            Answer::Found { lyrics, timed, .. } => {
                SettledLyrics::print(timed.as_ref().unwrap_or(lyrics))
            }
            Answer::Instrumental | Answer::NotFound | Answer::Failed(_) => 0,
        };
        SettledLyrics {
            how: LyricsFacts::of(answer),
            print,
            said: crate::core::karaoke::describe_answer(answer),
        }
    }

    /// The fingerprint of `lyrics`: hashes Enhanced LRC (words and every time)
    /// together with the sung-line spans (capturing `WordEdit::not_sung` and
    /// backing/omitted flags that LRC does not serialize).
    pub fn print(lyrics: &jodel_lyrics::Lyrics) -> u64 {
        let mut h = xxhash_rust::xxh3::Xxh3::new();
        h.update(lyrics.to_lrc().as_bytes());
        h.update(&[0]);
        for (start, end) in crate::core::singing::sung_lines_iter(lyrics) {
            h.update(&start.to_bits().to_le_bytes());
            h.update(&end.to_bits().to_le_bytes());
        }
        h.digest()
    }
}

/// How a song's story stands once its worker told it ([`Facts::Story`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoryFact {
    /// Made: planned, drawn, its scenes taken apart, every camera model's
    /// Gaussians of them made and their limits measured (the game's
    /// backdrop has all it moves through).
    Made,
    /// None, for good: no lyrics or no timed sung lines, or a plan that
    /// did not hold (the game cannot be played over it).
    NoStory,
    /// Not made now, and why (a model that failed, a file that could not
    /// be read): tried again later.
    NotNow(String),
}

impl LyricsFacts {
    /// How `answer` settles them.
    pub fn of(answer: &crate::work::lyrics::Answer) -> LyricsFacts {
        use crate::work::lyrics::Answer;
        match answer {
            Answer::Found { lyrics, .. }
                if matches!(lyrics.source, jodel_lyrics::Source::Transcribed(_)) =>
            {
                LyricsFacts::Heard
            }
            Answer::Found { timed: Some(_), .. } => LyricsFacts::Timed,
            Answer::Found { .. } => LyricsFacts::Untimed,
            Answer::Instrumental => LyricsFacts::Instrumental,
            Answer::NotFound => LyricsFacts::NotFound,
            Answer::Failed(_) => LyricsFacts::Failed,
        }
    }
}

/// What a finished job's facts make of it ([`QueueFacts::take`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Took {
    /// Done.
    Done,
    /// Done, its result another than before: every job made from it is
    /// to be done again ([`Job::needs`]).
    Changed,
    /// Not done now: still to come, its why kept.
    StillToCome,
    /// Of what is no longer so: dropped, nothing taken in.
    Stale,
}

/// What a file's work found so far, as the queue's icons show it: each
/// `None` until that part is done, then whether the file has it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QueueFacts {
    /// Its key.
    pub key: Option<bool>,
    /// Its stems, separated and kept.
    pub stems: Option<bool>,
    /// Its tempo (a clear beat).
    pub tempo: Option<bool>,
    /// Its tempo as the analysis found it, beats a minute, to say it.
    pub bpm: Option<f64>,
    /// Its key on the Camelot wheel as the analysis found it, to say it.
    pub camelot: Option<String>,
    /// Its lyrics, once settled.
    pub lyrics: Option<SettledLyrics>,
    /// Whether its lyrics are audited by hand, as its record was last read
    /// or written ([`Action::Audited`]).
    pub audited: bool,
    /// Its story, as its worker last told it.
    pub story: Option<StoryFact>,
    /// Its stems' rough outlines, once read or made.
    pub outlines: Option<Arc<StemOutlines>>,
    /// Its story's pictures (drawn and taken apart), as the queue's icons
    /// show them.
    pub told: Option<Arc<StoryTold>>,
    /// Its story's scenes in 3D, as last told.
    pub gaussians: Option<GaussiansTold>,
    /// Whether all required 3D Gaussians and camera limits are done (set by
    /// hydration and verification so `◈` lights immediately before lazy
    /// [`GaussiansTold`] / [`SplatPreview`] payloads load).
    pub gaussians_done: bool,
}

impl QueueFacts {
    /// Takes in the whole analysis's facts.
    pub fn analysed(&mut self, f: &RhythmFacts) {
        self.key = Some(f.key.is_some());
        self.stems = Some(f.stems);
        self.tempo = Some(f.bpm.is_some());
        self.bpm = f.bpm;
        self.camelot.clone_from(&f.key);
    }

    /// Takes in what finished `facts` found, and what that makes of its
    /// job ([`Took`]): lyrics with another fingerprint than before changed
    /// (what the jobs made from them are made of: none before, not
    /// changed; settled otherwise with the same words, not changed
    /// either); a story not made now still to come; a story of other
    /// lyrics than those settled now (they changed while it was made)
    /// stale, not taken in.
    pub fn take(&mut self, facts: Facts) -> Took {
        match facts {
            Facts::Rhythm(f) => {
                self.analysed(&f);
                Took::Done
            }
            Facts::Lyrics(f) => match (f.print, self.lyrics.replace(f)) {
                (print, Some(was)) if was.print != print => Took::Changed,
                _ => Took::Done,
            },
            Facts::Story { lyrics, .. } if lyrics != self.lyrics_print() => Took::Stale,
            Facts::Story { fact, .. } => {
                let took = match fact {
                    StoryFact::NotNow(_) => Took::StillToCome,
                    StoryFact::Made | StoryFact::NoStory => Took::Done,
                };
                self.story = Some(fact);
                took
            }
        }
    }

    /// The fingerprint of the lyrics settled (0: none settled, or none
    /// found), what a story is made of.
    pub fn lyrics_print(&self) -> u64 {
        self.lyrics.as_ref().map_or(0, |l| l.print)
    }

    /// What `job` found, forgotten: it is to be done again.
    pub fn forget(&mut self, job: Job) {
        match job {
            Job::Rhythm => {
                (self.key, self.stems, self.tempo) = (None, None, None);
                self.outlines = None;
            }
            Job::Lyrics => self.lyrics = None,
            Job::Story => {
                (self.story, self.told, self.gaussians) = (None, None, None);
                self.gaussians_done = false;
            }
        }
    }
}

/// A part of a song's preparation told while it goes on, in the order
/// they come ([`Action::Heard`]): the key once the file is decoded, the
/// stems as they are separated and once they all are, the beat once
/// decided; the lyrics' steps and what they find; the song's story as it
/// is planned, written and drawn ([`crate::core::prep`]).
#[derive(Clone, Debug, PartialEq)]
pub enum Heard {
    /// The key was looked for: the one found.
    Key(Option<jodel_rhythm::key::Key>),
    /// A chunk of the stems separated: the stems so far.
    Separating(Arc<crate::core::prep::Separating>),
    /// The stems kept are being measured for their loudness alone (the
    /// stems' step owed again for it: a song prepared before it was part
    /// of the step, [`crate::work::loudness`]).
    Measuring,
    /// The stems are separated and kept, and their loudness measured.
    Stems,
    /// The beat decided.
    Beats(Arc<crate::core::prep::BeatsFound>),
    /// A step of the lyrics begun, or what it found.
    Lyrics(crate::core::prep::Words),
    /// The song's story, as it is planned, written and drawn.
    Story(crate::core::prep::Story),
    /// Its stems' rough outlines, once its stems are kept.
    Outlines(Arc<StemOutlines>),
    /// Its story's pictures drawn and taken apart (its 3D may still be to
    /// come), and again once it is made: its scenes in a few words and
    /// small.
    Told(Arc<StoryTold>),
    /// How many of its story's scenes have their 3D Gaussians, told with
    /// its pictures and again as more are made.
    Gaussians(GaussiansTold),
}

/// The points of a stem's outline ([`StemOutlines`]).
pub const OUTLINE_POINTS: usize = 300;

/// A song's stems' rough outlines, as the queue's stems icon shows them:
/// each stem's loudness (RMS) at [`OUTLINE_POINTS`] points through the song,
/// `0..=255` on the dB scale from -60 dBFS to full scale, in the stems'
/// order (`jodel_rhythm::stems::Stem::ALL`: bass, drums, other, vocals).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StemOutlines {
    /// Each stem's.
    pub levels: [Vec<u8>; 4],
}

/// A song's story as the queue's story and pictures icons show it, read
/// once its pictures are drawn and taken apart: its scenes' descriptions in a few words, and
/// their pictures small ([`STORY_THUMB_WIDTH`] across).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoryTold {
    /// Its scenes in words, a line each, cut short.
    pub said: String,
    /// Its pictures, small, in order.
    pub thumbs: Vec<Arc<image::RgbaImage>>,
}

/// A song's story's scenes in 3D as the queue's icon shows it: how many
/// scenes it has, and of them how many have their Gaussians kept, by each
/// model that makes them ([`Maker::ALL`]),
/// named as the screen names it, and each scene's limits measured of them
/// ([`crate::work::scenes::limits`]); and the latest scene's Gaussians made,
/// as a frame of them. Told with its pictures, and again with each
/// scene's Gaussians as they are made and measured (its count gone up, its
/// limits, its preview).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GaussiansTold {
    /// Its scenes.
    pub scenes: usize,
    /// Each model's name and how many scenes have its Gaussians.
    pub made: Vec<(&'static str, usize)>,
    /// Each model's name and each scene's limits measured of its Gaussians
    /// (none: not measured yet).
    pub limits: Vec<(&'static str, Vec<Option<Limits>>)>,
    /// The latest scene's Gaussians made, previewed; for a story made in
    /// an earlier run, the latest kept (none: none drawn, or none kept).
    pub latest: Option<SplatPreview>,
}

impl GaussiansTold {
    /// Every scene has every model's Gaussians, and their limits.
    pub fn whole(&self) -> bool {
        let measured =
            |l: &Vec<Option<Limits>>| l.len() == self.scenes && l.iter().all(Option::is_some);
        self.made.iter().all(|&(_, n)| n == self.scenes)
            && self.limits.iter().all(|(_, l)| measured(l))
    }

    /// The limits of `maker`'s Gaussians of scene `index`, where measured.
    pub fn limits_of(&self, maker: Maker, index: usize) -> Option<Limits> {
        let (_, all) = (self.limits.iter()).find(|(name, _)| *name == maker.label())?;
        all.get(index).copied().flatten()
    }

    /// `maker`'s Gaussians of scene `index` measured: their `limits`.
    pub fn measured(&mut self, maker: Maker, index: usize, limits: Limits) {
        let mine = (self.limits.iter_mut()).find(|(name, _)| *name == maker.label());
        if let Some(at) = mine.and_then(|(_, all)| all.get_mut(index)) {
            *at = Some(limits);
        }
    }

    /// `maker`'s Gaussians made of one more scene, previewed by `latest`
    /// where one was drawn (else the one before kept).
    pub fn made_one(&mut self, maker: Maker, latest: Option<SplatPreview>) {
        if let Some((_, n)) = self
            .made
            .iter_mut()
            .find(|(name, _)| *name == maker.label())
        {
            *n = (*n + 1).min(self.scenes);
        }
        self.latest = latest.or(self.latest.take());
    }

    /// `self` told after `was`: its counts, and its preview, else the one
    /// shown before (counts told without one keep it).
    pub fn after(self, was: Option<&GaussiansTold>) -> GaussiansTold {
        let latest = self.latest.or_else(|| was.and_then(|w| w.latest.clone()));
        GaussiansTold { latest, ..self }
    }
}

/// How wide a story's picture is kept for the queue's pictures icon
/// ([`StoryTold::thumbs`]), in pixels.
pub const STORY_THUMB_WIDTH: u32 = 96;

/// What a finished job found ([`Action::Ready`]).
#[derive(Clone, Debug, PartialEq)]
pub enum Facts {
    /// The analysis's.
    Rhythm(RhythmFacts),
    /// The lyrics'.
    Lyrics(SettledLyrics),
    /// The story's (not made now: the job still to come), and the
    /// fingerprint of the lyrics it was made of
    /// ([`SettledLyrics::print`]).
    Story {
        /// The lyrics' fingerprint.
        lyrics: u64,
        /// How it stands.
        fact: StoryFact,
    },
}

/// Every input to the UI core.
#[derive(Clone, Debug)]
pub enum Action {
    /// A named operation (from a key, a button or the palette).
    Op(Op),
    /// A character typed into the filter or the palette.
    Type(char),
    /// Text pasted: from the clipboard after [`Effect::ReadClipboard`]. It goes into the palette or the filter,
    /// and opens the filter on the main screen.
    Paste(String),

    /// The Ctrl key, as the frontend saw it: held in the browser, it
    /// previews the file selected ([`crate::core::preview`]).
    Ctrl(crate::core::preview::Ctrl),
    /// The window took the keyboard's focus (`true`) or lost it.
    Focused(bool),
    /// The key of a held row let go of (or the window left while it was
    /// held; [`crate::core::keymap::Binding::held`]): what it does ends,
    /// where it was going on (the demo stops singing at once,
    /// [`crate::core::singing::Demo`]; a key of the Synth tab's keyboard
    /// lets its note go).
    Released(crate::core::keymap::Op),
    /// A press of the pointer, or a key, begun or ended: what is edited in
    /// between is one step of the history ([`crate::core::history`]).
    Gesture(crate::core::history::Gesture),
    /// Select a list row (mouse).
    SelectRow(usize),
    /// A click on a list row: selects it, and a second click soon after
    /// on the same row does what `enter` does on it.
    ClickRow(usize),
    /// Queue a list row (right click).
    EnqueueRow(usize),
    /// The queue was saved as a playlist there, or why not.
    QueueSaved(Result<PathBuf, String>),
    /// A playlist's tracks, or why they could not be read.
    PlaylistRead {
        /// The playlist.
        path: PathBuf,
        /// Its tracks.
        tracks: Result<Vec<PathBuf>, String>,
        /// Where they go.
        how: Placing,
    },
    /// The queue row being dragged is over this row: it moves there.
    QueueDrag(usize),
    /// The drag of a queue row ended.
    QueueDragEnd,
    /// Scroll the list by rows (mouse wheel).
    Scroll(i32),
    /// Show this side of the list pane.
    ShowSide(Side),
    /// Seek to a fraction of the track (a click on the progress bar, or the
    /// end of a drag).
    SeekTo(f64),
    /// The progress bar is being dragged to this fraction.
    SeekDrag(f64),
    /// Open the settings at this row (the device name in the signal path
    /// opens the device list).
    OpenSettings(SettingsRow),
    /// Select a settings row and step its value (`-1`, `0`: select only, or
    /// for the device row open the list, `1`).
    SettingsClick(usize, i32),
    /// An entry of the settings' list open clicked: a device, a theme or a
    /// row of the data folder's list
    /// ([`crate::core::FolderPick::rows`]), as `enter` on it.
    SettingsChoose(usize),
    /// The microphones' list opened on the tab showing (listed afresh),
    /// or closed there ([`crate::core::mics`]).
    MicList,
    /// Microphone `index` of the microphones' list chosen.
    ChooseMic(usize),

    /// A folder's subfolders listed for the data folder's list (`None`:
    /// the drives).
    FoldersListed(Option<PathBuf>, Vec<PathBuf>),
    /// Run the palette's match at this index.
    PaletteRun(usize),
    /// Scroll the help screen.
    HelpScroll(i32),
    /// A point of a Transition block's lanes, `time` seconds into its track,
    /// was pressed (`extend`: dragged to, selecting bars). A second press on
    /// the same beat soon after is a double click: the playing track plays
    /// from there, the next track's cue goes there.
    TransitionPoint {
        /// The block.
        block: super::lanes::Block,
        /// Seconds into its track.
        time: f64,
        /// Dragged to rather than pressed.
        extend: bool,
    },
    /// A Transition block's overview or lanes were clicked: the playing track
    /// seeks there, the next one's view goes there (`ease`: smooth 300 ms
    /// viewport glide for right-click jumps).
    TransitionJump {
        /// The block.
        block: super::lanes::Block,
        /// Seconds into its track.
        time: f64,
        /// Smoothly ease the viewport over [`super::timeview::EASE_MS`].
        ease: bool,
    },
    /// The wheel over the Transition tab: zoom in (negative) or out; with
    /// `scroll` (over the whole track), the block's view moves by that
    /// many tenths instead.
    TransitionWheel {
        /// The block under the pointer.
        block: super::lanes::Block,
        /// Steps, negative up.
        steps: i32,
        /// Shift held: scroll rather than zoom.
        scroll: bool,
        /// Seconds into the block's track under the pointer (the lanes): a
        /// zoom keeps it where it is.
        at: Option<f64>,
    },
    /// The secondary button drags a view: a Transition block's or the
    /// lyrics editor's.
    Pan {
        /// The view.
        of: super::timeview::PanOf,
        /// Pressed, moved or let go of.
        input: super::timeview::PanInput,
    },
    /// A Karaoke slider was pressed or dragged to a share of its range.
    KaraokeSlide {
        /// The slider.
        slider: super::sliders::Slider,
        /// Where, 0 to 1.
        share: f64,
    },
    /// The drag of a Karaoke slider ended.
    KaraokeSlideEnd,
    /// The wheel turned over a Karaoke slider (no drag starts).
    KaraokeStep {
        /// The slider.
        slider: super::sliders::Slider,
        /// By how many of its steps ([`super::sliders::Slider::stepped`]):
        /// up while positive.
        by: i32,
    },
    /// What the app tells of the sync under way ([`crate::core::sync`]).
    Sync(crate::core::sync::SyncEvent),
    /// The mouse on the Mixer tab's desk.
    Desk(crate::core::desk::DeskAction),
    /// The pointer and the window on the Synth tab.
    Synth(crate::core::synth_tab::SynthAction),
    /// The pointer and the window on the Sequencer tab.
    Sequencer(crate::core::sequencer::SeqAction),
    /// The pointer and the window on the Themes tab.
    Themes(crate::core::themes_tab::ThemesAction),
    /// The pointer and the window on the Shader tab.
    Shader(crate::core::shader_tab::ShaderAction),
    /// The pointer and the window on the Story tab.
    Story(crate::core::story_tab::StoryAction),
    /// A song's story read whole for the Story tab, or why not (for
    /// [`Effect::ReadStory`]).
    StoryRead(
        PathBuf,
        Result<Arc<crate::work::story::inspect::Inspected>, String>,
    ),
    /// A song's moods read for the Story tab (none: none kept), for
    /// [`Effect::ReadMoods`].
    MoodsRead(PathBuf, Option<Arc<crate::work::moods::panel::Panel>>),
    /// The pointer moved (Karaoke mode shows its pointer, and its controls
    /// while it is near the bottom).
    PointerMoved {
        /// The share of the window's height below the pointer: 0 at the
        /// bottom, 1 at the top.
        from_bottom: f32,
    },
    /// The pointer left the window (Karaoke mode's controls go in a while).
    PointerLeft,

    /// What the window's size does to the keys and the pointer, measured
    /// again (the window reports it whenever it changes).
    Fit(super::Fit),
    /// The clock: milliseconds since the start.
    Tick(u64),

    /// A folder was listed (or failed to be).
    Listed {
        /// The folder.
        dir: PathBuf,
        /// Its rows, or the error.
        result: Result<Vec<Entry>, String>,
    },
    /// A file's details were read.
    Details(PathBuf, Details),
    /// These files were not read after all (no longer on screen).
    DetailsDropped(Vec<PathBuf>),
    /// Search results.
    SearchHits {
        /// The search.
        id: u64,
        /// What it found since the last batch.
        hits: Vec<Entry>,
    },
    /// A search finished.
    SearchDone {
        /// The search.
        id: u64,
    },
    /// A folder walk for queueing finished.
    Walked {
        /// What the walk was for.
        purpose: WalkPurpose,
        /// The playable files found, in order.
        paths: Vec<PathBuf>,
    },
    /// What was typed after `/` is not an existing folder, file or drive:
    /// it is searched for below the folder instead.
    JumpMissed {
        /// What was typed.
        text: String,
    },
    /// What was typed after `/` is an existing folder or file: show this
    /// folder, with this file selected.
    JumpTo {
        /// The folder.
        dir: PathBuf,
        /// The file to select in it.
        select: Option<PathBuf>,
    },
    /// The output devices were listed.
    Devices(Result<Vec<DeviceChoice>, String>),
    /// The microphones listed (for [`Effect::ListMics`]).
    Mics(Result<Vec<crate::core::mics::MicChoice>, String>),
    /// The playback engine reported something.
    Engine(Event),
    /// A file's beats were analysed by a recipe (or could not be).
    Rhythm(
        PathBuf,
        super::RhythmRecipe,
        Result<Arc<super::Rhythmed>, String>,
    ),
    /// The GPU for stems, by name.
    Gpu(String),
    /// What was found of a file's lyrics.
    Lyrics(PathBuf, crate::work::lyrics::Answer),
    /// What came of Edit Mode's write of a file's edits by hand.
    LyricsWritten(PathBuf, crate::work::lyrics::WriteAck),
    /// Karaoke mode's Edit Mode: on or off, a word held, dragged or let go
    /// of, a text written, the edits saved, dropped or forgotten
    /// ([`crate::core::karaoke::edit`]).
    KaraokeEdit(crate::core::karaoke::edit::EditAct),
    /// What the frame shows of Edit Mode's labels, told as it changes (the
    /// window's, no input of the user's:
    /// [`crate::core::karaoke::edit::labels::Seen`]).
    LabelsSeen(crate::core::karaoke::edit::labels::Seen),
    /// What Edit Mode read of its song in the background as it came on:
    /// its takes and its labels ([`crate::core::karaoke::edit::takes::Read`]).
    EditRead(Box<crate::core::karaoke::edit::takes::Read>),
    /// The song's timing as detected read again as Revert was asked
    /// ([`Effect::ReadDetected`], by the read's number), or why it cannot
    /// be.
    DetectedRead(PathBuf, u64, Result<Arc<jodel_lyrics::Lyrics>, String>),
    /// What the song's preparation of its vocal tracks came to: kept, whole
    /// and current (Inspect reads them again where it found the song not
    /// prepared), or given up on this run, why
    /// ([`crate::core::karaoke::edit::inspect::prepared`]).
    TracksPrepared(PathBuf, Result<(), String>),
    /// The song's preparation kept its original singer's phrases, the
    /// shine's yardstick (measured now, or found standing for words the
    /// karaoke asked for): the song sung reads them in again
    /// ([`crate::core::karaoke::KaraokeState::shine_kept`]).
    ShinePrepared(PathBuf),
    /// Theme look strengths verified/measured in background preparation for
    /// `path` at `stamp`.
    LookStrengths {
        /// The track's file path.
        path: PathBuf,
        /// Input stamp the strengths were measured for.
        stamp: super::look_strengths::LookStrengthStamp,
        /// The loaded/measured strengths table.
        strengths: Arc<crate::work::look_strengths::LookStrengths>,
    },
    /// The vocal tracks Inspect asked for (by the song and the read's
    /// number), or why there are none.
    InspectRead(
        PathBuf,
        u64,
        Result<
            Arc<crate::core::karaoke::edit::inspect::Evidence>,
            crate::work::lyrics::tracks::NoTracks,
        >,
    ),
    /// A worker started (`on`) or ended work on a file: its analysis, or
    /// its lyrics looked up or timed.
    Working {
        /// The file.
        path: PathBuf,
        /// Which work.
        job: Job,
        /// Started, else ended.
        on: bool,
    },
    /// What a job makes of a file is in the cache (or nothing more can be
    /// made of it): nothing is left to do for it.
    Ready {
        /// The file.
        path: PathBuf,
        /// Which work.
        job: Job,
        /// What it found, for the queue's icons (none when it failed).
        facts: Option<Facts>,
    },
    /// A part of a song's preparation is done or begun, the rest still
    /// going on (the queue's icons light up one after the other, its
    /// captions and the preparation view follow it).
    Heard {
        /// The file.
        path: PathBuf,
        /// Which part.
        part: Heard,
    },
    /// Whether a file's lyrics are audited by hand, as its record was just
    /// read or written by the lyrics' worker (the queue's badge).
    Audited {
        /// The file.
        path: PathBuf,
        /// Audited.
        audited: bool,
    },
    /// A failure outside the engine (a config file that could not be
    /// written, a device that could not be opened).
    Failed(String),
    /// A library or a theme's tables changed on disk (a job of
    /// [`crate::store::library::LibraryStore`] done, or failed): them as
    /// read again there, taken in place of the state's, what is not on
    /// disk yet carried over.
    LibraryChanged(Box<crate::store::library::Reloaded>),
    /// The looks kept, after a job of their writer (`crate::store::looks::LookStore`)
    /// done, or failed: as read again there, the state's book read over
    /// them, what is not on disk yet carried over.
    LooksChanged(Box<crate::store::looks::LooksRead>),
    /// Something to tell from outside the core (a recording done).
    Info(String),
    /// The playback engine of this start (the app's count of engine
    /// starts) failed and is gone; the app starts another, with the queue.
    EngineGone(u64),
    /// Read-only background verification result for one queued song
    /// ([`crate::work::status::StatusVerifier`]).
    SongVerified(Box<crate::work::status::SongVerified>),
    /// Visual-only queue row tooltip payloads loaded off the UI thread
    /// ([`crate::work::status::DisplayPayloadLoader`]).
    DisplayPayload(Box<crate::work::status::DisplayPayload>),
    /// A reader found a kept piece of the song broken and removed it
    /// ([`crate::work::status::corrupt`]): its domain is checked and made
    /// again (once a run). The piece (none: its look strengths).
    PieceCorrupt(PathBuf, Option<crate::store::pieces::PieceId>),
    /// `stems::prune` evicted kept stems for these songs: clears `Rhythm`
    /// readiness and bumps `verify_gen` for matching queued paths.
    StemsEvicted(Vec<crate::store::song::SongKey>),
    /// Non-blocking background extra work completed (`cleared`) or gave up
    /// (`failed`) for `path` (U2: covers all 6 extras uniformly).
    ExtrasDone {
        /// The track's file path.
        path: PathBuf,
        /// Extras confirmed standing or freshly persisted on disk.
        cleared: crate::work::status::Extras,
        /// Extras that failed or could not run this session.
        failed: crate::work::status::Extras,
    },
}

/// What a folder walk is for: its files put in the queue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WalkPurpose {
    /// The folder's name, for the message.
    pub name: String,
    /// Where they go.
    pub how: Placing,
}

/// Where tracks chosen in the browser go (`enter`, `shift+enter`,
/// `alt+enter`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placing {
    /// After the queue.
    Append,
    /// After the queue, and the first of them plays now (the queue kept).
    AppendPlay,
    /// In place of the queue, playing.
    Replace,
}

/// Work for the app to carry out after an update.
#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    /// Send a command to the playback engine.
    Engine(Command),
    /// Tell the preview's players ([`crate::core::preview`]).
    Preview(crate::core::preview::Preview),
    /// List a folder (answered with [`Action::Listed`]).
    ListDir(PathBuf),
    /// List a folder's subfolders for the data folder's list, or the
    /// drives (`None`) (answered with [`Action::FoldersListed`]).
    ListFolders(Option<PathBuf>),
    /// Move the data folder into this folder (the settings save it once the
    /// move is written down).
    MoveData(PathBuf),
    /// Go on with a move of the data folder that stopped (a full disk).
    RetryMove,
    /// Read the details of exactly these files now (answered with
    /// [`Action::Details`] and [`Action::DetailsDropped`]).
    WantDetails(Vec<PathBuf>),
    /// Start a recursive search (answered with [`Action::SearchHits`] and
    /// [`Action::SearchDone`]); a running one is cancelled.
    Search {
        /// Matches results to the search.
        id: u64,
        /// Where to search.
        root: PathBuf,
        /// The text to search for.
        query: String,
    },
    /// Cancel the running search.
    CancelSearch,
    /// Check whether what was typed after `/` names an existing folder,
    /// file or drive, relative to `from` unless absolute (answered with
    /// [`Action::JumpTo`] if it does, else [`Action::JumpMissed`]).
    Jump {
        /// What was typed.
        text: String,
        /// The folder it was typed in.
        from: PathBuf,
    },
    /// Collect every playable file below a folder (answered with
    /// [`Action::Walked`]).
    Walk {
        /// The folder.
        root: PathBuf,
        /// What for.
        purpose: WalkPurpose,
    },
    /// Analyse the beats of exactly these files, in this order (answered
    /// with [`Action::Rhythm`]); what was asked for before and not started
    /// is dropped.
    WantRhythm(Vec<PathBuf>, super::RhythmRecipe),
    /// Look up the lyrics of exactly these files, in this order (answered
    /// with [`Action::Lyrics`]); what was asked for before and not started
    /// is dropped.
    WantLyrics(Vec<PathBuf>),
    /// The song's analysis is kept (or failed: [`Action::Ready`] of the
    /// rhythm's job): the shine's preparation waiting for it goes on
    /// (`crate::work::lyrics::LyricsWorker::analysed`).
    Analysed(PathBuf),
    /// Get the stories of exactly these songs made, in this order, from
    /// their lyrics as settled (told with [`Heard::Story`], working and
    /// ready as [`Job::Story`]); the songs no longer asked for are given
    /// up.
    WantStories {
        /// The songs, in order.
        songs: Vec<crate::core::StorySong>,
        /// Whether the first is the song held to play
        /// ([`crate::core::State::pending_play`]): a round under way that
        /// did not begin with it gives way to it.
        held: bool,
    },
    /// Verify or measure theme look strengths in the background for these
    /// prepared songs against `looks` (answered with [`Action::LookStrengths`]).
    WantLookStrengths(
        Vec<super::look_strengths::LookStrengthAsk>,
        Vec<jodel_looks::Look>,
    ),
    /// Keep a song's hand work (its lyrics confirmed by hand, its labels)
    /// as its record, or forget its edits (Revert: the song as detected).
    SaveLyricEdits(PathBuf, crate::work::lyrics::edits::EditsWrite),
    /// Read saved comparison takes and the record's labels for the editor.
    LyricVersions(PathBuf, u64),
    /// Read a song's timing as detected again, for Revert
    /// ([`crate::work::lyrics::detected`]), by the read's number.
    ReadDetected(PathBuf, u64),
    /// Retrieve acoustic evidence without timing or saving lyrics.
    InspectVoice(PathBuf, u64),
    /// Play a bounded stretch of the song (a word's, a label's) on the desk
    /// without moving the transport, its mix or its voice alone.
    Audition(PathBuf, crate::core::karaoke::edit::Audition),
    /// Give the mixer the voice's curve over the song's words, or end it
    /// ([`crate::core::voice_curve`]).
    VoiceCurve(crate::core::voice_curve::VoiceCurve),
    /// Get these files' analyses ready ahead, in this order, by the recipe
    /// (`None`: none), after what is wanted: those checked and found to owe
    /// it ([`crate::work::status::StatusVerifier`]); what was asked for
    /// before and not started is dropped.
    PrepareRhythm(Vec<PathBuf>, Option<super::RhythmRecipe>),
    /// Get these files' lyrics (and their extras) ready ahead, in this
    /// order: those checked and found to owe them.
    PrepareLyrics(Vec<PathBuf>),
    /// Priority-1 urgent verification requests (`Now` / `PendingPlay` / `Next`
    /// / `KaraokeEnter`), preempting P2 and P3.
    VerifyUrgent(Vec<crate::work::status::VerifyAsk>),
    /// Priority-2 visible queue row verification requests (latest-only).
    VerifyVisible(Vec<crate::work::status::VerifyAsk>),
    /// Priority-3 background full-queue verification pass.
    VerifyBackground(Vec<crate::work::status::VerifyAsk>),
    /// Visible queue rows needing lazy visual payloads (`outlines`,
    /// `lyrics.said`, `StoryTold`, cached `SCENE_PREVIEW`), paired with the
    /// exact payload bitmask needed for each row.
    WantDisplayPayloads(Vec<(PathBuf, crate::work::status::Payloads)>),
    /// A song's check, taken: into the queue status cache (the one thing
    /// written there: what is kept on disk, as checked).
    CacheVerified(Box<crate::work::status::SongVerified>),
    /// The story worker looks at this song's story again (a piece of it was
    /// found broken), whatever it made of it before.
    RetryStory(PathBuf),
    /// The stems of this song stopped as parts while it played: their file
    /// checked whole, off the app's thread (broken: removed and made again).
    CheckStems(PathBuf),
    /// Karaoke: use this microphone (input device): the next one (`i`) or
    /// one chosen from the list; kept in the settings.
    ChooseMic(crate::core::mics::MicPick),
    /// List the microphones (answered with [`Action::Mics`]).
    ListMics,
    /// Karaoke: record what the echo canceller works with, for tuning it.
    RecordEcho,
    /// Karaoke: play the sync's clicks and listen, or a press, or stop
    /// ([`crate::core::sync`]).
    Sync(crate::core::sync::SyncCommand),
    /// Set a strip of the mixer as the Mixer tab has it.
    Desk(crate::core::desk::DeskChange),
    /// Play what a tab asks the bench (the Synth tab's keyboard, an
    /// instrument heard on the Themes tab) on the effects input.
    Bench(Bench),
    /// Play what a tab asks (a jingle previewed on the Sequencer tab) on
    /// the effects input.
    Hear(crate::core::sequencer::preview::Hear),
    /// Do a change to a library or to a theme's tables
    /// ([`crate::store::library::LibraryJob`]): an instrument or a jingle
    /// kept as edited, set back as built, kept under a new name, renamed,
    /// deleted; a theme's instrument swapped or event mapped.
    Library(Box<crate::store::library::LibraryJob>),
    /// A look kept in the data folder, or one forgotten (the Shader tab's;
    /// answered with [`Action::LooksChanged`]).
    Look(crate::store::looks::LookJob),
    /// Read a queued song's story whole for the Story tab, only reading
    /// (answered with [`Action::StoryRead`]).
    ReadStory(PathBuf),
    /// Read a queued song's moods for the Story tab, its sections found on
    /// the analysis by this recipe, only reading (answered with
    /// [`Action::MoodsRead`]).
    ReadMoods(PathBuf, crate::core::RhythmRecipe),
    /// List the output devices (answered with [`Action::Devices`]).
    ListDevices,
    /// Play on this device from now on (`None`: the system default),
    /// carrying the queue and the position over.
    SwitchDevice(Option<String>),
    /// Read the clipboard's text (answered with [`Action::Paste`], or a
    /// message when it holds none).
    ReadClipboard,
    /// Keep a beat grid fixed by hand for a file (in the grid store).
    SaveGrid(PathBuf, super::grid::Grid),
    /// Forget a file's grid fixed by hand.
    ResetGrid(PathBuf),
    /// Write the settings to the config file.
    SaveConfig,
    /// Save these tracks as a playlist among the saved queues (answered
    /// with [`Action::QueueSaved`]).
    SaveQueue(Vec<PathBuf>),
    /// Read a playlist's tracks (answered with [`Action::PlaylistRead`]).
    ReadPlaylist {
        /// The playlist.
        path: PathBuf,
        /// Where its tracks go.
        how: Placing,
    },
    /// Leave.
    Quit,
}

/// What a tab asks the bench to play ([`Effect::Bench`],
/// [`crate::sfx::Sfx::bench`]): on slots of the synth's bank of the bench's
/// own ([`crate::sfx::bench::Audition`]), told the patches first.
#[derive(Clone, Debug, PartialEq)]
pub enum Bench {
    /// A key of the keyboard pressed: `note` on the instrument
    /// `instrument` (each of its layers), held by `held` (told again as it
    /// is edited).
    Down {
        /// The instrument, by its name.
        instrument: String,
        /// The note.
        note: f32,
        /// What holds it.
        held: crate::sfx::bench::Held,
    },
    /// Its key let go of: its note alone, whatever sound it was pressed
    /// on.
    Up {
        /// What held it.
        held: crate::sfx::bench::Held,
    },
    /// `note` on `what`, held a moment (a sound heard once).
    Tap {
        /// What is struck.
        what: Struck,
        /// The note.
        note: f32,
    },
    /// Two heard one after the other, to tell them apart (a theme's swap:
    /// the instrument, then what it is swapped for): `note` on `first`
    /// held a moment, then on `then` a moment later
    /// ([`crate::sfx::bench::Bench::compare`]), each in slots of its own.
    Compare {
        /// What is struck first.
        first: Struck,
        /// What is struck then.
        then: Struck,
        /// The note.
        note: f32,
    },
}

/// What the bench strikes a note on.
#[derive(Clone, Debug, PartialEq)]
pub enum Struck {
    /// An instrument by its name: its layers' patches as the book has them.
    Instrument(String),
    /// These patches, together (an instrument as a theme plays it).
    Patches(Vec<jodel_synth::Patch>),
}
