//! The Karaoke tab and Karaoke mode.
//!
//! The tab ([`Side::Karaoke`]) sets karaoke up: the voice stem's level, the
//! microphone (listened to, to hear the singer, never played: what plays
//! never changes for it), the singer's delay (its nudge, and a sync that
//! measures it: [`super::sync`], [`super::lag`]), and the button into the
//! mode. While the tab or
//! the mode shows, the voice plays at its level: the vocals lane's gain on
//! the desk, on top of its strip ([`super::stems::lanes_due`]), so what is
//! heard, metered and recorded on the tab is what the mode plays; leaving
//! the tab puts the lane back at 1. The mode ([`Screen::Karaoke`], fullscreen in the
//! window) is where karaoke happens:
//!
//! - no song is sung until it can be ([`not_singable`]): karaoke needs a
//!   GPU, and a song every job the queue gets it ready by done (Next on a
//!   song held while it is still being prepared waits for it:
//!   [`KaraokeState::start_when_ready`]) and lyrics to sing;
//! - entering it stops the song and holds it at its start (entering it
//!   with shift, [`Op::KaraokeEnterHere`], leaves the song where it is),
//!   and a song's end holds the next one there: only [`Op::KaraokeNext`]
//!   (Next's button on the stage, `enter`, `space`) plays a song, with a
//!   count-in of three seconds ([`Countdown`]) that ends as its first word
//!   is sung, drawn from what is heard: the song plays at once and the
//!   count comes in its intro, or, when it is sung from less than three
//!   seconds in, it starts that much later; a song paused in the mode goes
//!   on after a count-in of its own;
//! - a song heard to its end, the game on, shows how it went while the
//!   next is held, or after the last ([`result_shown`]): the first Next
//!   during its reveal completes it, the next starts the song;
//! - `p` held, the demo sings ([`super::singing::Demo`]): for showing the
//!   game off, never a best;
//! - `E` (or `home`) turns Edit Mode on, the song as it was, to fix its lyrics
//!   with the mouse while it is sung ([`edit`]);
//! - `esc` is the only way out: back to the tab (the voice still at its
//!   level), playback where it is (a count-in under way is called off).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use jodel_playback::{Command, PlayState};

use crate::core::keymap::{self, Context, Op};
use crate::core::sliders::Slider;
use crate::core::transition::Status;
use crate::core::{Effect, Screen, Side, State};
use crate::work::scenes::splats::Maker;

pub mod controls;
mod countdown;
pub mod edit;
mod lyrics;
pub mod pointer;
mod ready;
pub mod result;
pub mod scrub;
mod show;
pub use countdown::{
    countdown_for, counts_from, first_sung, resume_count, title_shown, Countdown, COUNT,
    COUNT_STEP, TITLE_FADE, TITLE_HOLD,
};
use countdown::{in_lead, note_heard};
pub use lyrics::{
    describe_answer, describe_found, lyrics_answered, lyrics_of, lyrics_settled, lyrics_wanted,
    BeforeRevert, Lands, ModelState, SongLyrics, TakeName, Written, HEARD_WARNING,
};
pub(crate) use lyrics::{lyrics_arrived, lyrics_written, want_lyrics};
pub use show::Show;

/// The songs after the one sung that Karaoke gets ready ahead: their
/// titles shown, their lyrics looked up.
pub const SONGS_AHEAD: usize = 2;
pub(crate) use ready::{check_due, start_when_ready};
pub use ready::{no_karaoke, not_singable, NotSingable, CHECK_TIMEOUT_MS, NO_STORY};
pub(crate) use result::ended;
pub use result::{clock_ms, result_motion, result_now, result_shown};

/// The queue index of the song the mode is about: the one held for Next,
/// else the one heard, else the queue's current one, else the one
/// selected in the queue. The one the tab and the mode show, entering the
/// mode holds, Next plays, and `N` and `P` go on from.
pub fn song_index(state: &State) -> Option<usize> {
    state
        .karaoke
        .held
        .or(state.playing.track.as_ref().map(|t| t.index))
        .or(state.queue.current)
        .or(Some(state.queue.cursor))
        .filter(|&i| i < state.queue.paths.len())
}

/// The path of the song the mode is about ([`song_index`]).
pub fn song_path(state: &State) -> Option<&Path> {
    let index = song_index(state)?;
    state.queue.paths.get(index).map(PathBuf::as_path)
}

/// The analysis (and waveform) of the song the mode is about, once in.
pub fn rhythm_of(state: &State) -> Option<&super::Rhythmed> {
    let path = state.queue.paths.get(song_index(state)?)?;
    match state.rhythm.get(path)? {
        super::Rhythm::Ready(r) => Some(r),
        _ => None,
    }
}

/// The tempo the workbenches play at with no song, beats a minute.
pub const TEMPO: f64 = 120.0;

/// The song's key as it is heard (shifted by the key setting), if its
/// analysis found one.
pub fn song_key(state: &State) -> Option<jodel_rhythm::key::Key> {
    let key = rhythm_of(state)?.analysis.key?;
    let tonic = (i32::from(key.tonic()) + i32::from(state.playing.key)).rem_euclid(12);
    Some(jodel_rhythm::key::Key::on(tonic as u8, key.minor()))
}

/// The song's tempo, else [`TEMPO`].
pub fn song_tempo(state: &State) -> f64 {
    rhythm_of(state)
        .and_then(|r| r.analysis.summary)
        .map(|s| s.bpm)
        .filter(|b| *b > 0.0)
        .unwrap_or(TEMPO)
}

/// The microphone, as the app opened it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MicShown {
    /// Its id, while it is open.
    pub id: Option<String>,
    /// Its name, while it is open.
    pub name: Option<String>,
    /// Why it could not be opened.
    pub error: Option<String>,
    /// Open for a while and nothing but exact zeros came in: muted, or
    /// (macOS) the player is not allowed to use the microphone. (What it
    /// hears is [`crate::core::State::mic`].)
    pub silent: bool,
}

/// Whether the microphone is wanted: while the tab or the mode shows, and
/// while the Mixer tab has its strip selected.
pub fn mic_wanted(state: &State) -> bool {
    state.showing(Side::Karaoke) || in_mode(state) || super::desk::listens(state)
}

/// Whose Gaussians the mode's backdrop draws its story scenes from: the
/// first maker's at first (SHARP's, the reference), each other maker's
/// chosen in turn with [Op::BackdropSource] to compare them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Backdrop(pub Maker);

impl Default for Backdrop {
    /// The first maker's Gaussians ([Maker::ALL]).
    fn default() -> Backdrop {
        Backdrop(Maker::ALL[0])
    }
}

impl Backdrop {
    /// The next in turn: each maker's Gaussians ([Maker::ALL]), then the
    /// first maker's again.
    pub fn next(self) -> Backdrop {
        self.0.next().map_or_else(Backdrop::default, Backdrop)
    }

    /// Whose Gaussians it draws.
    pub fn maker(self) -> Maker {
        self.0
    }

    /// How the corner of the screen names it.
    pub fn label(self) -> &'static str {
        self.0.label()
    }
}

/// How long the backdrop's name shows whole once it is chosen, then how
/// long it fades out, in milliseconds ([`backdrop_named`]).
pub const BACKDROP_NAMED_MS: (u64, u64) = (2_000, 500);

/// How much of the backdrop's name shows now (0 to 1, by the mode's clock,
/// [`result::clock_ms`]): whole for a while after it was chosen, then
/// fading out; none before it ever was.
pub fn backdrop_named(state: &State) -> f32 {
    let Some(at) = state.karaoke.backdrop_chosen else {
        return 0.0;
    };
    let (whole, fade) = BACKDROP_NAMED_MS;
    let since = result::clock_ms(state).saturating_sub(at);
    match since.checked_sub(whole) {
        None => 1.0,
        Some(fading) => 1.0 - (fading as f32 / fade as f32).min(1.0),
    }
}

/// The Karaoke tab's and mode's state.
#[derive(Clone, Debug, Default)]
pub struct KaraokeState {
    /// The speech model.
    pub model: ModelState,
    /// The microphone.
    pub mic: MicShown,
    /// The microphones' list, while it is open ([`super::mics`]).
    pub mic_list: Option<super::mics::MicList>,
    /// The lyrics known, by file.
    pub lyrics: HashMap<PathBuf, SongLyrics>,
    /// The number of Edit Mode's last background read or write asked: only
    /// the answer to the last one is taken.
    pub take_serial: u64,
    /// The files whose lyrics were last wanted, in order.
    pub lyrics_wanted: Vec<PathBuf>,
    /// What Edit Mode saved last of each song, while that write is in
    /// flight ([`edit`]): an answer for other words (edits since changed
    /// or undone) does not take the place of what the song shows; the
    /// answer for it lands it (the entry goes). A write that failed stays
    /// ([`Written::Failed`]), never let go of, and keeps the song's lyrics
    /// with it.
    pub written: HashMap<PathBuf, Written>,
    /// Edit Mode, while it is on ([`edit`]).
    pub edit: Option<Box<edit::EditMode>>,
    /// Edit Mode last turned on or off, and when: its fog and waveform
    /// slide in or out from then ([`edit::shown`]).
    pub edit_slide: Option<edit::Slide>,
    /// Edit Mode was on during the run of the game under way: it is not sung
    /// whole (no medal, no best). Set while Edit Mode is on, cleared only by
    /// a new run ([`new_run`]).
    pub run_edited: bool,
    /// The slider the arrow keys move on the tab.
    pub focus: Slider,
    /// The slider being dragged with the mouse.
    pub dragging: Option<Slider>,
    /// The track Next plays, when known (the one the engine holds).
    pub held: Option<usize>,
    /// The count-in under way.
    pub countdown: Option<Countdown>,
    /// Next pressed in the mode on this song (the queue's index) while it
    /// was still being prepared: it starts, with its count-in, as soon as
    /// it is ([`start_when_ready`]).
    pub start_when_ready: Option<usize>,
    /// A paused song goes on at this time ([`State::now_ms`]), after the
    /// count-in that shows until then.
    pub resume_at: Option<u64>,
    /// Whether a paused song goes on after a count-in ([`start`]), else at
    /// once. The one record of it: set as the engine pauses a song playing
    /// outside Edit Mode (the game's pause, or one on a tab), cleared as it
    /// plays again ([`play_state_told`]), as Edit Mode comes on ([`edit`]) and by any
    /// seek or scrub's hand-back ([`seeked`], [`scrub::handed_back`]); also
    /// by a stop (only ever set on a paused song).
    pub count_in_on_resume: bool,
    /// [`KaraokeState::count_in_on_resume`] as it was when the output
    /// device changed under a paused song, put back as the new engine says
    /// it paused ([`restarting_paused`]).
    pub count_in_kept: Option<bool>,
    /// Where the mode's controls are by the pointer ([`controls`]).
    pub controls: controls::Controls,
    /// When the pointer last moved over the mode, or the mode came
    /// ([`clock_ms`]): it hides a while after ([`pointer`]).
    pub pointer_moved: u64,
    /// Where the song playing has been heard from without a jump (the mode
    /// entered where it was, a seek, another song, a pause ended): a
    /// count-in shows only if it fits whole after it. The track, seconds.
    pub counts_from: Option<(usize, f64)>,
    /// Where the song was heard at the last tick, and when
    /// ([`State::now_ms`]): what a jump is told by.
    pub last_heard: Option<(usize, f64, u64)>,
    /// The singing of the song in the mode, scored.
    pub singing: super::singing::Singing,
    /// The demo key, held in the mode: a perfect singer heard in place of
    /// the microphone.
    pub demo: super::singing::Demo,
    /// The scrub keys held in the mode, and the engine's scrub heard
    /// ([`scrub`]).
    pub scrub: Option<scrub::Scrub>,
    /// How late the singer's voice comes, as the scoring takes it, and what
    /// is kept of it.
    pub lag: super::lag::Lag,
    /// The sync shown on the tab.
    pub sync: Option<super::sync::Session>,
    /// How the last song was sung, its reveal and when it was shown, until
    /// the next is started ([`result_shown`]).
    pub result: Option<Arc<result::Shown>>,
    /// How many results were shown (the last one's id).
    pub results: u64,
    /// The songs' loudness as the karaoke plays them, as measured when
    /// each was prepared and read in as it is sung: the course the game's
    /// sounds follow over each
    /// ([`crate::sfx::conductor::calibration::Course`]); while one is not
    /// here, the sounds are at the floor
    /// ([`crate::sfx::conductor::calibration::FLOOR`]).
    pub loudness: HashMap<PathBuf, Arc<crate::sfx::conductor::calibration::Course>>,
    /// How often preparation told the song sung's original singer's
    /// phrases (the shine's yardstick) kept this run
    /// ([`crate::core::Action::ShinePrepared`]; another song's told changes
    /// nothing): sung without them, it reads them in again as this changes
    /// (never measured as it is sung).
    pub shine_kept: u64,
    /// The best scores sung, by song (its key).
    pub bests: crate::store::scores::Bests,
    /// The songs started, by path, and their keys as the app found them
    /// (their bests are kept by them): one not here has no best kept.
    pub keys: HashMap<PathBuf, crate::store::song::SongKey>,
    /// Whether the best scores changed since they were last saved.
    pub bests_changed: bool,
    /// What the mode's backdrop draws its scenes from.
    pub backdrop: Backdrop,
    /// When the backdrop was last chosen ([`result::clock_ms`]): its name
    /// shows a while after ([`backdrop_named`]).
    pub backdrop_chosen: Option<u64>,
}

impl KaraokeState {
    /// How late the voice the game hears comes, in seconds: the
    /// microphone's delay in force ([`super::lag::Lag::late`]); none while
    /// the demo key is held, for the demo is the game's own singer, heard
    /// as the song is (its arrow takes up each note as the note reaches the
    /// playhead). What everything that holds the voice against the song
    /// goes by: the singing's clock ([`KaraokeState::sung_clock`]), the
    /// stage, the effects and the game's sounds.
    pub fn sung_late(&self) -> f64 {
        if self.demo.held() {
            0.0
        } else {
            self.lag.late
        }
    }

    /// The singing's own time at `heard` seconds into the song as heard:
    /// its frames of a moment come [`KaraokeState::sung_late`] after it
    /// ([`super::lag::sung_clock`]).
    pub fn sung_clock(&self, heard: f64) -> f64 {
        super::lag::sung_clock(heard, self.sung_late())
    }
}

/// A new run of the game: a song is set up to be sung from its start
/// (entering the mode, Next or Start playing a song from its start, a song
/// held for Next after another's end, previous or next in the mode).
/// Nothing of the run before is left: the singing's scoring (score,
/// streak and rung, the phrases' tiers, the moments, the bubbles burst and
/// the words rescued, the frames heard) starts over, its notes kept, and
/// with it the stage drops what it keeps of the run before (the glow, the
/// tiers' and rungs' effects held, the bursts, the meter, the badge, the
/// score's counter: [`crate::gui::stage::Stage`], by
/// [`super::singing::Singing::starts`]); the demo is let go of (no AUTO),
/// nothing it sang waits. The one place a run starts; the result of the
/// song before stays until Next.
pub(crate) fn new_run(state: &mut State) {
    state.karaoke.run_edited = false;
    state.karaoke.singing.restart();
    state.karaoke.demo.reset();
}

/// Whether the Karaoke tab is what keys act on.
pub fn on_tab(state: &State) -> bool {
    state.keys_on(Side::Karaoke)
}

/// Whether Karaoke mode is on.
pub fn in_mode(state: &State) -> bool {
    state.screen == Screen::Karaoke
}

/// Whether the mode's stage is drawn: in the mode, or on a tab.
pub fn stage_shown(state: &State) -> bool {
    in_mode(state) || stage_on_tab(state)
}

/// Whether a workbench tab draws the mode's stage in a widget of its own,
/// with no theme dressing it: the Shader tab's picture, or the Story tab's
/// viewer.
pub fn stage_on_tab(state: &State) -> bool {
    super::shader_tab::shows(state) || super::story_tab::viewer_shows(state)
}

/// Whether the song heard's story scenes are wanted behind the stage: in
/// the mode where it shows the story ([`Show::story`]), and on the Shader
/// tab wherever the song has them, the game on or off.
pub fn scenes_shown(state: &State) -> bool {
    (in_mode(state) && state.show().story) || super::shader_tab::shows(state)
}

/// Preparation told the original singer's phrases of the song at `path`
/// kept ([`crate::core::Action::ShinePrepared`]): the song sung, it reads
/// them in again ([`KaraokeState::shine_kept`]); any other, nothing.
pub(crate) fn shine_prepared(state: &mut State, path: &Path) {
    if state.karaoke.singing.song() == Some(path) {
        state.karaoke.shine_kept += 1;
    }
}

/// How long after the singer's last pitch heard it is still the pitch
/// sung, seconds.
const SUNG_HOLD: f64 = 0.1;

/// The pitch `singing` hears sung at `clock` (the singing's clock), a
/// MIDI note (0: none heard in the last [`SUNG_HOLD`]).
pub fn sung_pitch(singing: &super::singing::Singing, clock: f64) -> f32 {
    (singing.heard.iter().rev())
        .find(|h| h.t <= clock)
        .filter(|h| clock - h.t <= SUNG_HOLD)
        .map_or(0.0, |h| (h.cents / 100.0) as f32)
}

/// What only the singing knows ([`jodel_looks::drive::Origin::Live`]), set
/// over `signals` at `heard` seconds into the song, on the singing's clock
/// (the song's time less how late the voice comes: [`super::lag`]): the
/// pitch sung ([`sung_pitch`], as a share of
/// [`jodel_looks::drive::PITCHES`]), how many of the last two seconds'
/// notes hit, the game's tier and its streak's rung. The one place the
/// live drivers are fed, for the look and the effects alike.
pub fn live(state: &State, heard: f64, signals: &mut jodel_looks::Signals) {
    use jodel_looks::Driver;
    let singing = &state.karaoke.singing;
    let sung = state.karaoke.sung_clock(heard);
    let pitch = jodel_looks::drive::pitch(sung_pitch(singing, sung));
    signals.set(Driver::Pitch, pitch);
    let recent: Vec<bool> = (singing.heard.iter().rev())
        .skip_while(|h| h.t > sung)
        .take_while(|h| sung - h.t <= 2.0)
        .filter(|h| h.off.is_some())
        .map(|h| h.hit)
        .collect();
    let hits = recent.iter().filter(|&&h| h).count();
    signals.set(Driver::Accuracy, hits as f32 / recent.len().max(1) as f32);
    signals.set(Driver::Tier, singing.glow(state.show().scored));
    let top = crate::tiers::Tier::TOP.spec().streak.max(1);
    signals.set(
        Driver::Streak,
        (singing.tally.streak as f32 / top as f32).min(1.0),
    );
}

/// Whether the Karaoke tab or the mode shows (a palette over the tab
/// included): the voice then plays at its level.
pub fn shown(state: &State) -> bool {
    state.showing(Side::Karaoke) || in_mode(state)
}

/// Whether a song is being sung: in the mode, playing or counting in.
pub fn singing(state: &State) -> bool {
    in_mode(state) && !waiting(state)
}

/// Whether Karaoke mode holds the GPU's card ([`crate::work::stages::sing`]:
/// other songs' work stopped, the models let go): in the mode, but while a
/// song held for Next waits for its preparation ([`start_when_ready`]: that
/// work, and what was queued before it, runs then).
pub fn holds_the_card(state: &State) -> bool {
    in_mode(state) && state.karaoke.start_when_ready.is_none()
}

/// Whether nothing plays in the mode, so Next shows.
pub fn waiting(state: &State) -> bool {
    let k = &state.karaoke;
    let counting = k.countdown.is_some() || k.resume_at.is_some();
    // A song held at its start (stopping, or stopped) waits too.
    in_mode(state) && !counting && (state.playing.state != PlayState::Playing || k.held.is_some())
}

/// The song the mode waits to start from its start, while its cover shows
/// behind the stage: the one Start or Next plays while the mode waits for
/// it ([`waiting`]: entering the mode, a song held after another's end,
/// the result screen), and the one Next started until it is heard (the
/// engine still opening it). None while a song plays or counts in, and for
/// a song paused mid-song (Resume goes on with it, its story still shown).
pub fn awaited(state: &State) -> Option<usize> {
    let k = &state.karaoke;
    if !in_mode(state) {
        return None;
    }
    if let Some(countdown) = k.countdown {
        let heard = state.playing.track.as_ref().map(|t| t.index);
        return (heard != Some(countdown.index)).then_some(countdown.index);
    }
    let resumes = state.playing.state == PlayState::Paused && k.held.is_none();
    song_index(state).filter(|_| waiting(state) && !resumes)
}

/// Whether the seek bar does nothing now: in the mode, while a song is held
/// for Next or counting in (its silence before it, or a paused song's
/// count before it goes on).
pub fn seek_refused(state: &State) -> bool {
    in_mode(state)
        && (state.karaoke.held.is_some() || state.karaoke.resume_at.is_some() || in_lead(state))
}

/// Carries out `op` on the Karaoke tab (or the sync over it); `false` when
/// it is not the tab's.
pub(crate) fn apply(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    if super::sync::apply(state, op, fx) {
        return true;
    }
    match op {
        Op::KaraokeEnter | Op::Open | Op::Accept => enter(state, fx, false),
        Op::KaraokeEnterHere => enter(state, fx, true),
        Op::MicNext => fx.push(Effect::ChooseMic(super::mics::MicPick::Next)),
        Op::KaraokeRecordEcho => fx.push(Effect::RecordEcho),
        Op::KaraokeSync => super::sync::begin(state, fx),
        Op::KaraokeGame | Op::KaraokeNotes | Op::KaraokeKeep => game_setting(state, op, fx),
        Op::Up | Op::Down => focus_by(state, if op == Op::Up { -1 } else { 1 }),
        Op::SliderDown | Op::SliderUp | Op::SliderFineDown | Op::SliderFineUp => {
            slide_key(state, op, fx)
        }
        // Esc does nothing here: only tab and the tab buttons leave.
        Op::Back => {}
        _ => return false,
    }
    true
}

/// The row above (`by` −1) or below the slider the arrow keys move.
fn focus_by(state: &mut State, by: i32) {
    let all = Slider::ALL;
    let at = all
        .iter()
        .position(|&s| s == state.karaoke.focus)
        .unwrap_or(0) as i32;
    state.karaoke.focus = all[(at + by).clamp(0, all.len() as i32 - 1) as usize];
}

/// The game's settings: scoring on or off (`g`), the notes shown or not
/// (`p`), the singing kept or not; saved, and said.
fn game_setting(state: &mut State, op: Op, fx: &mut Vec<Effect>) {
    let config = &mut state.config;
    let said = match op {
        Op::KaraokeGame => {
            config.karaoke_game = !config.karaoke_game;
            if config.karaoke_game {
                "Game on: the singing is scored, each phrase shining".to_owned()
            } else {
                "Game off: just singing, nothing scored".to_owned()
            }
        }
        Op::KaraokeKeep => {
            config.karaoke_keep = !config.karaoke_keep;
            if config.karaoke_keep {
                "Your singing of each song is kept (recordings, beside the settings)".to_owned()
            } else {
                "Your singing is not kept".to_owned()
            }
        }
        _ => {
            config.karaoke_notes = !config.karaoke_notes;
            if config.karaoke_notes {
                "The song's notes show under the line".to_owned()
            } else {
                "The song's notes hidden".to_owned()
            }
        }
    };
    fx.push(Effect::SaveConfig);
    state.info(said);
}

/// Carries out `op` in the mode: Edit Mode's first (`E`, and its keys
/// while it is on), then Next, play and pause, the sliders, the next or
/// previous song (held at its start), scrubbing, and `esc`; quitting and the
/// device volume as anywhere (`false`); nothing else (no tabs, screens or
/// seeking).
pub(crate) fn apply_mode(state: &mut State, op: Op, fx: &mut Vec<Effect>) -> bool {
    // Edit Mode's own first ([`edit::apply`]).
    match edit::apply(state, op, fx) {
        edit::Routed::Taken => return true,
        edit::Routed::Global => return false,
        edit::Routed::Mode => {}
    }
    match op {
        Op::Back => leave(state, fx),
        Op::KaraokeNext | Op::Accept | Op::Open => start(state, fx),
        // Space pauses a song playing; anything else is Next (a song from
        // its start never without its count-in; a paused one goes on as
        // [`start`] says).
        Op::PlayPause => {
            if pausable(state) {
                fx.push(Effect::Engine(Command::Pause));
            } else if state.karaoke.resume_at.is_some() {
                // Space again during a resume's count-in: it stays paused.
                state.karaoke.resume_at = None;
            } else {
                start(state, fx);
            }
        }
        Op::Skip | Op::Previous => {
            let Some(current) = song_index(state) else {
                return true;
            };
            let index = if op == Op::Skip {
                current + 1
            } else {
                current.saturating_sub(1)
            };
            if index < state.queue.paths.len() {
                state.karaoke.countdown = None;
                state.karaoke.resume_at = None;
                state.karaoke.start_when_ready = None;
                state.karaoke.held = Some(index);
                state.queue.cursor = index;
                new_run(state);
                fx.push(Effect::Engine(Command::Stop));
            }
        }
        Op::Up | Op::Down => state.karaoke.focus = Slider::Voice,
        Op::SliderDown | Op::SliderUp | Op::SliderFineDown | Op::SliderFineUp => {
            slide_key(state, op, fx)
        }
        Op::MicNext => fx.push(Effect::ChooseMic(super::mics::MicPick::Next)),
        Op::KaraokeRecordEcho => fx.push(Effect::RecordEcho),
        Op::KaraokeDemo => state.karaoke.demo.hold(),
        Op::KaraokeScrub(by) => scrub::hold(state, by, fx),
        Op::BackdropSource => {
            state.karaoke.backdrop = state.karaoke.backdrop.next();
            state.karaoke.backdrop_chosen = Some(result::clock_ms(state));
        }
        Op::Quit | Op::VolumeUp | Op::VolumeDown => return false,
        _ => {}
    }
    true
}

/// Whether a song is heard in the mode that `space` pauses: playing, not
/// held for Next, not counting in (the silence before a song is no song
/// to pause; its intro, with the count-in to come, is).
pub fn pausable(state: &State) -> bool {
    let k = &state.karaoke;
    let leading = k.countdown.is_some() && in_lead(state);
    let counting = leading || k.resume_at.is_some();
    in_mode(state) && state.playing.state == PlayState::Playing && k.held.is_none() && !counting
}

/// Whether track `index` cannot be sung now ([`not_singable`]; with no
/// track, whether there is no karaoke at all: [`no_karaoke`]), said in
/// the status line.
fn refused(state: &mut State, index: Option<usize>) -> bool {
    let not = match index {
        Some(i) => not_singable(state, i),
        None => no_karaoke(state),
    };
    // Still being checked: waited on where it is started, never refused.
    let Some(not) = not.filter(|n| *n != NotSingable::Checking) else {
        return false;
    };
    let why = not.why();
    // No graphics card: no karaoke for any song.
    let (NotSingable::Preparing(_) | NotSingable::Nothing(_), Some(index)) = (&not, index) else {
        state.info(format!("No karaoke: {why}"));
        return true;
    };
    let title = super::shown_title(state, &state.queue.paths[index]);
    let next = if in_mode(state) {
        let key = keymap::hint(Context::KaraokeMode, Op::Skip);
        format!("; {key} for the next song")
    } else {
        String::new()
    };
    state.info(format!("No karaoke for {title}: {why}{next}"));
    true
}

/// Into the mode: fullscreen (the window), every stem with the voice at
/// its level, songs held at their ends. The song playing (or paused)
/// stops and is held at its start for Next, with its count-in; `here`:
/// it goes on where it is instead (nothing stopped, no count-in). A
/// transition armed is called off (one already mixing plays out: the
/// engine cuts no mix it is heard in). A result from before is gone. Not
/// for a song that cannot be sung now ([`not_singable`]: no graphics card,
/// the song still being prepared, nothing to sing): it says why instead.
pub(crate) fn enter(state: &mut State, fx: &mut Vec<Effect>, here: bool) {
    let song = song_index(state);
    if refused(state, song) {
        return;
    }
    state.screen = Screen::Karaoke;
    super::play_gate::cancel(state);
    state.karaoke.result = None;
    // The voice is the mode's only slider.
    state.karaoke.focus = Slider::Voice;
    state.karaoke.controls = controls::Controls::Hidden;
    // The pointer shows as the mode comes, and hides as if it moved now.
    state.karaoke.pointer_moved = clock_ms(state);
    state.karaoke.countdown = None;
    state.karaoke.resume_at = None;
    state.karaoke.start_when_ready = None;
    if state.transition.draft.status == Status::Armed {
        fx.push(Effect::Engine(Command::CancelTransition));
        state.transition.draft.status = Status::Draft;
        state.transition.draft.sent = None;
    }
    let stopped = state.playing.state == PlayState::Stopped;
    // Entered where the song is: a count-in shows only whole from here (a
    // first word under three seconds away gets none).
    if let (true, Some(index)) = (here, state.playing.track.as_ref().map(|t| t.index)) {
        state.karaoke.counts_from = Some((index, state.heard()));
        state.karaoke.last_heard = Some((index, state.heard(), state.now_ms));
    }
    if !here && !stopped {
        fx.push(Effect::Engine(Command::Stop));
    }
    // Where the song goes on, nothing is held (unless nothing plays).
    state.karaoke.held = if here && !stopped { None } else { song };
    new_run(state);
    super::play_gate::sync_hold(state, fx);
}

/// Out of the mode, back to the tab (the voice still at its level), songs
/// running into each other again. A song still in the silence before it
/// is called off (it stops); anything else plays on.
pub(crate) fn leave(state: &mut State, fx: &mut Vec<Effect>) {
    state.screen = Screen::Main;
    state.side = Side::Karaoke;
    state.karaoke.resume_at = None;
    state.karaoke.start_when_ready = None;
    if let Some(countdown) = state.karaoke.countdown.take() {
        let heard = state.playing.track.as_ref().map(|t| t.index);
        // Negative times: the silence before the track.
        if heard == Some(countdown.index) && state.heard() < 0.0 {
            state.karaoke.held = Some(countdown.index);
            fx.push(Effect::Engine(Command::Stop));
        }
    }
    state.karaoke.dragging = None;
    state.karaoke.demo.reset();
    state.karaoke.controls = controls::Controls::Hidden;
    super::play_gate::sync_hold(state, fx);
}

/// Next: the song the mode is about ([`song_index`]: the one held, else
/// the queue's current one) plays from its start after its count-in; a
/// paused song goes on after the same count-in where the game paused it
/// ([`KaraokeState::count_in_on_resume`]), else at once (paused in Edit
/// Mode, Edit Mode come on since, or a seek since). A song still being
/// prepared waits: it starts as soon as it is ([`start_when_ready`]).
fn start(state: &mut State, fx: &mut Vec<Effect>) {
    if state.karaoke.countdown.is_some() || state.karaoke.resume_at.is_some() {
        return;
    }
    // The first Next during the result's reveal completes it, no more.
    if result::skipped(state) {
        return;
    }
    state.karaoke.result = None;
    // A song held (being stopped as the mode began) counts as stopped.
    let held = state.karaoke.held.is_some();
    let song = song_index(state);
    match state.playing.state {
        PlayState::Playing if !held => {}
        // Nothing held: the song is the one paused, sung already: it goes
        // on whatever its preparation does now (its analysis or story
        // being made again is for its next time).
        PlayState::Paused if !held => {
            if state.karaoke.count_in_on_resume {
                state.karaoke.resume_at =
                    Some(state.now_ms + (COUNT as f64 * COUNT_STEP * 1000.0) as u64);
            } else {
                fx.push(Effect::Engine(Command::Resume));
            }
        }
        _ => {
            let Some(index) = song else {
                state.info("Nothing to sing: queue some songs first");
                return;
            };
            let title = || super::shown_title(state, &state.queue.paths[index]);
            let waits = match not_singable(state, index) {
                Some(NotSingable::Preparing(what)) => Some(format!(
                    "{} starts as soon as it is prepared (still to come: {what})",
                    title()
                )),
                Some(NotSingable::Checking) => Some(format!(
                    "{} starts as soon as its files are checked",
                    title()
                )),
                _ => None,
            };
            if let Some(said) = waits {
                state.info(said);
                state.karaoke.start_when_ready = Some(index);
                return;
            }
            if refused(state, Some(index)) {
                return;
            }
            new_run(state);
            super::play_gate::cancel(state);
            let countdown = countdown_for(state, index);
            state.karaoke.countdown = Some(countdown);
            state.karaoke.held = None;
            fx.push(Effect::Engine(Command::PlayIn {
                index,
                lead: countdown.lead(),
            }));
        }
    }
}

/// The engine holds track `index` at its start (the song before ended).
pub(crate) fn held(state: &mut State, index: usize) {
    state.karaoke.held = Some(index);
    state.karaoke.countdown = None;
    new_run(state);
}

/// Track `index` starts to be heard (Next's, one a mix ran into, one
/// played on the tab after the mode): the engine holds none now, the
/// result of the song before is gone, nothing the demo sang in it waits
/// for the microphone, and a count-in for it has started.
pub(crate) fn track_started(state: &mut State, index: usize) {
    state.karaoke.held = None;
    // Its count-in has started; another track's start (a mix ran on, a
    // file that failed went on to the next) ends a count-in.
    match state.karaoke.countdown.as_mut() {
        Some(countdown) if countdown.index == index => countdown.started = true,
        Some(_) => state.karaoke.countdown = None,
        None => {}
    }
    // Not a reset: the engine says a track started also where it goes on
    // mid-song (a switch of route), and the demo key held then stays held.
    state.karaoke.demo.forget_sang();
    result::track_started(state);
}

/// The engine says it is `new` now, `was` before: the one hook for its
/// play state.
///
/// - Paused or stopped (space, the stage's pause, a failure): a count-in
///   it started is given up, from the intro or the 3-2-1 alike, so the
///   stage shows Next or Resume. Only once its track started: the engine's
///   words come in the order of the commands, so a pause or stop told
///   before that is of what played before Next, and Next's count-in stays.
/// - Paused from playing outside Edit Mode (space or the controls' pause,
///   in the mode or on a tab, or a pause during a scrub): Resume is to
///   count in ([`start`]); in Edit Mode it goes on at once. A device
///   restart's own pause puts the mark back as it was before
///   ([`restarting_paused`]). The only place
///   [`KaraokeState::count_in_on_resume`] is set.
/// - Playing again (a resume, a new track) or stopped: nothing is left to
///   count in for (the mark is only ever on a paused song).
pub(crate) fn play_state_told(state: &mut State, was: PlayState, new: PlayState) {
    let k = &mut state.karaoke;
    let given_up = matches!(new, PlayState::Paused | PlayState::Stopped);
    if given_up && k.countdown.is_some_and(|c| c.started) {
        k.countdown = None;
    }
    match new {
        PlayState::Paused => {
            if let Some(kept) = k.count_in_kept.take() {
                k.count_in_on_resume = kept;
            } else if was == PlayState::Playing {
                k.count_in_on_resume = k.edit.is_none();
            }
        }
        PlayState::Playing => {
            k.count_in_on_resume = false;
            if was != new {
                if let Some(e) = k.edit.as_mut() {
                    e.inspector.view.follow();
                }
            }
        }
        PlayState::Stopped => {
            k.count_in_on_resume = false;
            k.count_in_kept = None;
        }
    }
}

/// The output device changes under a paused song: the new engine plays it,
/// seeks and pauses it again, and that pause is not the game's. The mark
/// ([`KaraokeState::count_in_on_resume`]) is kept as it is until the
/// engine says it paused ([`play_state_told`]).
pub(crate) fn restarting_paused(state: &mut State) {
    state.karaoke.count_in_kept = Some(state.karaoke.count_in_on_resume);
}

/// The engine went on from elsewhere in the song (a seek, from its word
/// of it; a scrub's hand-back, from [`scrub::handed_back`]): a paused song
/// then goes on at once, with no count-in.
pub(crate) fn seeked(state: &mut State) {
    state.karaoke.count_in_on_resume = false;
}

/// The engine failed and stopped (whatever track it was at: one a file
/// that failed went on to included): a count-in is given up and its song
/// held at its start, so Next shows on the stage again, whether its track
/// had started or never opened.
pub(crate) fn failed(state: &mut State) {
    if let Some(countdown) = state.karaoke.countdown.take() {
        state.karaoke.held = Some(countdown.index);
    }
}

/// The clock moved: a count-in heard to its end is over; a paused song's
/// goes on once its count-in is.
pub(crate) fn tick(state: &mut State, fx: &mut Vec<Effect>) {
    note_heard(state);
    if let Some(at) = state.karaoke.resume_at {
        if !in_mode(state) || state.playing.state != PlayState::Paused {
            state.karaoke.resume_at = None;
        } else if state.now_ms >= at {
            state.karaoke.resume_at = None;
            fx.push(Effect::Engine(Command::Resume));
        }
    }
    if let Some(countdown) = state.karaoke.countdown {
        // Heard past the count, once its track started (before, the
        // position is of what played before Next). Another track, a stop
        // or a failure is the engine's word ([`track_started`],
        // [`play_state_told`], [`failed`]).
        if countdown.started && countdown.over(state.playing.position) {
            state.karaoke.countdown = None;
        }
    }
}

/// The slider the arrow keys move, a step (`op`: down or up, coarse or
/// fine) of its own.
fn slide_key(state: &mut State, op: Op, fx: &mut Vec<Effect>) {
    let slider = state.karaoke.focus;
    let fine = matches!(op, Op::SliderFineDown | Op::SliderFineUp);
    let up = matches!(op, Op::SliderUp | Op::SliderFineUp);
    let value = slider.stepped(slider.value(state), up, fine);
    set(state, slider, value, fx);
}

/// Moves `slider` by `by` of its steps (the wheel over it: up while
/// positive); the arrow keys move it next.
pub(crate) fn step(state: &mut State, slider: Slider, by: i32, fx: &mut Vec<Effect>) {
    state.karaoke.focus = slider;
    let mut value = slider.value(state);
    for _ in 0..by.unsigned_abs() {
        value = slider.stepped(value, by > 0, false);
    }
    set(state, slider, value, fx);
}

/// Puts `slider` at a share of its range (a click or drag on it), at the
/// nearest of its finest steps ([`Slider::unit`]).
pub(crate) fn slide_to(state: &mut State, slider: Slider, share: f64, fx: &mut Vec<Effect>) {
    state.karaoke.focus = slider;
    let fine = f64::from(slider.unit());
    let span = f64::from(slider.most() - slider.least());
    let value = slider.least() + ((share.clamp(0.0, 1.0) * span / fine).round() * fine) as i32;
    set(state, slider, value, fx);
}

/// `slider` at `value`: the voice kept in the settings and heard at it at
/// once on the tab and in the mode (the vocals lane, after the action:
/// [`super::stems::follow`]);
/// the delay through its nudge, kept with the delays
/// ([`super::lag::set_nudge`]).
fn set(state: &mut State, slider: Slider, value: i32, fx: &mut Vec<Effect>) {
    if slider.value(state) == value {
        return;
    }
    match slider {
        Slider::Voice => state.config.karaoke_voice = value.clamp(0, 100) as u8,
        Slider::Delay => {
            let base = (state.karaoke.lag.base * 1000.0).round() as i32;
            return super::lag::set_nudge(state, value - base);
        }
        Slider::Key => return super::key::set(state, value, fx),
    }
    if !fx.contains(&Effect::SaveConfig) {
        fx.push(Effect::SaveConfig);
    }
}

#[cfg(test)]
mod tests;
