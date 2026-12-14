//! Karaoke mode's stage, made frame by frame for the GPU
//! ([`gpu`]): the song's words as strings of dough through their notes
//! on a lane that runs by a playhead (by time: [`AHEAD`] seconds of the
//! song ahead of it, fewer through a passage too dense for that: the
//! song's [`LaneMap`]), their text riding on them, pushed where the singer
//! hit them ([`words`]); the shots rescuing a word missed ([`shots`]); the
//! singer as an arrow at the playhead, gliding to their pitch, its trail
//! behind it and sparks flying off it ([`sparks`]); the streak's
//! multiplier over the playhead; the line sung and the next at the bottom;
//! and the song's progress, its breaks apart, along the bottom edge;
//! "AUTO" in a corner while the demo sings ([`tag`]); in Edit Mode a fog over
//! the backdrop and the word selected ringed ([`edit`]). The tiers' effects
//! draw at their points of it ([`super::fx`]: the rainbow behind the
//! words, the bursts from the playhead, the light round the lane, the
//! screen passes over it all, a word slammed down over everything, the
//! screen shaken with it), as strong as the board eases them from the
//! singing and the music. Its text is in Karaoke mode's own faces
//! ([`Face`]), its colours its own ([`palette`]). Where it draws no lane (the notes
//! off, a song without notes), the lyrics are set in the middle instead
//! ([`lyrics`]); with the lane, only the lines that are no lyric (the
//! song's title as it starts, a note in a pause). Under it all the
//! count-in ([`count`]) and the score ([`score`]). While a song's result
//! shows, the stage is the result screen instead ([`result`]). The stage
//! is all of Karaoke mode the window draws over its backdrop, but the
//! controls' bar.
//!
//! What moves by itself (the arrow, the sparks, the multiplier's pop) is
//! stepped by the time between frames, so it moves the same at any frame
//! rate.

use std::collections::HashMap;
use std::sync::Arc;

use super::big_text::{Face, Faces, COVER_PAD};
use super::fx::{self, At};

mod arrow;
mod atlas;
pub mod axis;
mod badge;
mod band;
pub mod comet;
pub mod count;
pub mod crumbs;
pub mod edit;
mod effects;
pub mod gpu;
pub mod lane_map;
pub(crate) mod lines;
pub mod lyrics;
mod meter;
mod next;
pub mod palette;
mod result;
mod scene;
pub mod score;
mod shade;
pub mod shapes;
mod shots;
mod sparks;
mod tag;
mod words;
use self::arrow::Arrow;
use self::atlas::Atlas;
use self::gpu::{Instance, Shape, StageFrame};
use self::palette::{rgba, Rgb, ACTIVE, CORAL, GOLD, GOLD_TOP, WHITE};
use self::shade::Shade;
use self::shapes::made::{self, role};
pub use crate::core::karaoke::edit::inspect::Zoom;
pub use axis::{Axis, SongMap};
pub use band::{Cloth, PillBox};
pub use lane_map::LaneMap;
pub use lines::dress_line_sung;
pub use result::Tint;

use crate::core::State;
use crate::view::karaoke::KaraokePicture;

/// Where the playhead is, a share of the width from the left.
pub const HEAD: f32 = 0.28;
/// The seconds of song shown ahead of the playhead.
pub const AHEAD: f64 = 4.0;
/// The singer's bead's radius, a share of a pill's height.
pub const BEAD: f32 = 0.32;
/// How much bigger the singer's bead beats while on the note at most (a
/// share of its radius).
pub const BEAT: f32 = 0.08;
/// Karaoke mode's picture of `lines` (moving on from `before`, `moved` of
/// the way), with nothing else in it: for the stage's tests.
#[cfg(test)]
fn picture(
    lines: Vec<crate::view::karaoke::LyricLine>,
    before: Vec<crate::view::karaoke::LyricLine>,
    moved: f64,
) -> KaraokePicture {
    KaraokePicture {
        bar: 5.0 / 24.0,
        reach: 0.0,
        lines,
        count: None,
        cue: None,
        controls: None,
        next: None,
        before,
        moved,
        score: None,
        result: None,
    }
}

/// Window sizes the stage's pieces are checked at (also for examples): a
/// wide screen's, a laptop's, a small window's, a tiny one's and an
/// upright one's.
pub const SIZES: [(f32, f32); 6] = [
    (3024.0, 1964.0),
    (2560.0, 1440.0),
    (1920.0, 1080.0),
    (1280.0, 720.0),
    (800.0, 500.0),
    (700.0, 1100.0),
];
/// The lane's band: its top and bottom, shares of the height.
const BAND: (f32, f32) = (0.18, 0.56);
/// A pill's height, a share of the window's height.
const PILL: f32 = 0.052;
/// How far the lane's glass reaches over and under its band, a share of a
/// pill's height ([`Lane::glass`]).
const GLASS_OVER: f32 = 0.55;
/// The highest the lane's glass reaches, a share of the stage's height (a
/// pill no taller than its share of the height, [`PILL`]: one held to
/// its most is lower): what Edit Mode keeps its panels over.
pub const GLASS_TOP: f32 = BAND.0 - PILL * GLASS_OVER;
/// The lowest the lane's glass starts where Inspect moves it down, a share
/// of the height: its glass and its labels' band under it ([`edit::label_foot`]:
/// a pill no taller than its share of the height) end over the progress
/// bar's ring ([`meter::RING`]), and a little air: what Inspect's panels
/// keep their rows over.
pub const LOWEST_GLASS: f32 = PROGRESS
    - meter::RING
    - (BAND.1 - BAND.0)
    - PILL * (2.0 * GLASS_OVER + edit::LABEL_ROOM + edit::LABEL_AIR);
/// The air round the HUD's band ([`Lane::hud`]), a share of the height.
const AIR: f32 = 0.008;
/// The HUD's band at its tallest ([`Lane::hud`]), a share of the height.
const HUD: f32 = 0.0495;
/// The progress bar: its middle, a share of the height.
const PROGRESS: f32 = 0.935;
/// A gap between notes this long or longer is a break on the progress bar.
const BREAK: f64 = 4.0;
/// How soon after its last pitch the arrow fades, in seconds.
const ARROW_HOLD: f64 = 0.25;

/// Karaoke mode's stage between frames: what it keeps whatever is sung
/// (its text and what is on the GPU, its layout's measures, the result
/// screen's own), and what it keeps of the run of the game shown
/// ([`RunLooks`]), dropped whole when the singing's scoring starts over.
#[derive(Default)]
pub struct Stage {
    /// Its text, by face.
    faces: Faces,
    atlas: Atlas,
    /// Where the capitals' middle is in text of a face and size
    /// ([`Stage::cap_middle`]).
    caps: HashMap<(Face, u32), f32>,
    /// Where each glyph of a word's label starts, by its text and size
    /// ([`shapes::dough`]).
    edges: shapes::dough::EdgesKept,
    /// The widths the multiplier's badge is laid out by, measured at a
    /// size ([`badge`]).
    badge_laid: Option<badge::Widths>,
    /// Where the meter stands in the area it was last placed in
    /// ([`meter`]).
    meter_placed: Option<((f32, f32, f32, f32), meter::Spot)>,
    /// What the result screen keeps between frames ([`result::Kept`]).
    kept: result::Kept,
    /// What it keeps of the run shown.
    run: RunLooks,
    /// The pair of doughs the song shown takes, and what it was chosen
    /// by ([`Stage::pair`]).
    pair: Option<(PairKey, Arc<crate::dough::Pair>)>,
    /// A missed word's grey pair, and the theme it is in
    /// ([`words::missed`]).
    missed: Option<(&'static str, Arc<crate::dough::Pair>)>,
    /// The song's words laid out once, all of them ([`words::Layout`]).
    layout: words::Layout,
    /// The words as the last frame placed them, given back for their
    /// buffers ([`Stage::keep_words`]).
    placed: words::Words,
    /// The singing's start it shows ([`crate::core::singing::Singing::starts`]).
    starts: u64,
    /// How far the effects shake the screen this frame, all of them.
    shake: [f32; 2],
    /// What takes clicks as drawn last ([`Stage::targets`]).
    targets: Vec<([f32; 4], crate::core::keymap::Op)>,
    /// What the pointer can take in Edit Mode as drawn last ([`edit`]).
    edit: edit::Targets,
    /// The song's lane as the last frame laid it ([`Stage::song_map`]).
    song_map: Option<SongMap>,
}

/// What the stage keeps of a run of the game between frames: nothing of it
/// outlives the run (a new run, the notes made anew, a seek back far, the
/// song's end taken: the singing's scoring started over).
#[derive(Default)]
struct RunLooks {
    arrow: Arrow,
    /// The arrow's comet tail.
    comet: comet::Comet,
    /// The sparks off the arrow ([`sparks`]).
    sparks: sparks::Sparks,
    /// The streak: its shine, the words scored ([`super::streak`]).
    streak: super::streak::Streak,
    /// Where it is in the singing's moments.
    cursor: crate::core::singing::Cursor,
    /// The multiplier's badge ([`badge`]).
    badge: badge::Badge,
    /// The song's time at the frame before: what moves goes by the song.
    before: Option<f64>,
    /// The words scored bursting, handed to the GPU ([`super::particles`]).
    sprays: Vec<super::particles::Spray>,
    /// The shine's meter ([`meter`]).
    meter: meter::Meter,
    /// The effects' strengths and what they keep ([`fx::Board`]).
    board: fx::Board,
    /// The bursts that are light (the jackpots) showing.
    lights: Vec<super::particles::Spray>,
    /// The flights showing, each figure's layer decided.
    flights: fx::flight::Flights,
    /// The score's counter ([`score`]).
    odometer: score::Odometer,
    /// The bursts a step up throws from the bar under the word sung,
    /// while the lyrics are set without the lane ([`lyrics`]).
    ups: Vec<super::particles::Spray>,
    /// What each word was sung at, by its line and word ([`words::Mix`]).
    mixes: HashMap<(usize, usize), words::Mix>,
    /// How far down the lane was moved when the arrow, its tail and its
    /// sparks were last placed ([`Lane::down`]).
    down: f32,
}

/// What a song's pair of doughs is chosen by: its theme, the catalog its
/// dough was read in (by its revision), its picture (by its id) and its
/// own id.
type PairKey = (&'static str, u64, Option<u64>, Option<Box<str>>);

/// What the stage is made from, besides the picture.
pub struct Song<'a> {
    /// The singing, scored.
    pub singing: &'a crate::core::singing::Singing,
    /// The song's sung lines (those with words), as its notes are of.
    pub sung: Vec<&'a jodel_lyrics::Line>,
    /// Whether the game is on.
    pub game: bool,
    /// How long the song is, in seconds, where known.
    pub length: Option<f64>,
    /// How late the voice comes, in seconds: the singing's time is the song's less it
    /// (none while the demo sings: [`crate::core::karaoke::KaraokeState::sung_late`]).
    pub late: f64,
    /// Whether the demo key is held ([`crate::core::singing::Demo`]).
    pub demo: bool,
    /// The song as it is heard, once analysed (the effects' music).
    pub heard: Option<&'a super::backdrop::music::Song>,
    /// Every driver this frame, as the backdrop read them for the look
    /// ([`super::backdrop::BackdropFrame::signals`]): what the effects'
    /// mods move by.
    pub signals: jodel_looks::Signals,
    /// The game's theme ([`crate::theme`]).
    pub theme: &'static crate::theme::Theme,
    /// Its theme's dough, through its layers ([`crate::themes::dough`]).
    pub look: &'a crate::dough::Look,
    /// The revision of the catalog its dough was read in
    /// ([`crate::themes::catalog::Catalog::revision`]; 0: the built-in).
    pub revision: u64,
    /// Its picture (its cover), if it has one: what its pair of doughs is
    /// chosen by ([`crate::dough::Look::pair_for`]).
    pub picture: Option<&'a crate::work::art::Art>,
    /// Its own id (its file's path), if it has one: its pair where its
    /// picture says nothing. With neither, the default look's pair.
    pub id: Option<&'a str>,
    /// Whether its theme dresses the backdrop (the stage makes its things
    /// there in felt and clay: [`crate::theme::Theme::felt`]), as the
    /// backdrop's shader is drawn ([`super::backdrop::theme_shown`]).
    pub backdrop: bool,
    /// The story's scene's camera as the window shows it this frame, for
    /// what is placed in the scene (none: no scene is drawn from its
    /// Gaussians, or the loading screen covers it:
    /// [`super::backdrop::BackdropFrame::scene_camera`]). The lyrics, the
    /// lane and the rest stay on the window.
    pub scene: Option<super::backdrop::splats::view::SceneCamera>,
    /// The scene's depth at the window's points last asked for
    /// ([`super::stage_view::StageView::ask_depths`]), a frame or more late.
    pub depths: Option<&'a super::backdrop::splats::depth::Depths>,
    /// Karaoke mode's Edit Mode, while it shows ([`edit`]): its fog, the
    /// word selected, what the pointer can take.
    pub edit: Option<crate::core::karaoke::edit::EditShown>,
    /// While Inspect is open, where its panels end over the stage (pixels
    /// down; [`crate::gui::screens::karaoke::edit::inspect::Panels::reserved`]): the
    /// lane moved down to start under them ([`Lane::lowered`]), and the
    /// lyric lines not drawn; none while it is closed. The stage's one sign
    /// that Inspect is open.
    pub under: Option<f32>,
    /// While Inspect is open, the pill box's felt and its panels (pixels):
    /// each a piece of that felt the stage lays under the window's lanes
    /// ([`Stage::panels_felt`]); none while it is closed.
    pub felt: Option<(Cloth, [iced::Rectangle; 2])>,
}

impl<'a> Song<'a> {
    /// The song in Karaoke mode in `state`, `heard` as it is heard (once
    /// analysed), moved by `signals` (every driver this frame, as the
    /// backdrop read them), `picture` its cover (none: its pair by its id).
    pub fn of(
        state: &'a State,
        heard: Option<&'a super::backdrop::music::Song>,
        signals: jodel_looks::Signals,
        picture: Option<&'a crate::work::art::Art>,
    ) -> Song<'a> {
        let sung = crate::core::karaoke::song_index(state)
            .and_then(|i| crate::core::karaoke::lyrics_of(state, i))
            .and_then(|l| match l {
                crate::core::karaoke::SongLyrics::Found { shown, .. } => {
                    Some(shown.lines.iter().filter(|l| !l.words.is_empty()).collect())
                }
                _ => None,
            })
            .unwrap_or_default();
        let theme = state.theme();
        let id = crate::core::karaoke::song_index(state)
            .and_then(|i| state.queue.paths.get(i))
            .and_then(|p| p.to_str());
        Song {
            singing: &state.karaoke.singing,
            sung,
            game: state.show().scored,
            length: state
                .playing
                .track
                .as_ref()
                .and_then(|t| t.info.duration())
                .map(|d| d.as_secs_f64())
                .filter(|&d| d > 0.0),
            late: state.karaoke.sung_late(),
            demo: state.karaoke.demo.held(),
            heard,
            signals,
            theme,
            look: state.catalog.doughs.of(theme.name),
            revision: state.catalog.revision,
            picture,
            id,
            backdrop: super::backdrop::theme_shown(state),
            scene: None,
            depths: None,
            edit: crate::core::karaoke::edit::view(state),
            under: None,
            felt: None,
        }
    }

    /// The song of `singing` (its `sung` lines, `length` long) with the
    /// game on, the voice taken as it comes (no delay), no music heard (its
    /// drivers quiet) and the classic theme: for a stage made outside the
    /// player.
    pub fn new(
        singing: &'a crate::core::singing::Singing,
        sung: Vec<&'a jodel_lyrics::Line>,
        length: Option<f64>,
    ) -> Song<'a> {
        Song {
            singing,
            sung,
            game: true,
            length,
            late: 0.0,
            demo: false,
            heard: None,
            signals: jodel_looks::Signals::QUIET,
            theme: &crate::theme::CLASSIC,
            look: crate::themes::dough::built_in(crate::theme::CLASSIC.name),
            revision: 0,
            picture: None,
            id: None,
            backdrop: true,
            scene: None,
            depths: None,
            edit: None,
            under: None,
            felt: None,
        }
    }

    /// Inspect's zoom of the lane while Edit Mode is on, none off it
    /// ([`Song::edit`]): the one thing Edit Mode changes of the lane
    /// ([`Stage::song_lane`], [`Axis`]), and what says every part of the
    /// stage only Edit Mode has is drawn (its labels' band, its rail, its
    /// guides, what the pointer takes).
    pub fn editing(&self) -> Option<Zoom> {
        self.edit.as_ref().and_then(|e| e.zoom)
    }

    /// What its theme makes over the backdrop in felt and clay, where it
    /// dresses the backdrop.
    pub fn backdrop_felt(&self) -> Option<crate::theme::BackdropFelt> {
        self.theme.felt.filter(|_| self.backdrop)
    }
}

/// Whether the stage draws the song's lane for `state`: Karaoke mode, its
/// notes shown, the song in it with notes made; or a song's result shown
/// in it (no lane then: the result screen). Otherwise it sets all the
/// lyrics in the middle ([`lyrics`]).
pub fn wanted(state: &State) -> bool {
    if !crate::core::karaoke::in_mode(state) {
        return false;
    }
    if crate::core::karaoke::result_shown(state).is_some() {
        return true;
    }
    if !state.show().lane {
        return false;
    }
    let Some(index) = crate::core::karaoke::song_index(state) else {
        return false;
    };
    let singing = &state.karaoke.singing;
    state
        .queue
        .paths
        .get(index)
        .is_some_and(|p| singing.is_of(p) && singing.words() > 0)
}

/// The shapes of `out` from `from` on kept to `rect` (left, top, right,
/// bottom): their quads cut to it, a run of text's atlas texels with its
/// quad (a word's label's glyph's too); those left with nothing gone.
fn clip(out: &mut Vec<Instance>, from: usize, [l, t, r, b]: [f32; 4]) {
    let mut k = from;
    while k < out.len() {
        let i = &mut out[k];
        let q = i.quad;
        let cut = [q[0].max(l), q[1].max(t), q[2].min(r), q[3].min(b)];
        if cut[2] <= cut[0] || cut[3] <= cut[1] {
            out.remove(k);
            continue;
        }
        if i.is(Shape::Text) || i.is(Shape::DoughInk) {
            let along = |v: f32, (a, b): (f32, f32), (ua, ub): (f32, f32)| {
                ua + (v - a) / (b - a).max(1e-6) * (ub - ua)
            };
            let (across, down) = ((q[0], q[2]), (q[1], q[3]));
            let (u, v) = ((i.uv[0], i.uv[2]), (i.uv[1], i.uv[3]));
            i.uv = [
                along(cut[0], across, u),
                along(cut[1], down, v),
                along(cut[2], across, u),
                along(cut[3], down, v),
            ];
        }
        i.quad = cut;
        k += 1;
    }
}

/// The lane's geometry in a window: the playhead, where each moment of the
/// song lies on it ([`LaneMap`]), the band, a pill's height.
#[derive(Clone, Debug, PartialEq)]
pub struct Lane {
    /// The playhead, pixels across.
    pub head: f32,
    /// Where each moment lies on it: its speed through the song.
    pub map: LaneMap,
    /// The band's top and bottom.
    pub band: (f32, f32),
    /// A pill's height.
    pub pill: f32,
    /// The time at the playhead.
    pub now: f64,
    /// Which way the song runs across: 1 (later to the right, the
    /// playhead on the left) or -1 (a right-to-left song's: later to the
    /// left, the playhead mirrored to the right). Set once per song.
    pub dir: f32,
    /// The pixels of the lane that show behind the playhead.
    pub back: f32,
    /// The room the glass reaches further down under the band, for Edit
    /// Mode's labels ([`edit::label_band`]): the words' band as it is;
    /// none outside Edit Mode.
    pub foot: f32,
    /// How far it is moved down from where Karaoke mode lays it (while
    /// Inspect is open, under its panels: [`Lane::lowered`]); the words'
    /// pills laid where it is not, moved with it.
    pub down: f32,
}

impl Lane {
    /// For a window `(x, y, w, h)` at `now` seconds into the song, at the
    /// usual speed all through, left to right (a song's own:
    /// [`Stage::song_lane`]).
    pub fn new((x, y, w, h): (f32, f32, f32, f32), now: f64) -> Lane {
        let head = x + w * HEAD;
        Lane {
            head,
            map: LaneMap::steady((x + w * 0.975 - head) / AHEAD as f32),
            band: (y + h * BAND.0, y + h * BAND.1),
            pill: (h * PILL).clamp(16.0, 90.0),
            now,
            dir: 1.0,
            back: head,
            foot: 0.0,
            down: 0.0,
        }
    }

    /// It moved down far enough for its glass's top to be at `top` or
    /// under it (whole pixels; none where it is already): its size, its
    /// band's height, its pills and its map as they are.
    pub fn lowered(self, top: f32) -> Lane {
        let by = (top - self.glass_top()).max(0.0).ceil();
        Lane {
            band: (self.band.0 + by, self.band.1 + by),
            down: self.down + by,
            ..self
        }
    }

    /// Its glass's top.
    pub fn glass_top(&self) -> f32 {
        self.band.0 - self.pill * GLASS_OVER
    }

    /// It running right to left if `rtl` in the window `(x, _, w, _)`:
    /// its playhead mirrored about the window's middle, all else as it is.
    pub fn facing(self, rtl: bool, (x, _, w, _): (f32, f32, f32, f32)) -> Lane {
        if !rtl {
            return self;
        }
        Lane {
            head: 2.0 * x + w - self.head,
            dir: -1.0,
            ..self
        }
    }

    /// Where `t` seconds into the song is across.
    pub fn x(&self, t: f64) -> f32 {
        self.head + self.dir * self.map.span(self.now, t)
    }

    /// `px` on from `x` the way the song runs (back from it, for `px`
    /// less than none).
    pub fn on(&self, x: f32, px: f32) -> f32 {
        x + self.dir * px
    }

    /// How far behind the playhead `x` is, the way the song runs (pixels;
    /// ahead of it, less than none).
    pub fn behind_by(&self, x: f32) -> f32 {
        self.dir * (self.head - x)
    }

    /// The pixels the lane went by over the last `secs`.
    pub fn moved(&self, secs: f64) -> f32 {
        -self.map.ahead(self.now, -secs)
    }

    /// How long ago (seconds) the point now `px` behind the playhead was
    /// at it (less than none: how long until one `px` ahead is).
    pub fn took(&self, px: f32) -> f64 {
        self.map.took(self.now, px)
    }

    /// How fast the lane went by over the last `secs` (pixels a second;
    /// over none: now), what rides on it going by at that.
    pub fn speed(&self, secs: f64) -> f32 {
        self.map.mean(self.now, secs)
    }

    /// `sprays` (the frame's) riding the lane: each going across (its
    /// drift not none) at the lane's speed over its age at `clock` (the
    /// singing's time), so it has moved with the lane since it started.
    pub fn ride(&self, sprays: &mut [super::particles::Spray], clock: f64) {
        for s in sprays.iter_mut().filter(|s| s.drift != 0.0) {
            s.drift = self.drift(clock - f64::from(s.start));
        }
    }

    /// How fast what rides the lane goes across over the last `secs`, as
    /// a spray's drift (pixels a second, less than none going left):
    /// [`Lane::speed`] the way the song runs, back against it.
    pub fn drift(&self, secs: f64) -> f32 {
        -self.dir * self.speed(secs)
    }

    /// Where a note `height` high (-1 to 1) is down: its middle.
    pub fn y(&self, height: f32) -> f32 {
        let mid = (self.band.0 + self.band.1) / 2.0;
        let span = (self.band.1 - self.band.0) / 2.0 - self.pill / 2.0;
        mid - height.clamp(-1.0, 1.0) * span
    }

    /// The seconds of song behind the playhead that show.
    pub fn behind(&self) -> f64 {
        self.took(self.back).max(0.0)
    }

    /// The band over the lane the HUD keeps to in the window's `area` (the
    /// multiplier's badge, the meter and its verdict, the score's corner),
    /// its top and bottom: from a little under the stage's top, [`HUD`] of
    /// the height down, never past a little over the highest the marquee
    /// bulbs round the glass light ([`super::fx::marquee::lit_top`]), whether
    /// they show or not, so nothing moves as they come and go (the air
    /// left between it and their light is the marquee's). What is in it is
    /// made smaller where it is lower than that.
    pub fn hud(&self, area: (f32, f32, f32, f32)) -> (f32, f32) {
        let air = area.3 * AIR;
        let top = area.1 + air;
        let bulbs =
            super::fx::marquee::lit_top(self.glass(area).rect(), super::fx::far_corner(area));
        (top, (bulbs - air).min(top + area.3 * HUD).max(top))
    }

    /// The lane's glass in the window's `area` (round the band, a little
    /// more than a pill over; in Edit Mode, its labels' band too).
    pub fn glass(&self, (x, _, w, _): (f32, f32, f32, f32)) -> LaneBox {
        let bottom = self.band.1 + self.foot;
        let middle = (x + w * 0.5, (self.band.0 + bottom) / 2.0);
        let half_high = (bottom - self.band.0) / 2.0 + self.pill * GLASS_OVER;
        LaneBox {
            middle,
            half: (w * 0.4875, half_high),
        }
    }
}

/// The lane's glass: its middle and half its width and height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaneBox {
    /// Its middle.
    pub middle: (f32, f32),
    /// Half its width and height.
    pub half: (f32, f32),
}

impl LaneBox {
    /// Its left, top, right and bottom.
    pub fn rect(&self) -> [f32; 4] {
        let ((cx, cy), (hx, hy)) = (self.middle, self.half);
        [cx - hx, cy - hy, cx + hx, cy + hy]
    }
}

fn pill(
    c: (f32, f32),
    half: (f32, f32),
    body: [f32; 4],
    edge: [f32; 4],
    glow: f32,
    outline: f32,
    radius: f32,
) -> Instance {
    let m = glow + 1.0;
    let quad = [
        c.0 - half.0 - m,
        c.1 - half.1 - m,
        c.0 + half.0 + m,
        c.1 + half.1 + m,
    ];
    Instance::of(Shape::Pill, quad, [c.0, c.1, half.0, half.1])
        .colors(body, edge)
        .params([glow, outline, radius])
}

fn segment(
    a: (f32, f32),
    b: (f32, f32),
    thick: f32,
    core: [f32; 4],
    glow_color: [f32; 4],
    glow: f32,
) -> Instance {
    let m = thick + glow + 1.0;
    let quad = [
        a.0.min(b.0) - m,
        a.1.min(b.1) - m,
        a.0.max(b.0) + m,
        a.1.max(b.1) + m,
    ];
    Instance::of(Shape::Segment, quad, [a.0, a.1, b.0, b.1])
        .colors(core, glow_color)
        .params([thick, glow, 0.0])
}

fn disc(c: (f32, f32), r: f32, core: [f32; 4], glow_color: [f32; 4], glow: f32) -> Instance {
    let m = r + glow + 1.0;
    let quad = [c.0 - m, c.1 - m, c.0 + m, c.1 + m];
    Instance::of(Shape::Disc, quad, [c.0, c.1, r, glow]).colors(core, glow_color)
}

impl Stage {
    /// The width of `text` in `face` at `px`.
    fn measure(&mut self, face: Face, text: &str, px: f32) -> f32 {
        self.faces.get(face).measure(text, px)
    }

    /// A run of text: `text` in `face` at `px` (drawn at `scale` of that)
    /// with its line's top-left at `at`; left of `split` (pixels across)
    /// in `filled`, right of it in `rest`. What it put into `out`, if any.
    #[allow(clippy::too_many_arguments)]
    fn text<'o>(
        &mut self,
        out: &'o mut Vec<Instance>,
        face: Face,
        text: &str,
        (px, scale): (f32, f32),
        at: (f32, f32),
        split: f32,
        (rest, filled): ([f32; 4], [f32; 4]),
    ) -> Option<&'o mut Instance> {
        if text.trim().is_empty() {
            return None;
        }
        let placed = self.atlas.place(self.faces.get(face), text, px)?;
        let (u, v, w, h) = placed.rect;
        let scale = scale / placed.made;
        let pad = COVER_PAD as f32 * scale;
        let (x0, y0) = (at.0 - pad, at.1 - pad);
        let quad = [x0, y0, x0 + w as f32 * scale, y0 + h as f32 * scale];
        let texels = [u as f32, v as f32, (u + w) as f32, (v + h) as f32];
        let run = Instance::of(Shape::Text, quad, [0.0; 4]).colors(rest, filled);
        out.push(run.params([split, 0.0, 0.0]).uv(texels));
        out.last_mut()
    }

    /// [`Stage::text`] over the lyrics' dark outline ([`Shade::OUTLINE`],
    /// as opaque as its more opaque colour), so it reads over any cover
    /// and any look.
    #[allow(clippy::too_many_arguments)]
    fn outlined_text<'o>(
        &mut self,
        out: &'o mut Vec<Instance>,
        face: Face,
        text: &str,
        (px, scale): (f32, f32),
        at: (f32, f32),
        split: f32,
        (rest, filled): ([f32; 4], [f32; 4]),
    ) -> Option<&'o mut Instance> {
        let rim = (Shade::OUTLINE, rest[3].max(filled[3]));
        self.shade(out, (face, text), (px, scale), (at, f32::INFINITY), rim);
        self.text(out, face, text, (px, scale), at, split, (rest, filled))
    }

    /// How far down from the top of text in `face` made at `px` for the
    /// atlas ([`super::big_text::BigText::coverage`]) the middle of its capitals is, between
    /// their top and the baseline: kept by face and size.
    fn cap_middle(&mut self, face: Face, px: f32) -> f32 {
        let key = (face, (px * 4.0).round() as u32);
        if let Some(&m) = self.caps.get(&key) {
            return m;
        }
        let (w, h, coverage) = self.faces.get(face).coverage("H", px);
        let rows: Vec<usize> = (0..h)
            .filter(|&r| coverage[r * w..(r + 1) * w].iter().any(|&a| a > 64))
            .collect();
        let m = match (rows.first(), rows.last()) {
            (Some(&a), Some(&b)) => (a + b + 1) as f32 / 2.0,
            _ => COVER_PAD as f32 + px * 0.6,
        };
        self.caps.insert(key, m);
        m
    }

    /// The pair of doughs `song` takes ([`Song::look`]): by its picture,
    /// else by its id ([`crate::dough::Look::pair_for`]); with neither, the
    /// default look's. Chosen once while its theme, the catalog its dough
    /// was read in, its picture and its id stay the same.
    fn pair(&mut self, song: &Song) -> Arc<crate::dough::Pair> {
        let (art, id) = (song.picture.map(|a| a.id), song.id);
        let same = |(theme, revision, a, i): &PairKey| {
            *theme == song.theme.name
                && *revision == song.revision
                && *a == art
                && i.as_deref() == id
        };
        match &self.pair {
            Some((key, pair)) if same(key) => pair.clone(),
            _ => {
                let pair = match (song.picture, id) {
                    (None, None) => song.look.default_pair(),
                    (picture, id) => song
                        .look
                        .pair_for(picture.map(|a| &*a.image), id.unwrap_or("")),
                };
                let pair = Arc::new(pair.clone());
                let key = (song.theme.name, song.revision, art, id.map(Box::from));
                self.pair = Some((key, pair.clone()));
                pair
            }
        }
    }
    /// The stage for `picture` (all its lines, as the view made it) in the
    /// window's `area` (pixels), at `now` seconds into the song, `dt`
    /// seconds after the last frame.
    pub fn frame(
        &mut self,
        song: &Song,
        picture: &KaraokePicture,
        area: (f32, f32, f32, f32),
        now: f64,
        dt: f32,
    ) -> StageFrame {
        let dt = dt.clamp(0.0, 0.1);
        let clock = crate::core::lag::sung_clock(now, song.late);
        let before = self.run.before.replace(now);
        let song_dt = before.map_or(0.0, |b| (now - b).clamp(0.0, 0.1)) as f32;
        let mut out: Vec<Instance> = Vec::new();
        // At the song's own speed, everything on it going by at that.
        let lane = self.song_lane(song, area, now);
        // Moved with the lane (Inspect opening or closing): the arrow, its
        // tail and its sparks as far, so none streaks across.
        let by = lane.down - self.run.down;
        if by != 0.0 {
            self.run.arrow.lower(by);
            self.run.comet.lower(by);
            self.run.sparks.lower(by);
            self.run.down = lane.down;
        }
        let (x, _, w, _) = area;
        let singing = song.singing;
        let game = song.game;
        let p = lane.pill;
        let behind = lane.behind();

        // The lane: a band of the theme's felt (the words read on it over
        // any cover), its pitches' grooves, the playhead's peg across it.
        let lane_box = lane.glass(area);
        let unit = made::unit(area.3);
        Stage::lane_felt(&mut out, (&lane, &lane_box), &song.theme.ui, unit);
        // Inspect's panels, in the pill box's felt.
        Stage::panels_felt(&mut out, song.felt.as_ref(), &song.theme.ui);
        // The effects as strong as the singing and the music hold them;
        // those behind the words (the streak's rainbow bands).
        let since = singing.happenings_since(&mut self.run.cursor);
        let step = self.run.streak.step(singing, game, &since, clock);
        let music = fx::music::read(&fx::music::Heard {
            song: song.heard,
            singing,
            now,
            clock,
            signals: song.signals,
        });
        let effects = self.run.board.frame(song.theme, &step, &music, clock);
        self.shake = [0.0; 2];
        // Over everything, lettered before any other text of the frame: the
        // effects' big words and their light.
        // A word saved by the rescue shot slammed down as it bursts.
        let over_at = self.over_at(area, &lane);
        let lands = singing.rescues().map(|(_, r)| r.bursts() as f32);
        let saved = (game
            .then(|| fx::slam::saved::showing(lands, clock as f32))
            .flatten())
        .map(|at| {
            (
                at,
                before.map(|b| crate::core::lag::sung_clock(b, song.late) as f32),
            )
        });
        let (over, over_light) = self.over(&over_at, &effects, saved);
        let under = At::Under {
            head: (lane.head, lane_box.middle.1),
            lane: lane_box,
            area,
        };
        self.effects_at(&under, &effects, (&mut out, &mut Vec::new()));

        // The words, each a string of dough through its notes in the
        // song's pair, pushed as it is sung, cut where the lane's felt
        // ends; their bursts; the shots rescuing those missed.
        let words = self.lay_words(&lane);
        let inside = Stage::lane_inside(&lane, &lane_box);
        let pills = words.pills(&lane, inside, self.layout.of());
        let mut on_lane = self.lane_words(
            song,
            (&lane, &lane_box, (x, w)),
            &words,
            (clock, step.tier, unit),
        );
        out.append(&mut on_lane.instances);
        let mut sprays = Vec::new();
        // In Edit Mode, the words kept for the pointer, the one selected
        // ringed.
        self.edit_words(song, (&lane, &lane_box), &words, &mut out);
        // In Edit Mode, the labels in their band under the words.
        self.edit_labels(song, (&lane, &lane_box), unit, &mut out);
        let mut shots = shots::shots(song, &lane, &words, (clock, unit));
        out.append(&mut shots.out);
        sprays.append(&mut shots.sprays);
        let y_of = |h: &crate::core::singing::Heard| words.y_of(song, &lane, h);
        let recent: Vec<_> = singing
            .heard
            .iter()
            .rev()
            .take_while(|h| h.t >= clock - behind)
            .filter(|h| h.t <= clock)
            .collect();
        // The pitch heard last, where it is on the lane.
        let last_point = recent
            .iter()
            .find_map(|h| y_of(h).map(|y| ((lane.x(h.t), y), h.hit, h.t)));
        self.keep_words(words);

        // The singer: where they are now, a comet's tail of glow and
        // breaking clay behind them.
        let fresh = last_point.filter(|(_, _, t)| clock - t < ARROW_HOLD);
        self.run.arrow.step(fresh.map(|(p, _, _)| p.1), dt);
        let hitting = game && fresh.is_some_and(|f| f.1);
        let arrow_color = if hitting { GOLD } else { CORAL };
        let bead_color = if hitting {
            song.theme.ui.accent
        } else {
            iced::Color::from_rgb(CORAL[0], CORAL[1], CORAL[2])
        };
        let tip = (lane.on(lane.head, p * 0.42), self.run.arrow.y);
        let at = (self.run.arrow.shown > 0.0).then_some((now, self.run.arrow.y));
        self.run.comet.step(at, step.at_rung);
        let tail = comet::Look {
            color: bead_color,
            shown: self.run.arrow.shown,
            pill: p,
            unit,
        };
        self.run
            .comet
            .draw(&mut out, &mut on_lane.paths, &lane, &tail);

        // Stardust along the tail, and sparks off the arrow on the note: owed
        // by the time gone by.
        let off = (self.run.arrow.shown > 0.5).then_some((lane.head, self.run.arrow.y));
        self.run
            .sparks
            .fly(off, arrow_color, (p, lane.dir), hitting, song_dt);
        // A word scored (once): a burst where it hit; then the effects'
        // bursts from the playhead (each tier the streak went up, a rainbow
        // burst), the multiplier popping.
        let at = |end: f64| (lane.x(end).clamp(x, x + w), self.run.arrow.y);
        self.run
            .sprays
            .extend(step.word_spray(at, (p, clock, -lane.drift(0.0))));
        let playhead = At::Playhead {
            tip,
            pill: p,
            lane_speed: -lane.drift(0.0),
            word: step.word.map(at),
            area,
        };
        let mut bursts = std::mem::take(&mut self.run.sprays);
        self.effects_at(&playhead, &effects, (&mut Vec::new(), &mut bursts));
        self.run.sprays = bursts;
        self.run
            .sparks
            .step(song_dt, -lane.drift(f64::from(song_dt)));
        self.run.sparks.draw(&mut out);
        if self.run.arrow.shown > 0.0 {
            let a = self.run.arrow.shown;
            // A glowing bead of clay, beating gently while on the note.
            let beat = if hitting {
                1.0 + BEAT * (clock as f32 * 14.0).sin()
            } else {
                1.0
            };
            let r = p * BEAD * beat;
            let ui = &song.theme.ui;
            let bead = made::clay_at((lane.head, self.run.arrow.y), (r, r), bead_color, unit)
                .emit(if hitting { 0.75 } else { 0.45 })
                .glow(iced::Color { a: 0.9, ..ui.glow })
                .seed(role::SINGER);
            out.push(made::instance(&bead.piece().faded(a), unit));
            let arrow = At::Arrow {
                at: (lane.head, self.run.arrow.y),
                radius: p * 0.9,
            };
            self.effects_at(&arrow, &effects, (&mut out, &mut Vec::new()));
        }
        // The multiplier, over the playhead ([`badge`]): over everything.
        let mut top = Vec::new();
        if song.demo {
            self.demo_tag(&mut top, area);
        }
        let mut multiplier = Vec::new();
        self.draw_badge(
            &mut multiplier,
            (singing, game),
            (&lane, area),
            dt,
            &effects,
        );

        // The line sung and the next ([`lines`]), but while Inspect is open.
        if song.under.is_none() {
            self.lines(&mut out, picture, area, &effects);
        }

        // The shine: the meter, the tiers' looks, the song's progress.
        let mut frame = StageFrame {
            instances: out,
            top,
            clock: clock as f32,
            ..StageFrame::default()
        };
        let at = meter::Where {
            area,
            lane: lane.clone(),
            now,
            clock,
            gone: picture.controls.map_or(0.0, |fade| {
                crate::core::karaoke::controls::handover(fade).0 as f32
            }),
        };
        self.shine(
            &mut frame,
            (singing, game, song.length),
            &at,
            (&step, &effects),
        );
        frame.top.extend(over);
        frame.top.append(&mut multiplier);
        frame.lights.extend(over_light);
        // The screen passes over it all, clear of the lyric band and what
        // the singer reads.
        let at = self.screen_at(area, &lane);
        self.effects_at(&at, &effects, (&mut frame.screen, &mut Vec::new()));
        frame.lights.append(&mut shots.lights);
        frame.lights.append(&mut on_lane.light);
        // The bursts that are light, kept until they are over; the flights
        // laid behind the stage and in front of it, their glitter in the
        // light.
        self.run.lights.retain(|s| s.alive(clock));
        self.run.lights.append(&mut frame.light_sprays);
        self.run.sprays.retain(|s| s.alive(clock));
        sprays.extend_from_slice(&self.run.sprays);
        lane.ride(&mut sprays, clock);
        let (mut under_sprays, mut light_sprays) = (Vec::new(), self.run.lights.clone());
        let laid = (&mut under_sprays, &mut sprays, &mut light_sprays);
        self.run.flights.lay(clock, &pills, laid);
        StageFrame {
            uploads: std::mem::take(&mut self.atlas.uploads),
            paths: on_lane.paths,
            doughs: on_lane.doughs,
            sprays,
            light_sprays,
            under_sprays,
            music,
            looks: effects.looks(),
            theme: effects.theme,
            shake: self.shake,
            ..frame
        }
    }
}

/// The runs of text in `out`, not their outline's dark copies
/// ([`Stage::outlined_text`]).
#[cfg(test)]
fn runs(out: &[Instance]) -> Vec<Instance> {
    out.iter().filter(|i| !Shade::is_copy(i)).copied().collect()
}

/// How much of text at `x` is its rest (0: its filled side, 1: the rest),
/// its `split` kept within a little of its quad's `left` and `right`
/// first, over a seam a pixel and a half wide: the stage shader's
/// `text_rest` (an infinite split in the seam's maths would be NaN).
#[cfg(test)]
pub(crate) fn text_rest(split: f32, (left, right): (f32, f32), x: f32) -> f32 {
    let s = split.clamp(left - 2.0, right + 2.0);
    jodel_looks::math::smoothstep(s - 0.75, s + 0.75, x)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lane_puts_a_second_ahead_one_second_s_pixels_right_of_the_playhead() {
        let lane = Lane::new((0.0, 0.0, 1600.0, 900.0), 10.0);
        assert_eq!(lane.head, 1600.0 * HEAD);
        assert!((lane.x(11.0) - (lane.head + lane.map.base())).abs() < 1e-3);
        assert!((lane.x(10.0 + AHEAD) - 1600.0 * 0.975).abs() < 0.01);
        // Higher up the higher, the middle in the band's.
        assert!(lane.y(1.0) < lane.y(0.0) && lane.y(0.0) < lane.y(-1.0));
        assert_eq!(lane.y(0.0), (lane.band.0 + lane.band.1) / 2.0);
    }

    #[test]
    fn the_capitals_middle_is_inside_the_text() {
        let mut stage = Stage::default();
        let m = stage.cap_middle(Face::LINE, 40.0);
        // Below the top, above the baseline (the ascent, about 0.9 of it).
        assert!(
            m > COVER_PAD as f32 + 4.0 && m < COVER_PAD as f32 + 40.0,
            "{m}"
        );
    }
}
