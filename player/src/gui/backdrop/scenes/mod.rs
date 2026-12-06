//! Karaoke's backdrop: a song's story scenes ([`crate::work::scenes`]),
//! the scene of the moment filling the window, cut in on the song's bars
//! one after the other through the whole song ([`cuts`]: the first from
//! the song's start, each on till the next, the last on to the end).
//!
//! Each scene moves by a slow Ken Burns ([`camera`]): a push in or a pull
//! out (each scene its own, the same every time it shows) and a pan across
//! it (each scene its own way), eased, as fast as the song's tempo has it,
//! drifting a third of the way towards its subject; under it a little
//! parallax by its depth (each point moved by its nearness against one
//! slow slide across the scene, its heads held flat so each moves as one
//! piece, the depth read blurred so a step of it bends the picture gently,
//! never tears it). The picture never shows its edge. The beat pushes the
//! camera in a little (more on a bar's first), a kick drum thumps it, a cut
//! lands with a punch ([`Pulse`]); a section begun and the singer's glow
//! lift it as light ([`Felt::lift`]), the far corners are shaded a little
//! ([`look::vignette`]), and the
//! theme grades it ([`crate::theme::Grade`]): the picture otherwise shown
//! as it is. A look draws over it where there is one (the theme's, the
//! Shader tab's).
//!
//! [`Showing`] is the processor's side: when each scene shows, and each
//! frame's numbers ([`SceneLook`], the camera's maths here, the shader's in
//! [`look`]); [`gpu`] draws them.

pub mod cuts;
pub mod gpu;
pub mod look;

use std::sync::Arc;

use jodel_rhythm::Analysis;

use self::cuts::{cuts, showing, Shown};
use super::music::{Felt, Song};
use super::pulse::{Pulse, THUMP_MOST};
use crate::theme::Grade;
use crate::work::picture::Swatch;
use crate::work::scenes::Story;

/// How much larger than the window the picture is at the least: room for
/// the pan and the parallax at the fastest speed, so no edge ever shows.
pub const MARGIN: f32 = 1.12;
/// How much the camera pushes in (or pulls out) over a scene, at the
/// song's own speed ([`speed`]).
pub const PUSH: f32 = 0.07;
/// How far the camera pans across a scene, a share of the picture, at the
/// song's own speed (as far as the picture has room).
pub const PAN: f32 = 0.05;
/// How far the camera drifts towards the subject over a scene.
pub const TOWARDS: f32 = 0.35;
/// How much of the beat's push ([`Pulse::grow`]) the camera takes.
pub const KICK: f32 = 0.6;
/// A cut's punch: zoomed in by this, falling to a third over
/// [`PUNCH_FALL`] seconds.
pub const PUNCH: f32 = 0.02;
/// See [`PUNCH`].
pub const PUNCH_FALL: f32 = 0.25;
/// The most a point of the picture moves by its depth, a share of the
/// picture, at either end of a scene at the fastest speed: a little.
pub const PARALLAX: f32 = 0.012;
/// How much of a slide or a pan is up or down (the rest across): pictures
/// are wide.
pub const UPRIGHT: f32 = 0.5;
/// The turn from one scene's slide and pan to the next's (the golden
/// angle, in radians: every scene its own way), and the first scene's.
pub const TURN: (f32, f32) = (2.399_963, 0.7);
/// How far from the picture's edge the window keeps at the least, a share
/// of the picture (the filtering's half texel inside it).
pub const EDGE_ROOM: f32 = 0.004;
/// The share of the picture the nearness is read blurred over: a step of
/// depth spread wider than twice the parallax, so it bends, never folds.
pub const DEPTH_BLUR: f32 = 0.03;

/// How long before its cut the next scene is sent over to the GPU.
pub const PRELOAD: f64 = 3.0;
/// The tempo the camera moves at its own speed at, and the least and most
/// of that speed.
pub const TEMPO: (f32, f32, f32) = (110.0, 0.7, 1.3);
/// A tempo over this counts each beat twice: it is halved.
pub const DOUBLED: f32 = 140.0;

const _: () = assert!(DEPTH_BLUR > 2.0 * PARALLAX);

/// How fast the camera moves for a song at `bpm`: its tempo against
/// [`TEMPO`]'s (halved over [`DOUBLED`]), within its least and most.
pub fn speed(bpm: f32) -> f32 {
    let bpm = if bpm > DOUBLED { bpm / 2.0 } else { bpm };
    (bpm / TEMPO.0).clamp(TEMPO.1, TEMPO.2)
}

/// Smoothly from 0 to 1 as `u` goes so (a half cosine).
pub fn ease(u: f32) -> f32 {
    0.5 - 0.5 * (std::f32::consts::PI * u.clamp(0.0, 1.0)).cos()
}

/// A scene's numbers as its shader reads them (`scenes.wgsl`'s `Scene`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SceneLook {
    /// The window's extent in the picture at zoom 1 (its shares), the
    /// middle seen.
    pub view: [f32; 4],
    /// The zoom, the level the nearness is read at ([`DEPTH_BLUR`]), the
    /// slide (the picture's shares: the parallax at its fullest).
    pub cam: [f32; 4],

    /// The theme's grade: its tint, how much of its colour a pixel keeps
    /// ([`Grade::uniform`]).
    pub tint: [f32; 4],
    /// The theme's grade: its contrast, how bright; the lift
    /// ([`Felt::lift`]); unused.
    pub curve: [f32; 4],
}

/// The story's scenes in a frame: of which story, the one drawn and its
/// numbers, the next to have ready (none: none yet).
#[derive(Clone, Debug)]
pub struct SceneFrame {
    /// The story.
    pub story: Arc<Story>,
    /// The scene drawn and its numbers.
    pub drawn: (usize, SceneLook),
    /// The next scene, sent over ahead of its cut.
    pub next: Option<usize>,
}

impl SceneFrame {
    /// The picture's size of the scene drawn.
    pub fn picture(&self) -> (u32, u32) {
        self.story.scenes[self.drawn.0].size
    }

    /// The palette of the scene drawn, the largest share first.
    pub fn palette(&self) -> &[Swatch] {
        &self.story.scenes[self.drawn.0].palette
    }
}

/// Where the camera is in a scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// How much larger than the window the picture is.
    pub zoom: f32,
    /// The zoom of the Ken Burns alone (the beat's, the thump's and the
    /// cut's on top of it only ever show less).
    pub base: f32,
    /// The middle seen (the picture's shares).
    pub centre: [f32; 2],
    /// The slide (the picture's shares): what the parallax moves by.
    pub slide: [f32; 2],
}

/// Whether scene `index` pushes in (else it pulls out): the same every
/// time it shows, most scenes the other way from the one before.
pub fn inward(index: usize) -> bool {
    (index as u32).wrapping_mul(0x9E37_79B9) >> 31 == 0
}

/// Scene `index`'s camera, eased `e` of the way through it (0 to 1),
/// `since` seconds after its cut, the beat's push `kick` and the kick
/// drum's `thump` (held to [`THUMP_MOST`]), at `speed`, its subject at
/// `focus`, the window seeing `extent` of the picture at zoom 1: the Ken
/// Burns pushing in or pulling out ([`inward`]) and panning across (each
/// scene its own way, [`TURN`]), drifting towards the subject, the
/// parallax's slide one way across the scene; never nearer the picture's
/// edge than [`EDGE_ROOM`], the parallax at its fullest included.
pub fn camera(
    (index, e, since): (usize, f32, f32),
    (kick, thump, speed): (f32, f32, f32),
    (focus, extent): ([f32; 2], [f32; 2]),
) -> Camera {
    let push = PUSH * speed * if inward(index) { e } else { 1.0 - e };
    let base = MARGIN + push;
    let punch = PUNCH * (-(since.max(0.0) / PUNCH_FALL).min(40.0)).exp();
    let zoom = base + KICK * kick.max(0.0) + thump.clamp(0.0, THUMP_MOST) + punch;
    let angle = index as f32 * TURN.0 + TURN.1;
    let way = [angle.cos(), UPRIGHT * angle.sin()];
    // Clear of the edge by the room and the parallax at its fullest, at
    // the Ken Burns' zoom (the others' only show less: no jump as they
    // come and go).
    let reach = PARALLAX + EDGE_ROOM;
    let centre = [0, 1].map(|i| {
        let half = (extent[i] / (2.0 * base) + reach).min(0.5);
        let pan = PAN * speed * (e - 0.5) * way[i];
        (0.5 + (focus[i] - 0.5) * TOWARDS * e + pan).clamp(half, 1.0 - half)
    });
    let k = (2.0 * e - 1.0) * PARALLAX * speed / TEMPO.2;
    Camera {
        zoom,
        base,
        centre,
        slide: [way[1] / UPRIGHT * k, -UPRIGHT * way[0] * k],
    }
}

/// A song's story as the backdrop shows it: its scenes ready, when each
/// shows (cut on the song's bars) and how fast its camera moves; the
/// analysis it was cut on.
#[derive(Debug)]
pub struct Showing {
    /// The story.
    pub story: Arc<Story>,
    /// When each scene shows.
    pub shown: Vec<Shown>,
    /// The camera's speed ([`speed`]).
    pub speed: f32,
    /// The analysis it was cut on (none: not analysed yet).
    analysis: Option<Arc<Analysis>>,
}

impl Showing {
    /// `story` cut on the bars of the `song` heard (none: not analysed yet,
    /// its spans as they are).
    pub fn new(story: Arc<Story>, song: Option<&Song>) -> Showing {
        let spans: Vec<(f64, f64)> = story.scenes.iter().map(|s| s.span).collect();
        let (bars, bpm) = song.map_or((Vec::new(), TEMPO.0), |s| {
            let a = s.analysis();
            let bars: Vec<f64> = (a.downbeats.iter())
                .filter_map(|&i| a.beats.get(i).copied())
                .collect();
            let middle = spans
                .first()
                .zip(spans.last())
                .map_or(0.0, |(f, l)| (f.0 + l.1) / 2.0);
            (bars, a.bpm_at(middle).map_or(TEMPO.0, |b| b as f32))
        });
        Showing {
            shown: cuts(&spans, &bars),
            speed: speed(bpm),
            analysis: song.map(Song::shared_analysis),
            story,
        }
    }

    /// Whether it is `story` cut on `song`'s analysis.
    pub fn is_of(&self, story: &Arc<Story>, song: Option<&Song>) -> bool {
        let analysis = song.map(Song::shared_analysis);
        Arc::ptr_eq(&self.story, story)
            && match (&self.analysis, &analysis) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (a, b) => a.is_none() && b.is_none(),
            }
    }

    /// The scene at `at` seconds into the song (none: the story has no
    /// scene), with the music `felt`, in a `window` of pixels, the theme's
    /// `grade`; the next sent over ahead within [`PRELOAD`] of its cut.
    pub fn frame(
        &self,
        at: f64,
        felt: &Felt,
        window: (u32, u32),
        grade: Grade,
    ) -> Option<SceneFrame> {
        let index = showing(&self.shown, at)?;
        let next = (index + 1 < self.shown.len())
            .then_some(index + 1)
            .filter(|&n| self.shown[n].start - at <= PRELOAD);
        let shown = self.shown[index];
        let scene = &self.story.scenes[index];
        let u = ((at - shown.start) / (shown.end - shown.start).max(1e-3)) as f32;
        let (w, h) = (window.0.max(1) as f32, window.1.max(1) as f32);
        let picture = (scene.size.0 as f32, scene.size.1 as f32);
        let fill = look::fill((w, h), picture);
        let extent = [fill[0], fill[1]];
        let pulse = Pulse::of(felt.beat, felt.tier, felt.flare);
        let cam = camera(
            (index, ease(u), (at - shown.start) as f32),
            (pulse.grow, pulse.thump, self.speed),
            (scene.focus, extent),
        );
        let long = scene.shape_size.0.max(scene.shape_size.1).max(1) as f32;
        let levels = super::gpu::levels(scene.shape_size) as f32;
        let blur = (DEPTH_BLUR * long).log2().clamp(0.0, levels - 1.0);
        let [tint, curve] = grade.uniform();
        let look = SceneLook {
            view: [extent[0], extent[1], cam.centre[0], cam.centre[1]],
            cam: [cam.zoom, blur, cam.slide[0], cam.slide[1]],
            tint,
            curve: [curve[0], curve[1], felt.lift(), 0.0],
        };
        Some(SceneFrame {
            story: Arc::clone(&self.story),
            drawn: (index, look),
            next,
        })
    }
}

#[cfg(test)]
mod tests;
