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
//! slow sideways sway on the song's clock, [`sway`], never more than
//! [`SWAY_MOST_DEGREES`] of yaw, the depth read blurred so a step of it
//! bends the picture gently, never tears it). The picture never shows its
//! edge. The beat pushes the camera in a little (more on a bar's first), a
//! kick drum thumps it, a cut lands with a punch ([`Pulse`]); a section
//! begun and the singer's glow lift it as light ([`Felt::lift`]), the far corners are shaded a little
//! ([`look::vignette`]), and the
//! theme grades it ([`crate::theme::Grade`]): the picture otherwise shown
//! as it is. A look draws over it where there is one (the theme's, the
//! Shader tab's).
//!
//! A scene whose Gaussians are made ([`crate::work::scenes::cloud`]) is
//! drawn from them by a real camera moving the same way instead
//! ([`super::splats`]); one without is drawn as the picture. In research
//! mode ([`crate::research`]) the scenes may be drawn from SHARP's
//! Gaussians instead, or as their pictures alone ([`Backdrop`], chosen in
//! the mode), each frame saying which ([`Source`]).
//!
//! [`Showing`] is the processor's side: when each scene shows, and each
//! frame's numbers ([`SceneLook`], the camera's maths here, the shader's in
//! [`look`]); [`gpu`] draws them.

pub mod cuts;
pub mod gpu;
pub mod look;

use std::sync::{Arc, Mutex};

use jodel_rhythm::Analysis;

use self::cuts::{cuts, showing, Shown};
use super::music::{Felt, Song};
use super::pulse::{Pulse, THUMP_MOST};
use crate::core::karaoke::Backdrop;
use crate::theme::Grade;
use crate::work::picture::Swatch;
use crate::work::scenes::cloud::Cloud;
use crate::work::scenes::clouds::Clouds;
use crate::work::scenes::splats::Maker;
use crate::work::scenes::{Ready, Story};

/// How much larger than the window the picture is at the least: room for
/// the pan at the fastest speed and the sway, so no edge ever shows.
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
/// The most the depth's sway may ever turn the camera, in degrees of yaw
/// either way. Swaying is the camera orbiting the picture's middle depth:
/// orbiting by an angle moves the farthest things by that angle against the
/// middle and the nearest by about as much the other way (the nearness is
/// a disparity, so the shift goes with it in a straight line,
/// [`look::shift`]). Every degree of it slides a person's edge over the
/// wall behind and so stretches what the picture never showed behind
/// them; ±2° keeps that to a sliver the blurred depth bends over.
pub const SWAY_MOST_DEGREES: f32 = 2.0;
/// The widest the scene pictures are taken to see across, in degrees: a
/// wide-normal lens, wider than most generated scenes. The wider, the
/// more a slide of the picture is turned, so this side is the safe one.
pub const PICTURE_FOV_DEGREES: f32 = 60.0;
/// How far the sway moves the farthest and the nearest points by their
/// depth at its ends, a share of the picture across: 3.33 %, the full ±2°
/// of [`SWAY_MOST_DEGREES`] at [`PICTURE_FOV_DEGREES`].
pub const PARALLAX: f32 = 0.0333;
/// How long one whole sway takes, there and back, in seconds: tens of
/// seconds, on the song's clock, never quick. At [`PARALLAX`] the fastest
/// a point moves by it is 2π × 3.33 % / 40 s, about a 190th of the
/// picture a second.
pub const SWAY_PERIOD: f32 = 40.0;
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
pub const DEPTH_BLUR: f32 = 0.07;

/// How long, in seconds of the song, a scene first drawn without its
/// Gaussians (after a start or a seek into it) still looks for them: it
/// changes over to them once they are read and on the GPU, within about a
/// second.
pub const LATE: f64 = 3.0;
/// How long before its cut the next scene is sent over to the GPU.
pub const PRELOAD: f64 = 3.0;
/// The tempo the camera moves at its own speed at, and the least and most
/// of that speed.
pub const TEMPO: (f32, f32, f32) = (110.0, 0.7, 1.3);
/// A tempo over this counts each beat twice: it is halved.
pub const DOUBLED: f32 = 140.0;

const _: () = assert!(DEPTH_BLUR > 2.0 * PARALLAX);
const _: () = assert!(PARALLAX * PICTURE_FOV_DEGREES <= SWAY_MOST_DEGREES);
const _: () = assert!(SWAY_PERIOD >= 20.0);

/// The sway's slide at `at` seconds into the song (the picture's shares,
/// across only: a yaw): one slow sine of [`SWAY_PERIOD`], never past
/// [`PARALLAX`]; going on through the cuts, so no scene starts it with a
/// jerk.
pub fn sway(at: f64) -> [f32; 2] {
    let turn = (at / f64::from(SWAY_PERIOD)).fract() as f32;
    [PARALLAX * (std::f32::consts::TAU * turn).sin(), 0.0]
}

/// How `scene` sits in a `window` of pixels: the share of its picture the
/// window sees at zoom 1 (filling it), and the level its nearness is read
/// at ([`DEPTH_BLUR`]).
pub fn fitted(scene: &Ready, window: (u32, u32)) -> ([f32; 2], f32) {
    let (w, h) = (window.0.max(1) as f32, window.1.max(1) as f32);
    let fill = look::fill((w, h), (scene.size.0 as f32, scene.size.1 as f32));
    let long = scene.shape_size.0.max(scene.shape_size.1).max(1) as f32;
    let levels = super::gpu::levels(scene.shape_size) as f32;
    let blur = (DEPTH_BLUR * long).log2().clamp(0.0, levels - 1.0);
    ([fill[0], fill[1]], blur)
}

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
    /// sway's slide (the picture's shares, [`sway`]).
    pub cam: [f32; 4],

    /// The theme's grade: its tint, how much of its colour a pixel keeps
    /// ([`Grade::uniform`]).
    pub tint: [f32; 4],
    /// The theme's grade: its contrast, how bright; the lift
    /// ([`Felt::lift`]); unused.
    pub curve: [f32; 4],
    /// Drawn from its Gaussians: the share of their texture the window
    /// shows; how far where they leave a hole shows magenta (0 to 1: the
    /// Story tab's look at them, else 0); unused.
    pub splat: [f32; 4],
}

/// The story's scenes in a frame: of which story, the one drawn and its
/// numbers as a picture, the next to have ready (none: none yet); the
/// scene drawn from its Gaussians where it is planned so, and the next
/// one's Gaussians, where read, to send over ahead.
#[derive(Clone, Debug)]
pub struct SceneFrame {
    /// The story.
    pub story: Arc<Story>,
    /// The scene drawn and its numbers drawn as its picture.
    pub drawn: (usize, SceneLook),
    /// The next scene, sent over ahead of its cut.
    pub next: Option<usize>,
    /// The scene drawn from its Gaussians ([`super::splats`]), where they
    /// are there; drawn as its picture where they are not on the GPU yet.
    pub splats: Option<SplatFrame>,
    /// The next scene's Gaussians, where read.
    pub next_cloud: Option<Arc<Cloud>>,
    /// What the scene is drawn from, as asked and as it came out.
    pub source: Source,
}

/// What a scene is drawn from: what was asked for ([`Backdrop`]), and why
/// it is drawn as its picture instead, where it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Source {
    /// What was asked for.
    pub asked: Backdrop,
    /// Why it falls back to its picture (none: it does not).
    pub fallback: Option<Fallback>,
    /// The zoom in its Gaussians need to cover the frame, where drawn from
    /// them (1: none).
    pub cover: Option<f32>,
}

/// Why a scene asked to be drawn from Gaussians is drawn as its picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fallback {
    /// They are still being read (a scene started or sought into).
    Reading,
    /// None are kept for it (none made yet).
    NoneMade,
    /// They were not read while it was looked for them.
    ReadLate,
    /// They do not cover the frame within the zoom allowed.
    NoCover,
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
/// scene its own way, [`TURN`]), drifting towards the subject; never
/// nearer the picture's edge than [`EDGE_ROOM`], the sway ([`sway`]) at
/// its fullest included.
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
    // Clear of the edge by the room and the sway at its fullest, at the
    // Ken Burns' zoom (the others' only show less: no jump as they come
    // and go).
    let reach = PARALLAX + EDGE_ROOM;
    let centre = [0, 1].map(|i| {
        let half = (extent[i] / (2.0 * base) + reach).min(0.5);
        let pan = PAN * speed * (e - 0.5) * way[i];
        (0.5 + (focus[i] - 0.5) * TOWARDS * e + pan).clamp(half, 1.0 - half)
    });
    Camera { zoom, base, centre }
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
    /// The scene showing's Gaussians and how they are drawn.
    planned: Mutex<Option<Planned>>,
}

/// The scene showing's Gaussians (none: none read yet) and how they
/// are drawn, the window seeing `extent` of the picture (none: as its
/// picture).
#[derive(Debug)]
struct Planned {
    index: usize,
    /// What it was asked to be drawn from.
    from: Backdrop,
    extent: [f32; 2],
    cloud: Option<Arc<Cloud>>,
    plan: Option<super::splats::Plan>,
    /// How its Gaussians were looked for, and how that ended.
    look: Look,
}

/// How the scene showing's Gaussians are looked for: those read by its
/// first frame, or later within a while.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Look {
    /// Still looked for until `until` (seconds into the song); `switched`:
    /// since the backdrop was changed over, ended at once where read as none.
    Until { until: f64, switched: bool },
    /// Read.
    Found,
    /// Read as none kept, or none read for the story at all.
    NoneKept,
    /// Not read while they were looked for.
    Late,
}

impl Look {
    /// The look `until` (`switched` or not) at `at`, its Gaussians `read`
    /// as they are now (none: not yet; `Some(None)`: none kept): the
    /// Gaussians found, and how it stands.
    fn at(
        read: Option<Option<Arc<Cloud>>>,
        at: f64,
        (until, switched): (f64, bool),
    ) -> (Option<Arc<Cloud>>, Look) {
        match read {
            _ if at >= until => (None, Look::ended(read)),
            Some(Some(cloud)) => (Some(cloud), Look::Found),
            Some(None) if switched => (None, Look::NoneKept),
            _ => (None, Look::Until { until, switched }),
        }
    }

    /// A look ended without its Gaussians, them `read` so far.
    fn ended(read: Option<Option<Arc<Cloud>>>) -> Look {
        match read {
            Some(None) => Look::NoneKept,
            _ => Look::Late,
        }
    }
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
            planned: Mutex::new(None),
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
    /// `grade`; the next sent over ahead within [`PRELOAD`] of its cut, its
    /// Gaussians asked for (read on the story's thread) within
    /// [`super::splats::CLOUD_AHEAD`]. Drawn from Flash3D's Gaussians
    /// ([`Showing::frame_from`]).
    pub fn frame(
        &self,
        at: f64,
        felt: &Felt,
        window: (u32, u32),
        grade: Grade,
    ) -> Option<SceneFrame> {
        self.frame_from(Backdrop::default(), at, felt, (window, grade))
    }

    /// The story's Gaussians made by `from`'s model (none: the picture, or
    /// none read for it).
    fn clouds(&self, from: Backdrop) -> Option<&Clouds> {
        self.story.clouds(from.maker()?)
    }

    /// [`Showing::frame`], its scenes drawn `from` the Gaussians asked for,
    /// or as their pictures. A change of it plans the scene showing again at
    /// once, its Gaussians looked for until it ends; those not asked for are
    /// let go.
    pub fn frame_from(
        &self,
        from: Backdrop,
        at: f64,
        felt: &Felt,
        (window, grade): ((u32, u32), Grade),
    ) -> Option<SceneFrame> {
        let index = showing(&self.shown, at)?;
        let next = (index + 1 < self.shown.len())
            .then_some(index + 1)
            .filter(|&n| self.shown[n].start - at <= PRELOAD);
        let shown = self.shown[index];
        let scene = &self.story.scenes[index];
        let u = ((at - shown.start) / (shown.end - shown.start).max(1e-3)) as f32;
        let (extent, blur) = fitted(scene, window);
        let pulse = Pulse::of(felt.beat, felt.tier, felt.flare);
        let cam = camera(
            (index, ease(u), (at - shown.start) as f32),
            (pulse.grow, pulse.thump, self.speed),
            (scene.focus, extent),
        );
        let [tint, curve] = grade.uniform();
        let slide = sway(at);
        let look = SceneLook {
            view: [extent[0], extent[1], cam.centre[0], cam.centre[1]],
            cam: [cam.zoom, blur, slide[0], slide[1]],
            tint,
            curve: [curve[0], curve[1], felt.lift(), 0.0],
            splat: [0.0; 4],
        };
        // Drawn from its Gaussians where they were read by its cut, or within
        // [`LATE`] of its first frame (the GPU draws them once all came
        // over): the picture under them read as they frame it, the window
        // showing their texture enlarged by the beat. The scene showing's
        // are asked for while it looks for them, else the next scene's.
        let (plan, looking, source) = self.plan((index, from), (extent, shown.end), at);
        let splats = plan.map(|plan| {
            let shot = super::splats::shot(&plan, &cam, (extent, window), at);
            SplatFrame {
                cloud: plan.cloud,
                camera: shot.camera,
                look: SceneLook {
                    cam: [shot.zoom, blur, 0.0, 0.0],
                    splat: [1.0 / shot.enlarge, 0.0, 0.0, 0.0],
                    ..look
                },
            }
        });
        let ahead = (index + 1 < self.shown.len())
            .then_some(index + 1)
            .filter(|&n| self.shown[n].start - at <= super::splats::CLOUD_AHEAD);
        // Those not asked for let go.
        for other in Maker::ALL.into_iter().filter(|&m| Some(m) != from.maker()) {
            if let Some(clouds) = self.story.clouds(other) {
                clouds.want(None);
            }
        }
        let clouds = self.clouds(from);
        if let Some(clouds) = clouds {
            clouds.want(if looking { Some(index) } else { ahead });
        }
        Some(SceneFrame {
            story: Arc::clone(&self.story),
            drawn: (index, look),
            next,
            splats,
            next_cloud: next.and_then(|n| clouds?.get(n)),
            source,
        })
    }

    /// How scene `index` is drawn from its Gaussians, the window seeing
    /// `extent` of the picture at zoom 1 (none: as its picture), and
    /// whether its Gaussians are still looked for: those read by its first
    /// frame, kept while it shows (planned again from them where the
    /// extent changes); where none were (a start or a seek into it), those
    /// read within [`LATE`] of it (`at`: seconds into the song); and what it
    /// is drawn from. Asked to be drawn `from` other Gaussians than it was
    /// (or as its picture), planned anew, those looked for until it ends
    /// (`end`): read over again, they take longer than [`LATE`].
    fn plan(
        &self,
        (index, from): (usize, Backdrop),
        (extent, end): ([f32; 2], f64),
        at: f64,
    ) -> (Option<super::splats::Plan>, bool, Source) {
        let clouds = self.clouds(from);
        let read = || clouds.and_then(|c| c.read_as(index));
        let mut planned = self.planned.lock().unwrap_or_else(|e| e.into_inner());
        let before = planned.take();
        let switched = before.as_ref().is_some_and(|p| p.index == index);
        let (cloud, look) = match before.filter(|p| p.index == index && p.from == from) {
            Some(p) => {
                let (late, look) = match p.look {
                    Look::Until { until, switched } => Look::at(read(), at, (until, switched)),
                    look => (None, look),
                };
                if late.is_none() && p.extent == extent && p.look == look {
                    let kept = planned.insert(p);
                    let looking = matches!(kept.look, Look::Until { .. });
                    return (kept.plan.clone(), looking, kept.source());
                }
                (late.or(p.cloud), look)
            }
            None if clouds.is_none() => (None, Look::NoneKept),
            None => match read() {
                Some(Some(cloud)) => (Some(cloud), Look::Found),
                // Changed over: looked for until the next scene's are read
                // ahead of its cut.
                _ if switched => {
                    let until = (end - super::splats::CLOUD_AHEAD).max(at);
                    (None, Look::Until { until, switched })
                }
                _ => (
                    None,
                    Look::Until {
                        until: at + LATE,
                        switched,
                    },
                ),
            },
        };
        let scene = &self.story.scenes[index];
        let plan = (cloud.as_ref())
            .zip(from.maker())
            .and_then(|(cloud, maker)| {
                let framing = (scene.focus, extent);
                super::splats::plan_within(cloud, (index, self.speed), framing, maker.cover_most())
            });
        let p = planned.insert(Planned {
            index,
            from,
            extent,
            cloud,
            plan,
            look,
        });
        let looking = matches!(p.look, Look::Until { .. });
        (p.plan.clone(), looking, p.source())
    }
}

impl Planned {
    /// What it is drawn from, and why as its picture where it is.
    fn source(&self) -> Source {
        let fallback = match (&self.plan, self.look) {
            _ if self.from == Backdrop::Picture => None,
            (Some(_), _) => None,
            (None, Look::Found) => Some(Fallback::NoCover),
            (None, Look::Until { .. }) => Some(Fallback::Reading),
            (None, Look::NoneKept) => Some(Fallback::NoneMade),
            (None, Look::Late) => Some(Fallback::ReadLate),
        };
        Source {
            asked: self.from,
            fallback,
            cover: self.plan.as_ref().map(|p| p.cover),
        }
    }
}

/// The scene drawn from its Gaussians: them, their camera, and the
/// scene's numbers as their shader reads them.
#[derive(Clone, Debug)]
pub struct SplatFrame {
    /// The Gaussians.
    pub cloud: Arc<Cloud>,
    /// Their camera.
    pub camera: super::splats::SplatCamera,
    /// The scene's numbers.
    pub look: SceneLook,
}

#[cfg(test)]
mod tests;
