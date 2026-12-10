//! Karaoke's backdrop: a song's story scenes ([`crate::work::scenes`]),
//! the scene of the moment filling the window, cut in on the song's bars
//! one after the other through the whole song ([`cuts`]: the first from
//! the song's start, each on till the next, the last on to the end).
//!
//! Each scene is drawn from its Gaussians ([`crate::work::scenes::cloud`],
//! [`super::splats`]: a maker's, chosen in the mode, [`Backdrop`]) by a real
//! camera making one slow move through it, a 3D Ken Burns ([`camera`]): a
//! push in or a pull out (each scene its own, the same every time it
//! shows), its look going from one of its subjects to the next (where it
//! has one, a pan its own way, drifting a third of the way towards it)
//! while the camera turns a little about their depth, so the near slides
//! against the far ([`super::splats`]: never more than [`ARC_DEGREES`]
//! over a scene). The move goes one way all through the scene, as fast as
//! the song's tempo has it, breathing with the beat in glides of two bars
//! ([`super::glide`], [`progress`]). Where a scene's limits are measured
//! (how far its camera may move each way before its Gaussians look bad:
//! [`crate::work::scenes::limits`]), the move is held within them and the
//! scene framed as the Story tab's drag view frames it; where they leave a
//! hole, the picture shows blurred and far away ([`super::skybox`]).
//! Without limits, the window never sees past the Gaussians (zoomed in as
//! far as that takes). The beat pushes the camera in a little (more on a bar's first), a
//! kick drum thumps it, each moving it in so the near grows more than the
//! far ([`Camera::beat`]), and a cut lands with a punch ([`Pulse`]); a
//! section begun and the singer's glow lift it as light ([`Felt::lift`]), the far
//! corners are shaded a little ([`look::vignette`]), and the theme grades it
//! ([`crate::theme::Grade`]): the scene otherwise shown as it is. A look
//! draws over it where there is one (the theme's, the Shader tab's).
//!
//! A scene whose Gaussians are not there yet (being read, or none made)
//! is not drawn: each frame says what it waits for ([`Wait`]), and the
//! backdrop shows its loading screen meanwhile ([`super::loading`]).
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
use super::pulse::{Pulse, GROW_MOST, THUMP_MOST};
use crate::core::karaoke::Backdrop;
use crate::theme::Grade;
use crate::work::picture::Swatch;
use crate::work::scenes::cloud::Cloud;
use crate::work::scenes::clouds::Clouds;
use crate::work::scenes::splats::Maker;
use crate::work::scenes::{Ready, Story};

/// How much larger than the window the picture is at the least: room for
/// the pan at the fastest speed, so no edge ever shows.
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
/// The most the beat moves the camera in, its push and the kick drum's
/// thump together ([`Camera::beat`]).
pub const BEAT_MOST: f32 = KICK * GROW_MOST + THUMP_MOST;
/// A cut's punch: zoomed in by this, falling to a third over
/// [`PUNCH_FALL`] seconds.
pub const PUNCH: f32 = 0.02;
/// See [`PUNCH`].
pub const PUNCH_FALL: f32 = 0.25;
/// The most the camera turns over a scene, degrees end to end (half
/// either side of the picture's own camera): the camera turning about its
/// subjects' depth, the farthest things moving against them and the
/// nearest the other way, a far sky about a fifth of the window's width
/// over the move. Every degree of it slides a person's edge over the wall
/// behind and so shows what the picture never showed behind them; five
/// either side keep that narrow (a soft smear at the move's ends).
pub const ARC_DEGREES: f32 = 10.0;
/// How much of a pan is up or down (the rest across): pictures are wide.
pub const UPRIGHT: f32 = 0.5;
/// How much of the way from one subject to the next the look goes, as far
/// as the frame has room.
pub const LOOK_BETWEEN: f32 = 0.6;
/// How far past either end of its move a scene's camera goes at the most,
/// seconds at its pace: a glide's breath leading or lagging at a cut, the
/// last scene coming to rest after its end.
pub const OVERRUN: f32 = 1.5;
/// The turn from one scene's pan to the next's (the golden angle, in
/// radians: every scene its own way), and the first scene's.
pub const TURN: (f32, f32) = (2.399_963, 0.7);
/// How far from the picture's edge the window keeps at the least, a share
/// of the picture (the filtering's half texel inside it).
pub const EDGE_ROOM: f32 = 0.004;
/// How long before its cut the next scene is sent over to the GPU.
pub const PRELOAD: f64 = 3.0;
/// The tempo the camera moves at its own speed at, and the least and most
/// of that speed.
pub const TEMPO: (f32, f32, f32) = (110.0, 0.7, 1.3);
/// A tempo over this counts each beat twice: it is halved.
pub const DOUBLED: f32 = 140.0;

const _: () = assert!(OVERRUN >= super::glide::LEAD_MOST);

/// How far a scene shown `long` seconds goes past either end of its move
/// at the most, a share of the move ([`OVERRUN`]; never more than half).
pub fn overrun(long: f64) -> f32 {
    (OVERRUN / long.max(1e-3) as f32).min(0.5)
}

/// How far through its move a scene shown over `span` (its cut and end,
/// seconds) is with its move at the song's time `t`
/// ([`super::glide::Pace::time`]): 0 at its cut, 1 at its end, going on
/// at the same pace either side of them, eased to rest within
/// [`overrun`] of them (the last scene after its end).
pub fn progress((start, end): (f64, f64), t: f64) -> f32 {
    let long = (end - start).max(1e-3);
    let room = overrun(long);
    let e = ((t - start) / long) as f32;
    if e > 1.0 {
        1.0 + room * ((e - 1.0) / room).tanh()
    } else if e < 0.0 {
        -room * (-e / room).tanh()
    } else {
        e
    }
}

/// How `scene` sits in a `window` of pixels: the share of its picture the
/// window sees at zoom 1 (filling it).
pub fn fitted(scene: &Ready, window: (u32, u32)) -> [f32; 2] {
    let (w, h) = (window.0.max(1) as f32, window.1.max(1) as f32);
    let fill = look::fill((w, h), (scene.size.0 as f32, scene.size.1 as f32));
    [fill[0], fill[1]]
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
    /// The zoom; unused.
    pub cam: [f32; 4],

    /// The theme's grade: its tint, how much of its colour a pixel keeps
    /// ([`Grade::uniform`]).
    pub tint: [f32; 4],
    /// The theme's grade: its contrast, how bright; the lift
    /// ([`Felt::lift`]); unused.
    pub curve: [f32; 4],
    /// Drawn from its Gaussians: the share of their texture the window
    /// shows; how far where they leave a hole shows magenta (0 to 1: the
    /// Story tab's look at them, else 0); how far the bad pixels the
    /// quality's measure marked show orange (the same, its Quality:
    /// [`crate::gui::backdrop::splats::quality`]); unused.
    pub splat: [f32; 4],
    /// Where the Gaussians leave a hole, the picture blurred far away
    /// instead ([`super::skybox`]): the middle the window sees of it and
    /// the share of it the window sees (none: 0, the picture under them as
    /// it is).
    pub sky: [f32; 4],
}

/// The story's scenes in a frame: of which story, the one drawn and its
/// picture's numbers, the next to have ready (none: none yet); the scene
/// drawn from its Gaussians where they are planned, and the next one's
/// Gaussians, where read, to send over ahead; what it waits for.
#[derive(Clone, Debug)]
pub struct SceneFrame {
    /// The story.
    pub story: Arc<Story>,
    /// The scene drawn and its picture's numbers.
    pub drawn: (usize, SceneLook),
    /// The next scene, sent over ahead of its cut.
    pub next: Option<usize>,
    /// The scene drawn from its Gaussians ([`super::splats`]), where they
    /// are planned (drawn once they are all on the GPU).
    pub splats: Option<SplatFrame>,
    /// The next scene's Gaussians, where read.
    pub next_cloud: Option<Arc<Cloud>>,
    /// What the scene is drawn from.
    pub source: Source,
    /// What the scene waits for before it can be drawn from its Gaussians
    /// (none: they are planned).
    pub waits: Option<Wait>,
    /// Whether it is drawn as its picture alone while its Gaussians are
    /// not on the GPU (the Story tab's viewer); else nothing is drawn of
    /// it then, the backdrop's ground showing instead (the game's loading
    /// screen, [`super::loading`]).
    pub as_picture: bool,
}

/// What a scene is drawn from: whose Gaussians were asked for
/// ([`Backdrop`]), and the zoom in they need to cover the frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Source {
    /// Whose Gaussians were asked for.
    pub asked: Backdrop,
    /// The zoom in its Gaussians need to cover the frame, where planned (1:
    /// none).
    pub cover: Option<f32>,
}

/// What a scene waits for before it is drawn from its Gaussians.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    /// They are being read (a scene started, sought into, or the backdrop
    /// changed over).
    Reading,
    /// None are made for it yet (the story worker makes them as it
    /// prepares the song), or none it can be drawn from.
    NoneMade,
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
    /// How much the beat's push and the kick drum's thump add to the zoom
    /// (never more than [`BEAT_MOST`]): drawn from the Gaussians, the
    /// camera moving in ([`super::splats`]), so the near grows more than
    /// the far.
    pub beat: f32,
    /// The middle seen (the picture's shares).
    pub centre: [f32; 2],
}

/// Whether scene `index` pushes in (else it pulls out): the same every
/// time it shows, most scenes the other way from the one before.
pub fn inward(index: usize) -> bool {
    (index as u32).wrapping_mul(0x9E37_79B9) >> 31 == 0
}

/// A scene's way through its move: the subjects it looks at first and
/// last (the picture's shares; the same one twice where it has one), the
/// middle of its frame at the move's start and end (before the frame's
/// room holds it, [`Way::fitted`]), and which way the camera turns about
/// the subjects' depth (across and down, the look's way: a whole turn
/// across, [`UPRIGHT`] of one up or down).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Way {
    /// The subjects looked at first and last.
    pub subjects: [[f32; 2]; 2],
    /// The middle of the frame at the move's start and end.
    pub look: [[f32; 2]; 2],
    /// Which way the camera turns.
    pub turn: [f32; 2],
}

/// The way `angle` (radians from across, down for positive ones) as the
/// pans and the turn take it: a whole share across, [`UPRIGHT`] of one up
/// or down.
fn upright(angle: f32) -> [f32; 2] {
    [angle.cos(), UPRIGHT * angle.sin()]
}

/// Scene `index`'s way through its move, its `subjects` (the largest
/// first) at `speed`. With two or more, the look goes between the largest
/// and the one farthest from it, [`LOOK_BETWEEN`] of the way about their
/// middle drifted towards the picture's ([`TOWARDS`]); which first is
/// picked by the scene's own way across ([`TURN`]: most scenes the other
/// way from the one before). With one, it pans its own way, drifting
/// towards the subject, the camera arcing about it.
pub fn way(index: usize, subjects: &[[f32; 2]], speed: f32) -> Way {
    let angle = index as f32 * TURN.0 + TURN.1;
    let own = upright(angle);
    if let [largest, ref others @ ..] = *subjects {
        let apart = |s: &[f32; 2]| (s[0] - largest[0]).hypot(s[1] - largest[1]);
        if let Some(&other) = others.iter().max_by(|p, q| apart(p).total_cmp(&apart(q))) {
            let (a, b) = if (other[0] - largest[0]) * own[0] >= 0.0 {
                (largest, other)
            } else {
                (other, largest)
            };
            let middle = [0, 1].map(|i| 0.5 + TOWARDS * ((a[i] + b[i]) / 2.0 - 0.5));
            let half = [0, 1].map(|i| LOOK_BETWEEN * (b[i] - a[i]) / 2.0);
            return Way {
                subjects: [a, b],
                look: [-1.0, 1.0].map(|side| [0, 1].map(|i| middle[i] + side * half[i])),
                turn: upright((b[1] - a[1]).atan2(b[0] - a[0])),
            };
        }
    }
    let one = subjects.first().copied().unwrap_or([0.5; 2]);
    let pan = |side: f32| [0, 1].map(|i| PAN * speed * side / 2.0 * own[i]);
    let (from, to) = (pan(-1.0), pan(1.0));
    Way {
        subjects: [one, one],
        look: [
            [0.5 + from[0], 0.5 + from[1]],
            [0, 1].map(|i| 0.5 + TOWARDS * (one[i] - 0.5) + to[i]),
        ],
        turn: own,
    }
}
impl Way {
    /// Its look's start and end as the frame has room for them, the
    /// window seeing `extent` of the picture at zoom 1: each held inside
    /// the room at the Ken Burns' least zoom ([`MARGIN`], the least room),
    /// so the look between them never stops at the edge partway.
    pub fn fitted(&self, extent: [f32; 2]) -> [[f32; 2]; 2] {
        let room = [0, 1].map(|i| (extent[i] / (2.0 * MARGIN) + EDGE_ROOM).min(0.5));
        self.look
            .map(|end| [0, 1].map(|i| end[i].clamp(room[i], 1.0 - room[i])))
    }
}

/// Scene `index`'s camera `e` of the way through its move (0 to 1, a
/// little either side at its ends: [`progress`]), `since` seconds after
/// its cut, the beat's push `kick` and the kick drum's `thump` (held to
/// [`GROW_MOST`] and [`THUMP_MOST`]), at `speed`, along its `way`, the
/// window seeing `extent` of the picture at zoom 1: the Ken Burns pushing in or pulling
/// out ([`inward`]; no further than its ends) and looking along its way
/// ([`Way::fitted`]); never nearer the picture's edge than [`EDGE_ROOM`].
pub fn camera(
    (index, e, since): (usize, f32, f32),
    (kick, thump, speed): (f32, f32, f32),
    (way, extent): (&Way, [f32; 2]),
) -> Camera {
    let pushed = e.clamp(0.0, 1.0);
    let push = PUSH * speed * if inward(index) { pushed } else { 1.0 - pushed };
    let base = MARGIN + push;
    let punch = PUNCH * (-(since.max(0.0) / PUNCH_FALL).min(40.0)).exp();
    let beat = KICK * kick.clamp(0.0, GROW_MOST) + thump.clamp(0.0, THUMP_MOST);
    let zoom = base + beat + punch;
    let [from, to] = way.fitted(extent);
    // Clear of the edge by the room, at the Ken Burns' zoom (the others'
    // only show less: no jump as they come and go).
    let centre = [0, 1].map(|i| {
        let half = (extent[i] / (2.0 * base) + EDGE_ROOM).min(0.5);
        (from[i] + (to[i] - from[i]) * e).clamp(half, 1.0 - half)
    });
    Camera {
        zoom,
        base,
        beat,
        centre,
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
    /// The scene showing's Gaussians and how they are drawn.
    planned: Mutex<Option<Planned>>,
}

/// The scene showing's Gaussians (none: none read yet, or none kept) and
/// how they are drawn, the window seeing `extent` of the picture (none:
/// they cannot be).
#[derive(Debug)]
struct Planned {
    index: usize,
    /// Whose Gaussians were asked for.
    from: Backdrop,
    extent: [f32; 2],
    cloud: Option<Arc<Cloud>>,
    plan: Option<super::splats::Plan>,
    /// How its Gaussians were looked for.
    look: Look,
}

/// How the scene showing's Gaussians are looked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Look {
    /// Still being read: looked for until they are.
    Reading,
    /// Read.
    Found,
    /// Read as none kept, or none read for the story at all.
    NoneKept,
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
    /// [`super::splats::CLOUD_AHEAD`]. Drawn from the default backdrop's
    /// Gaussians ([`Showing::frame_from`]).
    pub fn frame(
        &self,
        at: f64,
        felt: &Felt,
        window: (u32, u32),
        grade: Grade,
    ) -> Option<SceneFrame> {
        self.frame_from(Backdrop::default(), at, felt, (window, grade))
    }

    /// The story's Gaussians made by `from`'s model (none: none read for
    /// it).
    fn clouds(&self, from: Backdrop) -> Option<&Clouds> {
        self.story.clouds(from.maker())
    }

    /// [`Showing::frame`], its scenes drawn `from` the Gaussians asked for.
    /// A change of it plans the scene showing again at once, its Gaussians
    /// looked for until they are read; those not asked for are let go.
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
        let span = (shown.start, shown.end);
        let e = progress(span, felt.pace.time(at, span));
        let extent = fitted(scene, window);
        let pulse = Pulse::of(felt.beat, felt.tier, felt.flare);
        let way = way(index, &scene.subjects, self.speed);
        let cam = camera(
            (index, e, (at - shown.start) as f32),
            (pulse.grow, pulse.thump, self.speed),
            (&way, extent),
        );
        let [tint, curve] = grade.uniform();
        let look = SceneLook {
            view: [extent[0], extent[1], cam.centre[0], cam.centre[1]],
            cam: [cam.zoom, 0.0, 0.0, 0.0],
            tint,
            curve: [curve[0], curve[1], felt.lift(), 0.0],
            splat: [0.0; 4],
            sky: [0.0; 4],
        };
        // Drawn from its Gaussians once they are read (the GPU draws them
        // once all came over): the picture under them read as they frame
        // it, the window showing their texture enlarged by the beat. The
        // scene showing's are asked for while they are read, else the next
        // scene's.
        let (plan, waits) = self.plan((index, from), extent);
        // Where they leave a hole, the picture blurred far away
        // ([`super::skybox`]).
        let splats = plan.map(|plan| {
            let shot = super::splats::shot(&plan, &cam, (extent, window), e);
            let shown = 1.0 / shot.enlarge;
            SplatFrame {
                look: SceneLook {
                    cam: [shot.zoom, 0.0, 0.0, 0.0],
                    splat: [shown, 0.0, 0.0, 0.0],
                    sky: super::skybox::sky(&shot.camera, plan.cloud.focal, shown),
                    ..look
                },
                cloud: plan.cloud,
                camera: shot.camera,
            }
        });
        let source = Source {
            asked: from,
            cover: splats.as_ref().and(self.cover()),
        };
        let ahead = (index + 1 < self.shown.len())
            .then_some(index + 1)
            .filter(|&n| self.shown[n].start - at <= super::splats::CLOUD_AHEAD);
        // Those not asked for let go.
        for other in Maker::ALL.into_iter().filter(|&m| m != from.maker()) {
            if let Some(clouds) = self.story.clouds(other) {
                clouds.want(None);
            }
        }
        let clouds = self.clouds(from);
        if let Some(clouds) = clouds {
            let reading = waits == Some(Wait::Reading);
            clouds.want(if reading { Some(index) } else { ahead });
        }
        Some(SceneFrame {
            story: Arc::clone(&self.story),
            drawn: (index, look),
            next,
            splats,
            next_cloud: next.and_then(|n| clouds?.get(n)),
            source,
            waits,
            as_picture: false,
        })
    }

    /// The zoom in the scene showing's Gaussians are planned with.
    fn cover(&self) -> Option<f32> {
        let planned = self.planned.lock().unwrap_or_else(|e| e.into_inner());
        Some(planned.as_ref()?.plan.as_ref()?.cover)
    }

    /// How scene `index` is drawn from its Gaussians, the window seeing
    /// `extent` of the picture at zoom 1 (none: not yet, or never), and
    /// what it waits for: those read by its first frame, kept while it
    /// shows (planned again from them where the extent changes); where none
    /// were (a start, a seek into it), those read later, looked for until
    /// they are. Asked to be drawn `from` other Gaussians than it was,
    /// planned anew, looked for again.
    fn plan(
        &self,
        (index, from): (usize, Backdrop),
        extent: [f32; 2],
    ) -> (Option<super::splats::Plan>, Option<Wait>) {
        let clouds = self.clouds(from);
        let read = || clouds.and_then(|c| c.read_as(index));
        let mut planned = self.planned.lock().unwrap_or_else(|e| e.into_inner());
        let before = planned
            .take()
            .filter(|p| p.index == index && p.from == from);
        let (cloud, look) = match before {
            Some(p) if p.look == Look::Reading => match read() {
                Some(Some(cloud)) => (Some(cloud), Look::Found),
                Some(None) => (None, Look::NoneKept),
                None => {
                    let p = planned.insert(Planned { extent, ..p });
                    return (None, p.waits());
                }
            },
            Some(p) if p.extent == extent => {
                let p = planned.insert(p);
                return (p.plan.clone(), p.waits());
            }
            Some(p) => (p.cloud, p.look),
            None if clouds.is_none() => (None, Look::NoneKept),
            None => match read() {
                Some(Some(cloud)) => (Some(cloud), Look::Found),
                Some(None) => (None, Look::NoneKept),
                None => (None, Look::Reading),
            },
        };
        let scene = &self.story.scenes[index];
        let shown = self.shown[index];
        let long = shown.end - shown.start;
        let plan = (cloud.as_ref()).and_then(|cloud| {
            super::splats::plan(cloud, (index, self.speed, long), (&scene.subjects, extent))
        });
        let p = planned.insert(Planned {
            index,
            from,
            extent,
            cloud,
            plan,
            look,
        });
        (p.plan.clone(), p.waits())
    }
}

impl Planned {
    /// What it waits for before it is drawn from its Gaussians (none:
    /// they are planned).
    fn waits(&self) -> Option<Wait> {
        match (&self.plan, self.look) {
            (Some(_), _) => None,
            (None, Look::Reading) => Some(Wait::Reading),
            (None, Look::Found | Look::NoneKept) => Some(Wait::NoneMade),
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

impl SplatFrame {
    /// Its camera as a `window` of pixels shows it: their texture shown
    /// enlarged as the scene's numbers say ([`SceneLook::splat`]).
    pub fn scene_camera(&self, window: (u32, u32)) -> super::splats::view::SceneCamera {
        super::splats::view::SceneCamera::new(self.camera, self.look.splat[0], window)
    }
}

#[cfg(test)]
mod tests;
