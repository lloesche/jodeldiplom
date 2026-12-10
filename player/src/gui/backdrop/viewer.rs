//! The Story tab's viewer ([`crate::core::story_tab`]): the scene selected
//! drawn from a maker's Gaussians exactly as the karaoke backdrop draws a
//! scene ([`SceneFrame`], through the same passes), its camera the tab's
//! ([`free_shot`]) instead of the 3D Ken Burns; no grade, look
//! or theme over it. While its Gaussians are read (on the story's thread,
//! [`crate::work::scenes::clouds`]) its picture shows alone (the game shows
//! its loading screen instead), and under them where they leave a hole: moved in and across with the camera
//! ([`Free::flat`]), so it stays one with them at their middle depth. The
//! tab lays the viewer out at the picture's shape, so at rest the window
//! sees the whole picture (`fitted`'s fill cuts nothing off). It
//! measures what the tab says under it ([`Readout`]): how many Gaussians,
//! how long they took to read, the time between frames; where a scene has
//! none because it is not taken apart yet, that they are not made yet.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::scenes::{fitted, SceneFrame, SceneLook, Source, SplatFrame, Wait};
use super::splats::free_shot;
use crate::core::karaoke::Backdrop;
use crate::core::story_tab::{self, Readout, StoryTab};
use crate::core::State;
use crate::work::scenes::cloud::Cloud;
use crate::work::scenes::splats::Maker;
use crate::work::scenes::{Ready, Story};

/// How often the readout is told to the tab at the most.
const TELL_EVERY: Duration = Duration::from_millis(250);

/// The viewer frame by frame: what it was last asked for and when, how
/// long that took to read, the frames' pace, and the readout last told.
#[derive(Debug, Default)]
pub struct Viewer {
    /// The scene and the maker last asked for, and when.
    asked: Option<((usize, Maker), Instant)>,
    /// How long they took to read.
    read_ms: Option<f32>,
    /// The time between frames, smoothed, milliseconds.
    frame_ms: f32,
    /// The readout to tell, and when it last was.
    told: Option<(Readout, Instant)>,
    pending: Option<Readout>,
    /// The scene whose move plays ([`super::skybox`]) and for how long it
    /// has, seconds (none: none plays).
    played: Option<((usize, Maker), f32)>,
    /// What it asks the GPU to measure ([`super::viewer_quality`]).
    quality: super::viewer_quality::Asking,
}

impl Viewer {
    /// The scene for `state`'s viewer in a `window` of pixels, `dt`
    /// seconds after the last frame (none: it shows no Gaussians); the
    /// other Gaussians of the story let go.
    pub fn frame(&mut self, state: &State, window: (u32, u32), dt: f32) -> Option<SceneFrame> {
        let tab = &state.story_tab;
        let inspected = story_tab::inspected(state)?;
        let maker = tab.view.maker()?;
        let index = tab.scene.min(inspected.story.scenes.len().checked_sub(1)?);
        let clouds = inspected.clouds(maker);
        for other in inspected.all_clouds() {
            if clouds.is_none_or(|c| !std::ptr::eq(c, other)) {
                other.want(None);
            }
        }
        if let Some(c) = clouds {
            c.want(Some(index));
        }
        let now = Instant::now();
        let key = (index, maker);
        if self.asked.is_none_or(|(k, _)| k != key) {
            self.asked = Some((key, now));
            self.read_ms = None;
        }
        let read = clouds.and_then(|c| c.read_as(index));
        if let (Some(Some(_)), None, Some((_, at))) = (&read, self.read_ms, self.asked) {
            self.read_ms = Some((now - at).as_secs_f32() * 1000.0);
        }
        let ms = dt * 1000.0;
        self.frame_ms = if self.frame_ms > 0.0 && ms > 0.0 {
            self.frame_ms + (ms - self.frame_ms) * 0.1
        } else {
            ms
        };
        let cloud = read.clone().flatten();
        let still = cloud.as_ref().filter(|_| !tab.moving.playing);
        let subjects = &inspected.story.scenes[index].subjects;
        self.quality
            .step(tab, story_tab::scene_key(state), (still, subjects));
        let waits = match &read {
            Some(Some(_)) => None,
            Some(None) => Some(Wait::NoneMade),
            None => Some(Wait::Reading),
        };
        let apart = inspected.depths[index].made().is_some();
        self.tell(
            Readout {
                count: cloud.as_ref().map(|c| c.splats.len()),
                read_ms: self.read_ms,
                frame_ms: self.frame_ms,
                note: match waits {
                    Some(Wait::NoneMade) if !apart => {
                        Some("not made yet: the scene waits to be taken apart")
                    }
                    Some(Wait::NoneMade) => Some("none made for this scene"),
                    Some(Wait::Reading) => Some("reading them..."),
                    None => None,
                },
                score: self.quality.score(),
                stored: cloud.as_ref().and_then(|c| c.limits),
            },
            now,
        );
        let story = &inspected.story;
        // The scene's move played once its Gaussians are read, from its
        // start where it is another scene's or begins again.
        self.played = match (&cloud, tab.moving.playing, self.played) {
            (Some(_), true, Some((k, t))) if k == key => Some((key, t + dt.max(0.0))),
            (Some(_), true, _) => Some((key, 0.0)),
            _ => None,
        };
        if let (Some(cloud), Some((_, t))) = (&cloud, self.played) {
            let scene = &story.scenes[index];
            let e = super::skybox::through(scene, t);
            let (picture, splats) =
                super::skybox::drawn((scene, index), cloud, (e, window), (tab.moving, tab.holes));
            let mut frame = scene_frame(tab, (story, index), (maker, None, None), window);
            frame.drawn.1 = picture;
            frame.splats = Some(splats);
            return Some(frame);
        }
        let shown = (maker, cloud.as_ref(), waits);
        Some(scene_frame(tab, (story, index), shown, window))
    }

    /// Whether a scene's move plays (its frames change by themselves).
    pub fn moving(&self) -> bool {
        self.played.is_some() || self.quality.waits()
    }

    /// What it asks the GPU to measure, waiting for the answer.
    pub fn quality_ask(&self) -> Option<super::splats::quality::Ask> {
        self.quality.ask()
    }

    /// The GPU's `answer` to what it asked.
    pub fn answered(&mut self, answer: super::splats::quality::Answer) {
        self.quality.answered(answer);
    }

    /// The bad share measured and its camera, to tell the tab (once).
    pub fn take_scored(&mut self) -> Option<(story_tab::Orbit, f32)> {
        self.quality.take_scored()
    }

    /// The scene's limits measured, to tell the tab (once).
    pub fn take_limits(
        &mut self,
    ) -> Option<(story_tab::SceneKey, crate::core::story_limits::Limits, f32)> {
        self.quality.take_limits()
    }

    /// `r` to tell the tab: at once where its count, note or kept limits changed, else
    /// no more often than [`TELL_EVERY`].
    fn tell(&mut self, r: Readout, now: Instant) {
        let due = match &self.told {
            Some((was, at)) => {
                (was.count, was.note, was.read_ms, was.stored)
                    != (r.count, r.note, r.read_ms, r.stored)
                    || now - *at >= TELL_EVERY
            }
            None => true,
        };
        if due && self.told.as_ref().is_none_or(|(was, _)| *was != r) {
            self.told = Some((r.clone(), now));
            self.pending = Some(r);
        }
    }

    /// The readout to tell the tab now, once.
    pub fn take_readout(&mut self) -> Option<Readout> {
        self.pending.take()
    }

    /// The viewer not shown in `state`: where it was, every set of the
    /// story's Gaussians let go and the next look at it measured afresh.
    pub fn leave(&mut self, state: &State) {
        if self.asked.is_none() {
            return;
        }
        if let Some((_, Ok(story))) = &state.story_tab.read {
            story.all_clouds().for_each(|c| c.want(None));
        }
        *self = Viewer::default();
    }
}

/// Scene `index` of `story` in a `window` of pixels as the viewer draws
/// it at `tab`'s camera ([`drawn`]): from `maker`'s Gaussians where
/// `cloud` is read, else as its picture alone, `waits` saying why.
pub fn scene_frame(
    tab: &StoryTab,
    (story, index): (&Arc<Story>, usize),
    (maker, cloud, waits): (Maker, Option<&Arc<Cloud>>, Option<Wait>),
    window: (u32, u32),
) -> SceneFrame {
    let (picture, splats) = drawn(tab, &story.scenes[index], cloud, window);
    SceneFrame {
        story: Arc::clone(story),
        drawn: (index, picture),
        next: None,
        splats,
        next_cloud: None,
        source: Source {
            asked: Backdrop(maker),
            cover: None,
        },
        waits,
        as_picture: true,
    }
}

/// `scene` in a `window` of pixels as the viewer draws it at `tab`'s
/// camera: its picture's numbers (moved in and across with the camera,
/// [`Free::flat`], so it stays one with the Gaussians at their middle
/// depth), and its Gaussians' frame where `cloud` is read (their holes
/// in magenta where the tab shows them).
pub fn drawn(
    tab: &StoryTab,
    scene: &Ready,
    cloud: Option<&Arc<Cloud>>,
    window: (u32, u32),
) -> (SceneLook, Option<SplatFrame>) {
    let extent = fitted(scene, window);
    let orbit = tab.camera;
    let free = super::splats::quality::free_of(orbit);
    let flat = free.flat();
    let [tint, curve] = crate::theme::Grade::default().uniform();
    let picture = SceneLook {
        view: [extent[0], extent[1], flat.centre[0], flat.centre[1]],
        cam: [flat.zoom, 0.0, 0.0, 0.0],
        tint,
        curve: [curve[0], curve[1], 0.0, 0.0],
        splat: [0.0; 4],
        sky: [0.0; 4],
    };
    // Where the Gaussians leave a hole, the picture blurred far away.
    let splats = cloud.map(|cloud| {
        let camera = free_shot(cloud, free, (extent, window));
        let sky = super::skybox::sky(&camera, cloud.focal, 1.0);
        SplatFrame {
            cloud: Arc::clone(cloud),
            camera,
            look: SceneLook {
                splat: [
                    1.0,
                    f32::from(u8::from(tab.holes)),
                    f32::from(u8::from(tab.quality)),
                    0.0,
                ],
                sky,
                ..picture
            },
        }
    });
    (picture, splats)
}
