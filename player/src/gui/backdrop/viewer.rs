//! The Story tab's viewer ([`crate::core::story_tab`]): the scene selected
//! drawn from a maker's Gaussians exactly as the karaoke backdrop draws a
//! scene ([`SceneFrame`], through the same passes), its camera the tab's
//! ([`free_shot`]) instead of the Ken Burns and the sway; no grade, look
//! or theme over it. While its Gaussians are read (on the story's thread,
//! [`crate::work::scenes::clouds`]) the picture shows, as in the game, and
//! under them where they leave a hole: moved in and across with the camera
//! ([`Free::flat`]), so it stays one with them at their middle depth. The
//! tab lays the viewer out at the picture's shape, so at rest the window
//! sees the whole picture (`fitted`'s fill cuts nothing off). It
//! measures what the tab says under it ([`Readout`]): how many Gaussians,
//! how long they took to read, the time between frames.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::scenes::{fitted, Fallback, SceneFrame, SceneLook, Source, SplatFrame};
use super::splats::{free_shot, Free};
use crate::core::karaoke::Backdrop;
use crate::core::story_tab::{self, Readout, StoryTab};
use crate::core::State;
use crate::work::scenes::cloud::Cloud;
use crate::work::scenes::clouds::Form;
use crate::work::scenes::splats::Maker;
use crate::work::scenes::{Ready, Story};

/// How often the readout is told to the tab at the most.
const TELL_EVERY: Duration = Duration::from_millis(250);

/// The viewer frame by frame: what it was last asked for and when, how
/// long that took to read, the frames' pace, and the readout last told.
#[derive(Debug, Default)]
pub struct Viewer {
    /// The scene, the maker and the form last asked for, and when.
    asked: Option<((usize, Maker, Form), Instant)>,
    /// How long they took to read.
    read_ms: Option<f32>,
    /// The time between frames, smoothed, milliseconds.
    frame_ms: f32,
    /// The readout to tell, and when it last was.
    told: Option<(Readout, Instant)>,
    pending: Option<Readout>,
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
        let form = (if tab.raw { Form::Kept } else { Form::Drawn }).of(maker);
        let clouds = inspected.clouds(maker, form);
        for other in inspected.all_clouds() {
            if clouds.is_none_or(|c| !std::ptr::eq(c, other)) {
                other.want(None);
            }
        }
        if let Some(c) = clouds {
            c.want(Some(index));
        }
        let now = Instant::now();
        let key = (index, maker, form);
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
        let fallback = match &read {
            Some(Some(_)) => None,
            Some(None) => Some(Fallback::NoneMade),
            None => Some(Fallback::Reading),
        };
        self.tell(
            Readout {
                count: cloud.as_ref().map(|c| c.splats.len()),
                read_ms: self.read_ms,
                frame_ms: self.frame_ms,
                note: match fallback {
                    Some(Fallback::NoneMade) => Some("none made for this scene"),
                    Some(_) => Some("reading them..."),
                    None => None,
                },
            },
            now,
        );
        let shown = (maker, cloud.as_ref(), fallback);
        Some(scene_frame(tab, (&inspected.story, index), shown, window))
    }

    /// `r` to tell the tab: at once where its count or note changed, else
    /// no more often than [`TELL_EVERY`].
    fn tell(&mut self, r: Readout, now: Instant) {
        let due = match &self.told {
            Some((was, at)) => {
                (was.count, was.note, was.read_ms) != (r.count, r.note, r.read_ms)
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
/// `cloud` is read, else as its picture, `fallback` saying why.
pub fn scene_frame(
    tab: &StoryTab,
    (story, index): (&Arc<Story>, usize),
    (maker, cloud, fallback): (Maker, Option<&Arc<Cloud>>, Option<Fallback>),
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
            asked: Backdrop::Gaussians(maker),
            fallback,
            cover: None,
        },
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
    let (extent, blur) = fitted(scene, window);
    let orbit = tab.camera;
    let free = Free {
        yaw: orbit.yaw.to_radians(),
        pitch: orbit.pitch.to_radians(),
        pan: orbit.pan,
        dolly: orbit.dolly,
    };
    let flat = free.flat();
    let [tint, curve] = crate::theme::Grade::default().uniform();
    let picture = SceneLook {
        view: [extent[0], extent[1], flat.centre[0], flat.centre[1]],
        cam: [flat.zoom, blur, 0.0, 0.0],
        tint,
        curve: [curve[0], curve[1], 0.0, 0.0],
        splat: [0.0; 4],
    };
    let splats = cloud.map(|cloud| SplatFrame {
        cloud: Arc::clone(cloud),
        camera: free_shot(cloud, free, (extent, window)),
        look: SceneLook {
            splat: [1.0, if tab.holes { 1.0 } else { 0.0 }, 0.0, 0.0],
            ..picture
        },
    });
    (picture, splats)
}
