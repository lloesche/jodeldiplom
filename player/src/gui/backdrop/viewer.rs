//! The Story tab's viewer ([`crate::core::story_tab`]): the scene selected
//! drawn from a maker's Gaussians exactly as the karaoke backdrop draws a
//! scene ([`SceneFrame`], through the same passes), its camera the tab's
//! ([`free_shot`]) instead of the Ken Burns and the sway; no grade, look
//! or theme over it. While its Gaussians are read (on the story's thread,
//! [`crate::work::scenes::clouds`]) the picture shows, as in the game. It
//! measures what the tab says under it ([`Readout`]): how many Gaussians,
//! how long they took to read, the time between frames.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::scenes::{look, Fallback, SceneFrame, SceneLook, Source, SplatFrame, DEPTH_BLUR};
use super::splats::{free_shot, Free};
use crate::core::karaoke::Backdrop;
use crate::core::story_tab::{self, Readout};
use crate::core::State;
use crate::work::scenes::splats::Maker;

/// How often the readout is told to the tab at the most.
const TELL_EVERY: Duration = Duration::from_millis(250);

/// The viewer frame by frame: what it was last asked for and when, how
/// long that took to read, the frames' pace, and the readout last told.
#[derive(Debug, Default)]
pub struct Viewer {
    /// The scene, the maker and whether as kept, last asked for, and when.
    asked: Option<((usize, Maker, bool), Instant)>,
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
        let raw = tab.raw && maker == Maker::Flash3d;
        let clouds = inspected.clouds(maker, !raw);
        for other in inspected.all_clouds() {
            if clouds.is_none_or(|c| !std::ptr::eq(c, other)) {
                other.want(None);
            }
        }
        if let Some(c) = clouds {
            c.want(Some(index));
        }
        let now = Instant::now();
        let key = (index, maker, raw);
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
        let scene = &inspected.story.scenes[index];
        let (w, h) = (window.0.max(1) as f32, window.1.max(1) as f32);
        let fill = look::fill((w, h), (scene.size.0 as f32, scene.size.1 as f32));
        let extent = [fill[0], fill[1]];
        let long = scene.shape_size.0.max(scene.shape_size.1).max(1) as f32;
        let levels = super::gpu::levels(scene.shape_size) as f32;
        let blur = (DEPTH_BLUR * long).log2().clamp(0.0, levels - 1.0);
        let [tint, curve] = crate::theme::Grade::default().uniform();
        let picture = SceneLook {
            view: [extent[0], extent[1], 0.5, 0.5],
            cam: [1.0, blur, 0.0, 0.0],
            tint,
            curve: [curve[0], curve[1], 0.0, 0.0],
            splat: [0.0; 4],
        };
        let cloud = read.clone().flatten();
        let orbit = tab.camera;
        let free = Free {
            yaw: orbit.yaw.to_radians(),
            pitch: orbit.pitch.to_radians(),
            pan: orbit.pan,
            dolly: orbit.dolly,
        };
        let splats = cloud.as_ref().map(|cloud| SplatFrame {
            cloud: Arc::clone(cloud),
            camera: free_shot(cloud, free, (extent, window)),
            look: SceneLook {
                splat: [1.0, if tab.holes { 1.0 } else { 0.0 }, 0.0, 0.0],
                ..picture
            },
        });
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
        Some(SceneFrame {
            story: Arc::clone(&inspected.story),
            drawn: (index, picture),
            next: None,
            splats,
            next_cloud: None,
            source: Source {
                asked: Backdrop::Gaussians(maker),
                fallback,
                cover: None,
            },
        })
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

    /// The viewer left: the next look at it measured afresh.
    pub fn left(&mut self) {
        *self = Viewer::default();
    }
}
