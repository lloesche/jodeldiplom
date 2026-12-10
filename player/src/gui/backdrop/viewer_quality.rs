//! What the Story tab's viewer asks the GPU to measure of the scene it
//! shows ([`super::splats::quality`]), one ask at a time ([`Asking`]): the
//! scene's limits where the tab asks for them ([`StoryTab::measuring`]),
//! else, while its Quality or Safe is on, the frame's bad share at its camera
//! whenever that or the scene changed (each pixel's marked for the tint).
//! The answers come a frame later ([`crate::gui::stage_view::StageView`]
//! carries both ways); the score goes into the readout, the limits to the
//! tab ([`Asking::take_limits`]).

use std::sync::Arc;

use super::splats::quality::{Answer, Ask, Asked, Measured};
use crate::core::story_limits::Limits;
use crate::core::story_tab::{Orbit, SceneKey, StoryTab};
use crate::work::scenes::cloud::Cloud;

/// The viewer's asks: the next one's id, the one waiting for its answer
/// (and the scene it is of), what the last score was measured for, the
/// score, the scene whose limits were asked last, the limits measured
/// (and in how many milliseconds) not yet told.
#[derive(Debug, Default)]
pub struct Asking {
    next: u64,
    waiting: Option<(Ask, Option<SceneKey>)>,
    scored: Option<(usize, Orbit)>,
    score: Option<f32>,
    swept: Option<SceneKey>,
    limits: Option<(SceneKey, Limits, f32)>,
    fresh: Option<(Orbit, f32)>,
}

impl Asking {
    /// What to ask for the scene `key` of `tab` (its Gaussians `cloud`,
    /// with its `subjects`; none: not read, or its move plays).
    pub fn step(
        &mut self,
        tab: &StoryTab,
        key: Option<SceneKey>,
        (cloud, subjects): (Option<&Arc<Cloud>>, &[[f32; 2]]),
    ) {
        if tab.measuring.is_none() {
            self.swept = None;
        }
        let scoring = tab.quality || tab.safe;
        if !scoring {
            self.score = None;
            self.scored = None;
        }
        if let Some((ask, _)) = &self.waiting {
            if cloud.is_some_and(|c| Arc::ptr_eq(&ask.cloud, c)) {
                return;
            }
            // Of a scene no longer shown: asked again where it comes back.
            self.waiting = None;
            self.swept = None;
        }
        let Some(cloud) = cloud else {
            return;
        };
        let of = Arc::as_ptr(cloud) as usize;
        let what = if tab.measuring.is_some() && tab.measuring != self.swept && tab.measuring == key
        {
            self.swept.clone_from(&key);
            Asked::Sweep(tab.camera.dolly)
        } else if scoring && self.scored != Some((of, tab.camera)) {
            Asked::Score(tab.camera)
        } else {
            return;
        };
        self.next += 1;
        let ask = Ask {
            id: self.next,
            cloud: Arc::clone(cloud),
            subjects: subjects.to_vec(),
            what,
        };
        self.waiting = Some((ask, key));
    }

    /// The ask waiting for its answer.
    pub fn ask(&self) -> Option<Ask> {
        self.waiting.as_ref().map(|(a, _)| a.clone())
    }

    /// Whether an ask waits for its answer (the frames go on till it
    /// comes).
    pub fn waits(&self) -> bool {
        self.waiting.is_some()
    }

    /// `answer` come back: kept where it is the waiting ask's. A sweep
    /// leaves the marks at its last camera: the score is measured again.
    pub fn answered(&mut self, answer: Answer) {
        let Some((ask, key)) = self.waiting.take_if(|(a, _)| a.id == answer.id) else {
            return;
        };
        match (answer.measured, ask.what) {
            (Measured::Score(s), Asked::Score(at)) => {
                self.score = Some(s);
                self.scored = Some((Arc::as_ptr(&ask.cloud) as usize, at));
                self.fresh = Some((at, s));
            }
            (Measured::Limits(limits, took), _) => {
                self.scored = None;
                if let Some(key) = key {
                    self.limits = Some((key, limits, took.as_secs_f32() * 1000.0));
                }
            }
            _ => {}
        }
    }

    /// The frame's bad share measured last (none: Quality is off).
    pub fn score(&self) -> Option<f32> {
        self.score
    }

    /// The bad share measured last and its camera, to tell the tab (once).
    pub fn take_scored(&mut self) -> Option<(Orbit, f32)> {
        self.fresh.take()
    }

    /// The limits measured, to tell the tab (once).
    pub fn take_limits(&mut self) -> Option<(SceneKey, Limits, f32)> {
        self.limits.take()
    }
}
