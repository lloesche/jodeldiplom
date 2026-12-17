//! The queue rows' pictures and tooltips ([`DisplayPayloadLoader`]): loaded
//! on a thread of their own for the rows on screen, so decoding a picture
//! never holds up a check.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use crate::core::{Action, GaussiansTold, QueueFacts, StemOutlines, StoryFact, StoryTold};
use crate::store::song::{self, SongKey, Songs};
use crate::work::lyrics;
use crate::work::outbox::Outbox;
use crate::work::scenes::Scenes;
use crate::work::story::{self, worker::stand, Kept};
use crate::work::Queue;

/// A row's picture or tooltip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Payload {
    /// Its stems' outlines (`STEM_OUTLINES`).
    Outlines,
    /// What its lyrics' tooltip says ([`crate::core::SettledLyrics::said`]).
    LyricsSaid,
    /// Its story's words and thumbnails, and its 3D preview.
    Story,
}

/// A set of [`Payload`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Payloads(u8);

impl Payloads {
    /// Whether `payload` is in it.
    pub fn has(self, payload: Payload) -> bool {
        self.0 & 1 << payload as u8 != 0
    }

    /// Whether it holds none.
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// What a row of `facts` still lacks.
    pub fn of(facts: &QueueFacts) -> Payloads {
        let lacks = [
            (
                Payload::Outlines,
                facts.stems == Some(true) && facts.outlines.is_none(),
            ),
            (
                Payload::LyricsSaid,
                facts.lyrics.as_ref().is_some_and(|l| l.said.is_empty()),
            ),
            (
                Payload::Story,
                facts.story == Some(StoryFact::Made)
                    && (facts.told.is_none() || facts.gaussians.is_none()),
            ),
        ];
        let bits = (lacks.iter()).fold(0, |b, &(p, lacks)| b | u8::from(lacks) << p as u8);
        Payloads(bits)
    }
}

/// The payloads asked for of a row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayPayloadAsk {
    /// The song's file.
    pub path: PathBuf,
    /// Its key (only its folder is read).
    pub key: SongKey,
    /// What to load.
    pub need: Payloads,
}

/// A row's payloads loaded ([`Action::DisplayPayload`]).
#[derive(Clone, Debug, PartialEq)]
pub struct DisplayPayload {
    /// The song's file.
    pub path: PathBuf,
    /// Its stems' outlines.
    pub outlines: Option<Arc<StemOutlines>>,
    /// Its lyrics' tooltip.
    pub lyrics_said: Option<String>,
    /// Its story's words and thumbnails.
    pub told: Option<Arc<StoryTold>>,
    /// Its scenes in 3D and their preview kept (no GPU work).
    pub gaussians: Option<GaussiansTold>,
}

/// The thread that loads the rows' payloads, the latest ask only.
pub struct DisplayPayloadLoader {
    queue: Arc<Queue<VecDeque<DisplayPayloadAsk>>>,
}

impl DisplayPayloadLoader {
    /// Starts the thread over `songs`, each row's told on `outbox`.
    pub fn new(songs: Songs, outbox: Outbox) -> DisplayPayloadLoader {
        let queue = Arc::new(Queue::new(VecDeque::<DisplayPayloadAsk>::new()));
        let q = Arc::clone(&queue);
        thread::Builder::new()
            .name("display-payloads".into())
            .spawn(move || {
                while let Some(ask) = q.next(VecDeque::pop_front) {
                    let payload = load(&songs, &ask);
                    if !outbox.send(Action::DisplayPayload(Box::new(payload))) {
                        return;
                    }
                }
            })
            .expect("a thread for display payloads");
        DisplayPayloadLoader { queue }
    }

    /// The rows on screen asked for, in place of those before.
    pub fn want(&self, asks: Vec<DisplayPayloadAsk>) {
        self.queue.change(|q| *q = asks.into());
    }
}

impl Drop for DisplayPayloadLoader {
    fn drop(&mut self) {
        self.queue.stop();
    }
}

/// The payloads of `ask`, from the song's folder alone (and a file of
/// lyrics beside it): no audio read, no GPU.
fn load(songs: &Songs, ask: &DisplayPayloadAsk) -> DisplayPayload {
    let folder = songs.folder_of(ask.key);
    let outlines = (ask.need.has(Payload::Outlines))
        .then(|| crate::work::outlines::standing(&folder).ok().flatten())
        .flatten()
        .map(Arc::new);
    let lyrics_said = (ask.need.has(Payload::LyricsSaid))
        .then(|| {
            let beside = lyrics::store::beside(&ask.path);
            match lyrics::here(Some(&folder), beside, lyrics::store::now(), None) {
                Ok(lyrics::Here::Settled { answer, .. }) => {
                    Some(crate::core::SettledLyrics::of(&answer).said)
                }
                _ => None,
            }
        })
        .flatten()
        .filter(|s| !s.is_empty());
    let (told, gaussians) = match ask.need.has(Payload::Story) {
        true => story_payload(&folder),
        false => (None, None),
    };
    DisplayPayload {
        path: ask.path.clone(),
        outlines,
        lyrics_said,
        told,
        gaussians,
    }
}

fn story_payload(folder: &Path) -> (Option<Arc<StoryTold>>, Option<GaussiansTold>) {
    let plan = match story::kept::read_kept(folder) {
        Ok(Some((_, Kept::Plan(plan)))) => plan,
        _ => return (None, None),
    };
    let Some(scenes) = Scenes::read(&folder.join(song::SCENES)) else {
        return (None, None);
    };
    let (told, gaussians) = stand::story_payload(folder, &plan, &scenes);
    (Some(Arc::new(told)), Some(gaussians))
}
