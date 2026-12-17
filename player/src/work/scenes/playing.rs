//! The song playing's story for the app, on a thread of its own
//! ([`PlayingStory`]): its scenes' texels for the game's backdrop, made
//! from their description and their parts as the song's preparation kept
//! them ([`super::prepare`]: on the processor alone, nothing loaded on the
//! GPU), only while that backdrop is wanted ([`PlayingStory::show_scenes`]);
//! again when its story is finished while it plays
//! ([`PlayingStory::on_drawn`]).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use super::{SceneStore, Story};
use crate::work::outbox::Outbox;
use crate::work::Queue;

/// What the thread is asked: the song playing, whether its scenes are
/// wanted, and whether what is held for it is to be made afresh.
#[derive(Default)]
struct Asked {
    playing: Option<PathBuf>,
    scenes: bool,
    fresh: bool,
}

/// What is held for the song playing: its scenes ready (none: none yet,
/// or none wanted).
type Held = Option<Arc<Story>>;

struct Shared {
    queue: Queue<Asked>,
    held: Mutex<Held>,
}

impl Shared {
    fn held(&self) -> MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The song playing's story's thread.
pub struct PlayingStory {
    shared: Arc<Shared>,
}

impl Drop for PlayingStory {
    fn drop(&mut self) {
        self.shared.queue.stop();
    }
}

impl PlayingStory {
    /// Starts the thread: the stories in `store`, `outbox` woken when the
    /// song playing's scenes are held (and told of what of them is found
    /// broken as they are read: [`super::prepare`]).
    pub fn start(store: SceneStore, outbox: Outbox) -> PlayingStory {
        let shared = Arc::new(Shared {
            queue: Queue::new(Asked::default()),
            held: Mutex::new(None),
        });
        let thread = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("playing story".into())
            .spawn(move || work(&thread, &store, &outbox))
            .expect("a thread");
        PlayingStory { shared }
    }
    /// The song playing is now the one at `path`: the last one's scenes go
    /// at once (under the queue's lock, so the thread never holds them for
    /// this one), this one's are read where they are wanted.
    pub fn want(&self, path: &Path) {
        self.shared.queue.change(|asked| {
            *self.shared.held() = None;
            asked.playing = Some(path.to_owned());
            asked.fresh = true;
        });
    }

    /// Whether the song playing's scenes are wanted (the game's backdrop
    /// or the Shader tab shows): made ready as they come to be, let go as
    /// they go.
    pub fn show_scenes(&self, scenes: bool) {
        self.shared.queue.change(|asked| {
            if asked.scenes != scenes {
                asked.scenes = scenes;
                if scenes {
                    asked.fresh = true;
                } else {
                    *self.shared.held() = None;
                }
            }
        });
    }

    /// What to tell when a song's story is finished (its scenes drawn and
    /// taken apart): where it is the song playing, what is held for it is
    /// read again.
    pub fn on_drawn(&self) -> impl Fn(&Path) + Send + Sync + 'static {
        let shared = Arc::clone(&self.shared);
        move |path: &Path| {
            shared.queue.change(|asked| {
                if asked.playing.as_deref() == Some(path) {
                    asked.fresh = true;
                }
            });
        }
    }

    /// The song playing's scenes ready, while they are wanted (none: it has
    /// none, or not yet).
    pub fn story(&self) -> Option<Arc<Story>> {
        self.shared.held().clone()
    }
}

/// The thread: each song asked for afresh read (its scenes made ready
/// where they are wanted) and held while it is still the one asked for
/// (none asked anew since, under the queue's lock).
fn work(shared: &Shared, store: &SceneStore, outbox: &Outbox) {
    let notify = outbox.notify();
    while let Some((path, scenes)) = shared.queue.next(|asked| {
        let fresh = std::mem::take(&mut asked.fresh);
        (asked.playing.clone().filter(|_| fresh)).map(|p| (p, asked.scenes))
    }) {
        let described = scenes.then(|| store.scenes_of(&path)).flatten();
        let told = (path.clone(), outbox.clone());
        let story = described.and_then(|s| {
            (super::prepare(&s, Some(&told)))
                .map_err(|why| missed(&path, &why))
                .ok()
        });
        let held = {
            let asked = shared.queue.lock();
            let held = !asked.fresh && asked.playing.as_ref() == Some(&path);
            if held {
                let story = story.filter(|_| asked.scenes);
                let mut was = shared.held();
                // Read again the same (its pictures and spans): the story
                // held goes on, its Gaussians read and sent over kept.
                if was
                    .as_ref()
                    .zip(story.as_ref())
                    .is_none_or(|(w, s)| w.id != s.id)
                {
                    *was = story;
                }
            }
            held
        };
        if held {
            notify();
        }
    }
}

/// The song at `path`'s scenes not made ready, for `why` (noted in the
/// trace).
fn missed(path: &Path, why: &str) {
    let name = crate::work::song_name(path);
    crate::trace::note(format_args!("scenes: {name}: {why}"));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::work::scenes::{drawn, take_apart, ByRed};
    use std::time::{Duration, Instant};

    /// Waits until `ok`, for a few seconds at most.
    fn until(ok: impl Fn() -> bool) -> bool {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(10) {
            if ok() {
                return true;
            }
            std::thread::yield_now();
        }
        false
    }

    /// The song playing's scenes are held only once they are taken apart,
    /// and only while they are wanted; read again the same, the story held
    /// goes on; another song playing lets them go at once.
    #[test]
    fn the_song_playing_s_story_is_held_once_it_is_finished_and_wanted() {
        let dir = jodel_testkit::TempDir::new("playing-story");
        let song = dir.join("a song.wav");
        durable::write_atomic(&song, b"a song").unwrap();
        let store = SceneStore::new(crate::store::song::Songs::open(dir.join("songs")));
        let told = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = Arc::clone(&told);
        let (sent, _) = std::sync::mpsc::channel();
        let outbox = crate::work::outbox::Outbox::new(
            sent,
            Arc::new(move || {
                count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }),
        );
        let playing = PlayingStory::start(store.clone(), outbox);
        let told = || told.load(std::sync::atomic::Ordering::SeqCst);
        playing.want(&song);
        drawn(&store, &song);
        // Drawn, not taken apart: no scenes, wanted or not.
        (playing.on_drawn())(&song);
        playing.show_scenes(true);
        std::thread::sleep(Duration::from_millis(200));
        assert!(playing.story().is_none(), "not taken apart");
        playing.show_scenes(false);
        let scenes = store.scenes_of(&song).unwrap();
        take_apart(&scenes, &store, &ByRed::default(), &|| true).unwrap();
        (playing.on_drawn())(&song);
        std::thread::sleep(Duration::from_millis(200));
        assert!(playing.story().is_none(), "not wanted");
        playing.show_scenes(true);
        assert!(until(|| playing
            .story()
            .is_some_and(|s| s.scenes.len() == 2)));
        playing.show_scenes(false);
        assert!(playing.story().is_none());
        playing.show_scenes(true);
        assert!(until(|| playing.story().is_some()));
        // Read again the same: the story held goes on.
        let held = playing.story().unwrap();
        let before = told();
        (playing.on_drawn())(&song);
        assert!(until(|| told() > before));
        assert!(
            Arc::ptr_eq(&held, &playing.story().unwrap()),
            "the same story"
        );
        playing.want(&dir.join("another.wav"));
        assert!(playing.story().is_none());
    }
}
