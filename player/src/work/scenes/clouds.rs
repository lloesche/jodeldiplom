//! A story's scenes' Gaussians, read as the backdrop comes to them
//! ([`Clouds`]): only those of the scenes it asks for (the one showing and
//! the next), each read and made ready ([`super::cloud::cloud`]) on a
//! thread of the story's own, the rest let go. Gaussians kept while the
//! song plays come with the story read again, once its preparation is
//! done ([`super::PlayingStory::on_drawn`]).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::Duration;

use super::cloud::{cloud, Cloud};

/// How often a story's idle thread looks whether its story is gone.
const LOOK_AGAIN: Duration = Duration::from_millis(500);

/// What a story's thread shares with it: the scenes asked for, what was
/// read for each (none: none kept), whether the thread runs.
#[derive(Default)]
struct State {
    wanted: Vec<usize>,
    read: HashMap<usize, Option<Arc<Cloud>>>,
    running: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    wake: Condvar,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// A story's scenes' Gaussians: where each scene's would be kept (its
/// picture and the picture's hash; none: never any), and what is read.
#[derive(Default)]
pub struct Clouds {
    sources: Vec<Option<(PathBuf, String)>>,
    shared: Arc<Shared>,
}

impl std::fmt::Debug for Clouds {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Clouds")
            .field("sources", &self.sources.len())
            .finish_non_exhaustive()
    }
}

impl PartialEq for Clouds {
    fn eq(&self, other: &Clouds) -> bool {
        self.sources == other.sources
    }
}

impl Drop for Clouds {
    fn drop(&mut self) {
        self.shared.wake.notify_all();
    }
}

impl Clouds {
    /// The Gaussians of scenes whose pictures are `sources` (each its file
    /// and its hash).
    pub fn of(sources: Vec<(PathBuf, String)>) -> Clouds {
        Clouds {
            sources: sources.into_iter().map(Some).collect(),
            shared: Arc::default(),
        }
    }

    /// Scenes `wanted` read where they are not yet (on the story's thread,
    /// started the first time), the rest let go.
    pub fn want(&self, wanted: &[usize]) {
        let mut state = self.shared.state();
        if state.wanted == wanted {
            return;
        }
        state.wanted = wanted.to_vec();
        state.read.retain(|i, _| wanted.contains(i));
        if !state.running && wanted.iter().any(|&i| self.source(i).is_some()) {
            state.running = true;
            let sources = self.sources.clone();
            let shared = Arc::downgrade(&self.shared);
            std::thread::Builder::new()
                .name("story gaussians".into())
                .spawn(move || work(&shared, &sources))
                .expect("a thread");
        }
        self.shared.wake.notify_all();
    }

    /// Scene `index`'s Gaussians, where read (none: not kept, not read
    /// yet, or not asked for).
    pub fn get(&self, index: usize) -> Option<Arc<Cloud>> {
        self.shared.state().read.get(&index)?.clone()
    }

    /// Scene `index`'s source.
    fn source(&self, index: usize) -> Option<&(PathBuf, String)> {
        self.sources.get(index)?.as_ref()
    }

    /// Scene `index`'s Gaussians are `cloud`, as if read (for the tests).
    #[cfg(test)]
    pub fn put(&self, index: usize, cloud: Option<Arc<Cloud>>) {
        self.shared.state().read.insert(index, cloud);
    }
}

/// The story's thread: each scene wanted read where it is not, while its
/// story lasts.
fn work(shared: &Weak<Shared>, sources: &[Option<(PathBuf, String)>]) {
    loop {
        let Some(shared) = shared.upgrade() else {
            return;
        };
        let next = {
            let state = shared.state();
            let next = (state.wanted.iter().copied()).find(|i| {
                sources.get(*i).is_some_and(Option::is_some) && !state.read.contains_key(i)
            });
            if next.is_none() {
                // Woken when more is wanted or the story goes, else now and
                // then (a story gone just before the wait is seen then).
                drop(shared.wake.wait_timeout(state, LOOK_AGAIN));
            }
            next
        };
        let Some(index) = next else {
            continue;
        };
        let Some((picture, hash)) = sources[index].as_ref() else {
            continue;
        };
        let read = super::splats::splats_kept(picture, hash)
            .and_then(|s| cloud(&s))
            .map(Arc::new);
        let mut state = shared.state();
        if state.wanted.contains(&index) {
            state.read.insert(index, read);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::splats::{keep, Splats};
    use super::*;
    use std::time::Instant;

    /// Waits until `ok`, for a few seconds at most.
    fn until(ok: impl Fn() -> bool) -> bool {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(10) {
            if ok() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        false
    }

    /// Only the scenes asked for are read, each once; let go when no
    /// longer asked for; none where none were kept.
    #[test]
    fn only_the_scenes_asked_for_are_read() {
        let dir = jodel_testkit::TempDir::new("story-clouds");
        let pictures = [dir.join("a.png"), dir.join("b.png"), dir.join("c.png")];
        let splats = Splats {
            picture: "h".into(),
            focal_x: 0.96,
            focal_y: 1.68,
            surface: 1,
            means: vec![[0.0, 0.0, 3.0]],
            opacity: vec![0.5],
            scales: vec![[0.01; 3]],
            rotations: vec![[1.0, 0.0, 0.0, 0.0]],
            colours: vec![[1, 2, 3]],
        };
        keep(&pictures[0], &splats).unwrap();
        keep(&pictures[1], &splats).unwrap();
        let clouds = Clouds::of(
            (pictures.iter())
                .map(|p| (p.clone(), "h".to_string()))
                .collect(),
        );
        clouds.want(&[0]);
        assert!(until(|| clouds.get(0).is_some()), "read");
        assert!(clouds.get(1).is_none(), "not asked for");
        clouds.want(&[1, 2]);
        assert!(clouds.get(0).is_none(), "let go");
        assert!(until(|| clouds.get(1).is_some()));
        std::thread::sleep(Duration::from_millis(50));
        assert!(clouds.get(2).is_none(), "none kept");
    }
}
