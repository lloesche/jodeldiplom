//! A story's scenes' Gaussians, read as the backdrop comes to them
//! ([`Clouds`]): one scene's at a time, the next's asked for a little
//! before its cut, or the one showing's just after a start or a seek into
//! it; read and made ready ([`super::cloud::cloud`]) on a thread of the
//! story's own; the one before let go (the scene showing keeps what it
//! was given).
//!
//! The story worker keeps a picture's Gaussians (`<picture>.sharp`,
//! `<picture>.infinisplat`) as it prepares a song, and tells
//! [`super::PlayingStory::on_drawn`] once all of the song's are kept.
//! That reads the story again, and the same story (the
//! same id) is kept as it is, with what it has read and sent over. Each
//! scene's file is looked for only when its cut comes near, so Gaussians
//! kept while a song plays show in the scenes still to come. Each is read
//! with its limits where they are measured ([`super::limits`]).

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use super::cloud::{cloud, Cloud};
use super::splats::{Maker, Splats};
use crate::work::outbox::Outbox;

/// What a story's thread shares with it: the scene asked for, what was
/// read for it (none: none kept), whether the thread runs, whether the
/// story is gone.
#[derive(Default)]
struct State {
    wanted: Option<usize>,
    read: Option<(usize, Option<Arc<Cloud>>)>,
    running: bool,
    closed: bool,
}

impl State {
    /// The scene asked for and not read yet.
    fn unread(&self) -> Option<usize> {
        let wanted = self.wanted?;
        self.read
            .as_ref()
            .is_none_or(|(i, _)| *i != wanted)
            .then_some(wanted)
    }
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
/// picture and the picture's hash), and what is read.
pub struct Clouds {
    /// Whose Gaussians.
    maker: Maker,
    sources: Vec<(PathBuf, String)>,
    shared: Arc<Shared>,
    /// The song and where to tell of Gaussians found broken.
    told: Option<(PathBuf, Outbox)>,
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
        self.maker == other.maker && self.sources == other.sources
    }
}

impl Drop for Clouds {
    fn drop(&mut self) {
        self.shared.state().closed = true;
        self.shared.wake.notify_all();
    }
}

impl Clouds {
    /// The Gaussians `maker` made of scenes whose pictures are `sources`
    /// (each its file and its hash).
    pub fn of(maker: Maker, sources: Vec<(PathBuf, String)>) -> Clouds {
        Clouds {
            maker,
            sources,
            shared: Arc::default(),
            told: None,
        }
    }

    /// With Gaussians found broken as they are read (made for their picture,
    /// as their head says, but not whole) removed and told to `outbox`, for
    /// the song at `path` ([`crate::work::status::corrupt`]).
    pub fn telling(mut self, path: PathBuf, outbox: Outbox) -> Clouds {
        self.told = Some((path, outbox));
        self
    }

    /// Scene `wanted` read where it is not yet (on the story's thread,
    /// started the first time), any other let go.
    pub fn want(&self, wanted: Option<usize>) {
        let mut state = self.shared.state();
        if state.wanted == wanted {
            return;
        }
        state.wanted = wanted;
        if state.read.as_ref().is_some_and(|(i, _)| Some(*i) != wanted) {
            state.read = None;
        }
        if !state.running && wanted.is_some_and(|i| i < self.sources.len()) {
            let (maker, sources) = (self.maker, self.sources.clone());
            let shared = Arc::clone(&self.shared);
            let told = self.told.clone();
            let started = std::thread::Builder::new()
                .name("story gaussians".into())
                .spawn(move || work(&shared, maker, &sources, told.as_ref()));
            match started {
                Ok(_) => state.running = true,
                // Drawn as pictures.
                Err(e) => crate::trace::note(format_args!("scenes: no thread for Gaussians: {e}")),
            }
        }
        self.shared.wake.notify_all();
    }

    /// Scene `index`'s Gaussians, where read (none: not kept, not read
    /// yet, or not asked for).
    pub fn get(&self, index: usize) -> Option<Arc<Cloud>> {
        self.read_as(index).flatten()
    }

    /// What scene `index`'s Gaussians were read as: none while not read yet
    /// (or not asked for), `Some(None)` where none are kept.
    pub fn read_as(&self, index: usize) -> Option<Option<Arc<Cloud>>> {
        let state = self.shared.state();
        let (i, cloud) = state.read.as_ref()?;
        (*i == index).then(|| cloud.clone())
    }

    /// Whose Gaussians they are.
    pub fn maker(&self) -> Maker {
        self.maker
    }

    /// The scene asked for (for the tests).
    #[cfg(test)]
    pub fn wanted(&self) -> Option<usize> {
        self.shared.state().wanted
    }

    /// Scene `index`'s Gaussians are `cloud`, as if read (for the tests).
    #[cfg(test)]
    pub fn put(&self, index: usize, cloud: Option<Arc<Cloud>>) {
        self.shared.state().read = Some((index, cloud));
    }
}

/// The story's thread: the scene asked for read where it is not (as the
/// backdrop draws it), until the story is gone.
fn work(
    shared: &Shared,
    maker: Maker,
    sources: &[(PathBuf, String)],
    told: Option<&(PathBuf, Outbox)>,
) {
    loop {
        let index = {
            let state = shared.state();
            let state = (shared.wake)
                .wait_while(state, |s| !s.closed && s.unread().is_none())
                .unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return;
            }
            state.unread()
        };
        let Some((picture, hash)) = index.and_then(|i| sources.get(i)) else {
            // Not a scene of the story: none.
            let mut state = shared.state();
            state.read = state.wanted.map(|i| (i, None));
            continue;
        };
        // With the limits measured of them, where kept. Kept for this
        // picture (their head says so) but not read whole: broken. One that
        // cannot be read now is not.
        let read = maker.read(picture, hash);
        if let (Ok(None), Some((path, outbox))) = (&read, told) {
            let folder = picture.parent().and_then(Path::parent);
            if let (Ok(true), Some(folder)) = (maker.made(picture, hash), folder) {
                let file = maker.file(picture);
                let broken = crate::work::status::Broken::Member(maker.piece(), &file);
                crate::work::status::corrupt(folder, path, broken, outbox);
            }
        }
        let read = (read.ok().flatten())
            .map(|s| as_drawn(maker, s))
            .and_then(|s| cloud(&s))
            .map(|c| Cloud {
                limits: super::limits::kept(maker, picture, hash),
                ..c
            })
            .map(Arc::new);
        let mut state = shared.state();
        if let Some(index) = index.filter(|&i| state.wanted == Some(i)) {
            state.read = Some((index, read));
        }
    }
}

/// `s`, `maker`'s Gaussians, as the backdrop draws them: InfiniSplat's
/// tighter ([`super::tighter`]), SHARP's as kept.
fn as_drawn(maker: Maker, s: Splats) -> Splats {
    match maker {
        Maker::InfiniSplat => super::tighter::tighter(s),
        Maker::Sharp => s,
    }
}

/// `s`, `maker`'s Gaussians (in memory), as the backdrop draws them
/// ([`as_drawn`]): InfiniSplat's tighter, SHARP's as they are.
pub fn drawn_of(maker: Maker, s: &Splats) -> Cow<'_, Splats> {
    match maker {
        Maker::InfiniSplat => Cow::Owned(super::tighter::tighter(s.clone())),
        Maker::Sharp => Cow::Borrowed(s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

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

    /// Only the scene asked for is read; let go when another is; none
    /// where none were kept; the thread ends with its story.
    #[test]
    fn only_the_scene_asked_for_is_read() {
        let dir = jodel_testkit::TempDir::new("story-clouds");
        let pictures = [dir.join("a.png"), dir.join("b.png"), dir.join("c.png")];
        let splats = Splats {
            picture: "h".into(),
            focal_x: 0.96,
            focal_y: 1.68,
            surface: 1,
            grid: (4, 4),
            means: vec![[0.0, 0.0, 3.0]],
            opacity: vec![0.5],
            scales: vec![[0.01; 3]],
            rotations: vec![[1.0, 0.0, 0.0, 0.0]],
            colours: vec![[1, 2, 3]],
        };
        let maker = Maker::Sharp;
        maker.keep(&pictures[0], &splats).unwrap();
        maker.keep(&pictures[1], &splats).unwrap();
        let clouds = Clouds::of(
            maker,
            (pictures.iter())
                .map(|p| (p.clone(), "h".to_string()))
                .collect(),
        );
        clouds.want(Some(0));
        assert!(until(|| clouds.get(0).is_some()), "read");
        assert!(clouds.get(1).is_none(), "not asked for");
        clouds.want(Some(1));
        assert!(clouds.get(0).is_none(), "let go");
        assert!(until(|| clouds.get(1).is_some()));
        clouds.want(Some(2));
        let shared = Arc::downgrade(&clouds.shared);
        assert!(until(|| clouds.shared.state().read.is_some()));
        assert!(clouds.get(2).is_none(), "none kept");
        drop(clouds);
        assert!(until(|| shared.strong_count() == 0), "the thread ended");
    }
}
