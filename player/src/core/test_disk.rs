//! The libraries in a folder of their own for the tabs' tests ([`Disk`]),
//! their jobs done as the library's writer does them (the ids written
//! after each, as it does: [`Libraries::write_ids`]).

use super::{update, Action, Effect, Side, State};
use crate::store::library::{Answered, Libraries};

/// The libraries in a folder of their own, their jobs done as the writer
/// does them.
pub(crate) struct Disk {
    _dir: jodel_testkit::TempDir,
    /// The libraries.
    pub libraries: Libraries,
}

impl Disk {
    /// The libraries in a new folder named after `name`.
    pub fn new(name: &str) -> Disk {
        let dir = jodel_testkit::TempDir::new(name);
        let data = crate::store::dirs::Data(dir.join("data"));
        let mut libraries = Libraries::open(&data);
        libraries.note_ids();
        Disk {
            libraries,
            _dir: dir,
        }
    }

    /// The library's jobs among `fx` done, each answered as the writer
    /// answers it (the library read again, with the job and how it went).
    pub fn run(&mut self, state: &mut State, fx: Vec<Effect>) {
        for e in fx {
            if let Effect::Library(job) = e {
                let job = *job;
                let done = job.clone().run(&mut self.libraries);
                self.libraries.note_ids();
                let mut fresh = self.libraries.reloaded();
                fresh.answered = Some(Answered { job, done });
                update(state, Action::LibraryChanged(Box::new(fresh)));
            }
        }
    }

    /// A state showing `side`, over the libraries as they are.
    pub fn state(&self, side: Side) -> State {
        let mut state = State::new("/music".into(), crate::config::Config::default());
        state.side = side;
        let fresh = self.libraries.reloaded();
        update(&mut state, Action::LibraryChanged(Box::new(fresh)));
        state
    }
}
