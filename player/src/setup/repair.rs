//! Models found gone or damaged while the player runs ([`Repair`]).
//!
//! Every model is got by setup, before the player starts; nothing is
//! downloaded while it runs. At its start setup takes a model by its
//! files' lengths and their stamps alone (a stat each, no hashing): a file
//! changed since it was checked, or of another length, is checked or got
//! again then. While the player runs, a model that cannot be read (its
//! file gone, or not read as its format) is told to the repair
//! ([`Unreadable`]); one worker, on a thread of its own, takes the models
//! told one at a time (so the stamps are one writer's): it hashes the
//! model's downloaded files against their built-in checksums (a packed
//! file: reads it back sound), where the data folder is now (a move under
//! way followed: [`crate::store::mover::current`]). A model whole was let
//! down by something else (the GPU, say): nothing is said, and it is not
//! looked at again this run while it stays as it was. One gone or damaged
//! is said on the status line, its wrong files in the data folder removed,
//! and it is not looked at again this run: the next start's setup gets it
//! again.
//!
//! A model's file is read mapped while it loads (`jodel_tensors::Bytes`),
//! and replaced by setup by a rename over it (`durable`), never written in
//! place: a mapping goes on reading the file it mapped. A file that is
//! short is caught before any load maps it (setup's check of every file's
//! length at the start, then the reader's of its header's places). A disk
//! read error under a load's mapping, though (a bad sector, a drive
//! unplugged or a network folder gone), or on Linux and macOS a file
//! truncated in place by another program, ends the process
//! (`EXCEPTION_IN_PAGE_ERROR`, `SIGBUS`): it is not repairable while the
//! player runs.

use std::collections::HashMap;
use std::path::Path;
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use super::{capital, check_need, forget, look, Failure, Lookup, Need, Places, Status, Work};
use crate::store::mover;
use crate::work::Job;

/// What tells the repair of a model that cannot be read, by its path in
/// the store ([`Need::file`]); [`Unreadable::none`] tells nothing (a
/// player without setup: the examples, the tests).
#[derive(Clone, Default)]
pub struct Unreadable(Option<Arc<Repair>>);

impl Unreadable {
    /// One that tells nothing.
    pub fn none() -> Unreadable {
        Unreadable(None)
    }

    /// `made` (the model of `file` read and set up), the repair told of
    /// `file` where it failed.
    pub fn report<T>(&self, file: &str, made: Result<T, String>) -> Result<T, String> {
        if made.is_err() {
            self.told(file);
        }
        made
    }

    /// Whether the model of `file` is at `path`; the repair told of it
    /// where it is gone.
    pub fn present(&self, file: &str, path: &Path) -> bool {
        let there = path.is_file();
        if !there {
            self.told(file);
        }
        there
    }

    fn told(&self, file: &str) {
        if let Some(repair) = &self.0 {
            repair.report(file);
        }
    }
}

/// What the user is told: a line for the status bar, as information or
/// (`Err`) as a failure.
pub type Tell = Box<dyn Fn(Result<String, String>) + Send + Sync>;

/// Where a model told stands this run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum State {
    /// Told the worker, or being checked.
    Busy,
    /// Its files whole: not looked at again while they stay as they are
    /// (stamped).
    Whole,
    /// Gone or damaged (or it could not be checked): said, and left for
    /// the next start's setup.
    Damaged,
}

/// The models setup got, checked while the player runs: what tells it
/// ([`Repair::unreadable`]), and its one worker.
pub struct Repair {
    shared: Arc<Shared>,
    queue: Sender<String>,
}

/// What the repair and its worker share.
struct Shared {
    needs: Vec<Need>,
    /// Where setup looked and put the models at the start (a move since
    /// followed at each check).
    places: Places,
    work: Arc<dyn Work>,
    tell: Mutex<Option<Tell>>,
    states: Mutex<HashMap<String, State>>,
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Repair {
    /// The models `needs`, as setup got them into `places`, checked
    /// through `work`; its worker started.
    pub fn new(needs: Vec<Need>, places: Places, work: Arc<dyn Work>) -> Arc<Repair> {
        let (queue, told) = mpsc::channel::<String>();
        let shared = Arc::new(Shared {
            needs,
            places,
            work,
            tell: Mutex::new(None),
            states: Mutex::new(HashMap::new()),
        });
        let worker = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("repair".into())
            .spawn(move || {
                for file in told {
                    // A check that panics leaves that model alone; the
                    // worker goes on with the next.
                    let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        worker.check(&file)
                    }));
                    let state = checked.unwrap_or_else(|_| {
                        crate::trace::note(format_args!("setup: the check of {file} panicked"));
                        State::Damaged
                    });
                    locked(&worker.states).insert(file, state);
                }
            })
            .expect("a thread for the repair");
        Arc::new(Repair { shared, queue })
    }

    /// What tells the user from now on (until then, the trace alone).
    pub fn tell_to(&self, tell: Tell) {
        *locked(&self.shared.tell) = Some(tell);
    }

    /// What tells it of a model that cannot be read.
    pub fn unreadable(self: &Arc<Self>) -> Unreadable {
        Unreadable(Some(Arc::clone(self)))
    }

    /// The model of `file` told: given to the worker, unless it is with it
    /// already, found damaged, or whole and unchanged since (nothing asked
    /// of the disk but where it was found whole).
    fn report(&self, file: &str) {
        let shared = &self.shared;
        let Some(need) = shared.need(file) else {
            return;
        };
        let was = locked(&shared.states).get(file).copied();
        match was {
            Some(State::Busy | State::Damaged) => return,
            // Read from the disk with no lock held.
            Some(State::Whole) if shared.checked(need) => return,
            Some(State::Whole) | None => {}
        }
        let mut states = locked(&shared.states);
        // Another report came between the two looks: it is that one's.
        if states.get(file).copied() != was {
            return;
        }
        states.insert(file.to_owned(), State::Busy);
        drop(states);
        if self.queue.send(file.to_owned()).is_err() {
            locked(&shared.states).remove(file);
        }
    }

    /// Where the model of `file` stands (tests).
    #[cfg(test)]
    pub(super) fn state(&self, file: &str) -> Option<State> {
        locked(&self.shared.states).get(file).copied()
    }
}

impl Shared {
    fn need(&self, file: &str) -> Option<&Need> {
        self.needs.iter().find(|n| n.file == file)
    }

    /// Where the models are looked for now: a data folder moving, where it
    /// goes.
    fn places_now(&self) -> Places {
        Places {
            look: self.places.look.iter().map(|d| mover::current(d)).collect(),
            store: mover::current(&self.places.store),
        }
    }

    /// Whether `need` is whole and stamped where it is found now.
    fn checked(&self, need: &Need) -> bool {
        matches!(look(need, &self.places_now()), Lookup::Checked(_))
    }

    fn say(&self, line: Result<String, String>) {
        let (Ok(text) | Err(text)) = &line;
        crate::trace::note(format_args!("setup: {text}"));
        if let Some(tell) = locked(&self.tell).as_ref() {
            tell(line);
        }
    }

    /// The model of `file` checked, the user told where it is gone or
    /// damaged; where it stands then.
    fn check(&self, file: &str) -> State {
        let Some(need) = self.need(file) else {
            return State::Whole;
        };
        let title = capital(&need.title);
        match self.whole(need, &self.places_now()) {
            Ok(true) => {
                crate::trace::note(format_args!(
                    "setup: {title} could not be set up, but its files are whole"
                ));
                State::Whole
            }
            Ok(false) => {
                self.say(Err(format!(
                    "{title} is missing or damaged: start the player again and setup gets it \
                     again."
                )));
                State::Damaged
            }
            Err(Failure { what, .. }) => {
                self.say(Err(format!("{title} could not be checked: {what}")));
                State::Damaged
            }
        }
    }

    /// Whether `need`'s files are whole in `places`: its stamps forgotten
    /// and every file hashed (those wrong in the store removed).
    fn whole(&self, need: &Need, places: &Places) -> Result<bool, Failure> {
        let job = Job::new(Status::default(), Arc::new(|| {}));
        let mut teller = job.teller(Duration::from_secs(1));
        let every: Vec<_> = (places.look.iter())
            .flat_map(|d| need.expected(&need.at(d)).into_iter().map(|(p, _)| p))
            .collect();
        forget(&places.store, &every)?;
        match look(need, places) {
            Lookup::Unchecked(at) | Lookup::Checked(at) => {
                check_need(need, &at, places, &*self.work, &mut teller)
            }
            Lookup::Missing => Ok(false),
        }
    }
}
