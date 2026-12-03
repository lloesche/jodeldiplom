//! The jingles put together to be played ([`JingleSet`]): each by its
//! place, the jingles inside others found by their names, none playing
//! itself; the built-in ones as built ([`built_in`]).

use std::sync::{Arc, LazyLock};

use super::{Jingle, Jingles, Track};

/// Jingles to play, by name, the ones inside others found.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JingleSet {
    /// Every jingle.
    pub jingles: Vec<Jingle>,
}

impl JingleSet {
    /// The set of `jingles` (each a name and its TOML), checked strictly:
    /// what is wrong with the first that is wrong.
    pub fn parse<'a>(
        files: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> Result<JingleSet, String> {
        let mut jingles = Vec::new();
        for (name, text) in files {
            jingles.push(Jingle::read(name, text).map_err(|e| format!("{name}.toml: {e}"))?);
        }
        let mut set = JingleSet { jingles };
        set.link().map_err(|(_, e)| e)?;
        Ok(set)
    }

    /// The set of every jingle of `library` (each as it stands; one that
    /// does not read is noted and left out).
    pub fn of(library: &Jingles) -> JingleSet {
        let jingles = (library.list().into_iter())
            .filter_map(|e| library.get(&e.name))
            .collect();
        JingleSet::linked(jingles)
    }

    /// The set of `jingles`, the ones inside others found; one playing one
    /// that is not there, or itself, is noted and left out.
    pub fn linked(jingles: Vec<Jingle>) -> JingleSet {
        let mut set = JingleSet { jingles };
        while let Err((bad, e)) = set.link() {
            crate::trace::note(format_args!("jingles: {e}, left out"));
            set.jingles.remove(bad);
        }
        set
    }

    /// The jingles inside others found by their names, none playing itself
    /// (even through others); else the place of the first that does not,
    /// and what is wrong.
    fn link(&mut self) -> Result<(), (usize, String)> {
        let names: Vec<String> = self.jingles.iter().map(|j| j.name.clone()).collect();
        for (k, j) in self.jingles.iter_mut().enumerate() {
            for t in &mut j.tracks {
                if let Track::Jingle(sub) = t {
                    sub.index = (names.iter())
                        .position(|n| *n == sub.jingle)
                        .ok_or_else(|| {
                            (k, format!("{}.toml: no jingle {:?}", j.name, sub.jingle))
                        })?;
                }
            }
        }
        for start in 0..self.jingles.len() {
            let mut seen = vec![start];
            let mut next = vec![start];
            while let Some(k) = next.pop() {
                for t in &self.jingles[k].tracks {
                    if let Track::Jingle(sub) = t {
                        if sub.index == start {
                            let name = &self.jingles[start].name;
                            return Err((start, format!("{name}.toml: it plays itself")));
                        }
                        if !seen.contains(&sub.index) {
                            seen.push(sub.index);
                            next.push(sub.index);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The jingle at `place`.
    pub fn at(&self, place: usize) -> &Jingle {
        &self.jingles[place]
    }

    /// The place of the jingle named `name`, if there is one.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.jingles.iter().position(|j| j.name == name)
    }

    /// The jingle named `name`.
    pub fn named(&self, name: &str) -> Option<&Jingle> {
        self.find(name).map(|k| self.at(k))
    }

    /// The places of the jingle at `place` and of every one it plays
    /// inside it (and they inside them), each once, it first.
    pub fn played_from(&self, place: usize) -> Vec<usize> {
        let mut seen = vec![place];
        let mut k = 0;
        while k < seen.len() {
            for t in &self.jingles[seen[k]].tracks {
                if let Track::Jingle(sub) = t {
                    if !seen.contains(&sub.index) {
                        seen.push(sub.index);
                    }
                }
            }
            k += 1;
        }
        seen
    }
}

/// The built-in jingles as built, put together once.
static BUILT_IN: LazyLock<Arc<JingleSet>> =
    LazyLock::new(|| Arc::new(JingleSet::of(&Jingles::built_in())));

/// The built-in jingles as built (what the game plays with none of the
/// user's own), shared.
pub fn built_in() -> Arc<JingleSet> {
    Arc::clone(&BUILT_IN)
}
