//! A theme's moments ([`Book`]): the files of its `moments/` folder,
//! each the first of its layers that reads ([`Book::of`]), the moments
//! inside others found; the built-in themes' as built ([`book`]).

use std::sync::{Arc, LazyLock};

use super::{Moment, Track, FOLDER};
use crate::themes::Themes;
use crate::tiers::Tier;

/// The moment named `name` in `text`, read and checked, its layered
/// instruments found in `theme`'s layers.
fn read(themes: &Themes, theme: &str, name: &str, text: &str) -> Result<Moment, String> {
    let mut m = Moment::read(name, text)?;
    m.find_instruments(|i| crate::themes::instruments::layered(themes, theme, i))?;
    Ok(m)
}

/// A theme's moments, by name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Book {
    /// Every moment.
    pub moments: Vec<Moment>,
}

impl Book {
    /// The book of `files` (each a moment's name and its TOML), its
    /// layered instruments Plain's as built, its moments inside others
    /// found; what is wrong with the first that is.
    pub fn parse<'a>(files: impl IntoIterator<Item = (&'a str, &'a str)>) -> Result<Book, String> {
        let themes = Themes::built_in();
        let mut moments = Vec::new();
        for (name, text) in files {
            let m = read(&themes, crate::themes::PLAIN, name, text)
                .map_err(|e| format!("{FOLDER}/{name}.toml: {e}"))?;
            moments.push(m);
        }
        let mut book = Book { moments };
        book.link().map_err(|(_, e)| e)?;
        Ok(book)
    }

    /// `theme`'s moments in `themes`: each file of its moments' folder,
    /// the first of its layers that reads (one that does not is noted in
    /// the trace, and the one beneath it read); a moment playing one that
    /// is not there, or itself, is noted and left out.
    pub fn of(themes: &Themes, theme: &str) -> Book {
        let mut moments = Vec::new();
        for file in themes.files(theme, FOLDER) {
            let Some(name) = file.strip_suffix(".toml") else {
                continue;
            };
            for layer in themes.layers(theme, &format!("{FOLDER}/{file}")) {
                let text = String::from_utf8_lossy(&layer.bytes);
                match read(themes, theme, name, &text) {
                    Ok(m) => {
                        moments.push(m);
                        break;
                    }
                    Err(e) => crate::trace::note(format_args!(
                        "moments: {}/{FOLDER}/{file} does not read ({e}), the one beneath it is taken",
                        layer.theme
                    )),
                }
            }
        }
        Book::linked(moments)
    }

    /// The book of `moments`, its moments inside others found; a moment
    /// playing one that is not there, or itself, is noted and left out.
    pub fn linked(moments: Vec<Moment>) -> Book {
        let mut book = Book { moments };
        while let Err((bad, e)) = book.link() {
            crate::trace::note(format_args!("moments: {e}, left out"));
            book.moments.remove(bad);
        }
        book
    }

    /// The moments inside others found by their names, none playing
    /// itself (even through others); else the place of the first that
    /// does not, and what is wrong.
    fn link(&mut self) -> Result<(), (usize, String)> {
        let names: Vec<String> = self.moments.iter().map(|m| m.name.clone()).collect();
        for (k, m) in self.moments.iter_mut().enumerate() {
            for t in &mut m.tracks {
                if let Track::Moment(sub) = t {
                    sub.index = (names.iter())
                        .position(|n| *n == sub.moment)
                        .ok_or_else(|| {
                            let e = format!("{FOLDER}/{}.toml: no moment {:?}", m.name, sub.moment);
                            (k, e)
                        })?;
                }
            }
        }
        for start in 0..self.moments.len() {
            let mut seen = vec![start];
            let mut next = vec![start];
            while let Some(k) = next.pop() {
                for t in &self.moments[k].tracks {
                    if let Track::Moment(sub) = t {
                        if sub.index == start {
                            let name = &self.moments[start].name;
                            return Err((start, format!("{FOLDER}/{name}.toml: it plays itself")));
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

    /// The moment at `place`.
    pub fn at(&self, place: usize) -> &Moment {
        &self.moments[place]
    }

    /// The place of the moment named `name`, if there is one.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.moments.iter().position(|m| m.name == name)
    }

    /// The moment named `name`.
    pub fn named(&self, name: &str) -> Option<&Moment> {
        self.find(name).map(|k| self.at(k))
    }

    /// The layers (named tracks) of the moments named `moments` playing at
    /// `tier`, each once, in their order: what a tier switches on in them,
    /// as the Synth tab shows it.
    pub fn layers_at(&self, moments: &[&str], tier: Option<Tier>) -> Vec<&str> {
        let mut names: Vec<&str> = Vec::new();
        for m in moments.iter().filter_map(|m| self.named(m)) {
            for t in (m.tracks().iter()).filter(|t| t.tiers().has(tier)) {
                if let Some(name) = t.name().filter(|n| !names.contains(n)) {
                    names.push(name);
                }
            }
        }
        names
    }
}

/// Every built-in theme's moments ([`crate::theme::THEMES`]' order: by
/// their places), as built: Plain's, unless a theme has its own.
static BUILT_IN: LazyLock<Vec<Arc<Book>>> = LazyLock::new(|| {
    let themes = Themes::built_in();
    (crate::theme::THEMES.iter())
        .map(|t| Arc::new(Book::of(&themes, t.name)))
        .collect()
});

/// The moments of the theme at `place` ([`crate::theme::Theme::place`]) as
/// built (what the game plays in it with none of the user's own:
/// [`crate::core::moment_book`]).
pub fn book(place: usize) -> &'static Book {
    &BUILT_IN[place.min(BUILT_IN.len() - 1)]
}

/// The same, shared (a conductor holds the book it plays).
pub fn shared(place: usize) -> Arc<Book> {
    Arc::clone(&BUILT_IN[place.min(BUILT_IN.len() - 1)])
}
