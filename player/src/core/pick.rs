//! A list to choose one from, searched as it is typed ([`SearchList`]): the
//! Themes tab's (a jingle, an instrument for a swap) and the Synth tab's (a
//! layer). Each tab says what it lists and what a choice does; the keys
//! and the search are here, once.
//!
//! Its keys: `↑` `↓` (`pgup` `pgdn` a few, `home` `end`) through what the
//! search finds, `backspace` takes a character back, `enter` chooses,
//! `esc` clears the search (none typed: closes it). A character typed
//! searches, the keys on the first found.

use super::keymap::Op;

/// The entries `page up` and `page down` step over.
const PAGE: usize = 8;

/// The search of a list open and the entry the keys are on.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SearchList {
    /// The entry the keys are on, among those the search finds (past them,
    /// after a reload: the last, [`SearchList::at`]).
    pub cursor: usize,
    /// The search, as typed.
    pub search: String,
}

/// What a key did to a list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Picked {
    /// The entry at this place among those found chosen.
    Choose(usize),
    /// The list closed, nothing chosen.
    Close,
    /// The key moved the keys or changed the search.
    Handled,
    /// Not a key of the list's.
    NotMine,
}

impl SearchList {
    /// A list with the keys on the entry at `cursor`, nothing typed.
    pub fn on(cursor: usize) -> SearchList {
        SearchList {
            cursor,
            search: String::new(),
        }
    }

    /// The place the keys are on among `n` entries found.
    pub fn at(&self, n: usize) -> usize {
        self.cursor.min(n.saturating_sub(1))
    }

    /// Whether `name` is found by the search (case aside).
    pub fn finds(&self, name: &str) -> bool {
        name.to_lowercase().contains(&self.search.to_lowercase())
    }

    /// What the key `op` does with `found` entries found.
    pub fn key(&mut self, op: Op, found: usize) -> Picked {
        let at = self.at(found);
        let last = found.saturating_sub(1);
        let by = |by: isize| at.saturating_add_signed(by).min(last);
        match op {
            Op::Open | Op::Accept if found == 0 => return Picked::Close,
            Op::Open | Op::Accept => return Picked::Choose(at),
            Op::Back if self.search.is_empty() => return Picked::Close,
            Op::Up => self.cursor = by(-1),
            Op::Down => self.cursor = by(1),
            Op::PageUp => self.cursor = by(-(PAGE as isize)),
            Op::PageDown => self.cursor = by(PAGE as isize),
            Op::Top => self.cursor = 0,
            Op::Bottom => self.cursor = last,
            Op::Erase => {
                self.search.pop();
                self.cursor = 0;
            }
            Op::Back => {
                self.search.clear();
                self.cursor = 0;
            }
            _ => return Picked::NotMine,
        }
        Picked::Handled
    }

    /// `c` typed into the search, the keys on the first it finds.
    pub fn typed(&mut self, c: char) {
        self.search.push(c);
        self.cursor = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The keys move within what is found, the search typed and taken
    /// back puts them on the first, `enter` chooses the one they are on,
    /// `esc` clears the search, then closes.
    #[test]
    fn the_keys_move_search_choose_and_close() {
        let mut l = SearchList::on(2);
        assert_eq!(l.at(2), 1);
        assert_eq!(l.key(Op::Down, 5), Picked::Handled);
        assert_eq!(l.cursor, 3);
        assert_eq!(l.key(Op::PageDown, 5), Picked::Handled);
        assert_eq!(l.cursor, 4);
        assert_eq!(l.key(Op::Top, 5), Picked::Handled);
        l.typed('c');
        assert!(l.finds("Chime") && !l.finds("Bell"));
        assert_eq!(l.key(Op::Down, 3), Picked::Handled);
        assert_eq!(l.key(Op::Accept, 3), Picked::Choose(1));
        assert_eq!(l.key(Op::Accept, 0), Picked::Close);
        assert_eq!(l.key(Op::Back, 3), Picked::Handled);
        assert_eq!(l.search, "");
        assert_eq!(l.key(Op::Back, 3), Picked::Close);
        assert_eq!(l.key(Op::SynthSave, 3), Picked::NotMine);
    }
}
