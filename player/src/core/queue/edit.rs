//! A change the user makes to the queue ([`Edit`]): what it does to the
//! rows, where each row goes, and the engine's command for it.

use std::path::PathBuf;

use jodel_playback::Command;

/// A change the user makes to the queue.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Edit {
    /// These songs after the queue.
    Enqueue(Vec<PathBuf>),
    /// These songs in place of the queue (playback stops), `start` the row
    /// played next.
    Load {
        /// The songs.
        paths: Vec<PathBuf>,
        /// The row played next.
        start: usize,
    },
    /// The song at this row taken out.
    Remove(usize),
    /// The song at row `from` moved to row `to`.
    Move {
        /// Its row now.
        from: usize,
        /// Its row after.
        to: usize,
    },
}

impl Edit {
    /// The change made to `rows`.
    pub(crate) fn apply(&self, rows: &mut Vec<PathBuf>) {
        match self {
            Edit::Enqueue(paths) => rows.extend(paths.iter().cloned()),
            Edit::Load { paths, .. } => rows.clone_from(paths),
            &Edit::Remove(index) => {
                rows.remove(index);
            }
            &Edit::Move { from, to } => {
                let path = rows.remove(from);
                rows.insert(to, path);
            }
        }
    }

    /// Where row `row` is after the change (none: taken out, or the queue
    /// replaced).
    pub(crate) fn row_after(&self, row: usize) -> Option<usize> {
        match *self {
            Edit::Enqueue(_) => Some(row),
            Edit::Load { .. } => None,
            Edit::Remove(index) => (row > index)
                .then(|| row - 1)
                .or((row < index).then_some(row)),
            Edit::Move { from, to } => Some(if row == from {
                to
            } else if from < to && row > from && row <= to {
                row - 1
            } else if to < from && row >= to && row < from {
                row + 1
            } else {
                row
            }),
        }
    }

    /// The row heard after the change, `heard` the one before it, `rows`
    /// how many rows there are after it, as the engine has it: a queue
    /// replaced is heard from its start; the song heard taken out gives way
    /// to the one after it, at its row (none after the last).
    pub(crate) fn heard_after(&self, heard: Option<usize>, rows: usize) -> Option<usize> {
        match *self {
            Edit::Load { start, .. } => (start < rows).then_some(start),
            Edit::Remove(index) if heard == Some(index) => (index < rows).then_some(index),
            _ => heard.and_then(|row| self.row_after(row)),
        }
    }

    /// The engine's command for it.
    pub(crate) fn command(self) -> Command {
        match self {
            Edit::Enqueue(paths) => Command::Enqueue(paths),
            Edit::Load { paths, .. } => Command::Load(paths),
            Edit::Remove(index) => Command::Remove(index),
            Edit::Move { from, to } => Command::Move { from, to },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(names: &str) -> Vec<PathBuf> {
        names
            .chars()
            .map(|c| PathBuf::from(c.to_string()))
            .collect()
    }

    /// Each edit changes the rows as the engine does, and says where every
    /// row went.
    #[test]
    fn an_edit_changes_the_rows_and_says_where_they_went() {
        let cases = [
            (
                Edit::Enqueue(rows("xy")),
                "abcdxy",
                [Some(0), Some(1), Some(2), Some(3)],
            ),
            (Edit::Remove(1), "acd", [Some(0), None, Some(1), Some(2)]),
            (
                Edit::Move { from: 0, to: 2 },
                "bcad",
                [Some(2), Some(0), Some(1), Some(3)],
            ),
            (
                Edit::Move { from: 3, to: 1 },
                "adbc",
                [Some(0), Some(2), Some(3), Some(1)],
            ),
            (
                Edit::Load {
                    paths: rows("xyz"),
                    start: 2,
                },
                "xyz",
                [None; 4],
            ),
        ];
        for (edit, after, went) in cases {
            let mut q = rows("abcd");
            edit.apply(&mut q);
            assert_eq!(q, rows(after), "{edit:?}");
            assert_eq!((0..4).map(|r| edit.row_after(r)).collect::<Vec<_>>(), went);
        }
        let load = |start| Edit::Load {
            paths: rows("xyz"),
            start,
        };
        assert_eq!(load(2).heard_after(Some(1), 3), Some(2));
        assert_eq!(load(5).heard_after(Some(1), 3), None);
        assert_eq!(load(2).heard_after(None, 3), Some(2), "from stopped");
        // The song heard taken out: the next at its row, none after the last.
        assert_eq!(Edit::Remove(1).heard_after(Some(1), 2), Some(1));
        assert_eq!(Edit::Remove(2).heard_after(Some(2), 2), None);
        assert_eq!(Edit::Remove(1).heard_after(Some(3), 3), Some(2));
        assert_eq!(Edit::Enqueue(vec![]).heard_after(None, 4), None);
        assert_eq!(Edit::Remove(1).command(), Command::Remove(1));
    }
}
