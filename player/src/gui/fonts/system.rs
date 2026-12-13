//! The installed fonts a missing glyph may come from (Linux): the system's
//! font database, read without a child process once, on a thread of its
//! own as the window starts ([`start`]); a character then takes the first
//! face that has it in the order of [`Rank`], every face of a collection
//! among them ([`font_for`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use ab_glyph::{Font, FontRef};

/// Where an installed face comes in the order a missing character tries
/// them, lowest first, field by field: a text face before a symbol or
/// dingbat one, upright before slanted, the weight nearest regular, the
/// width nearest normal, fixed width before proportional (the cell grid),
/// then by family, file and face, so the order never depends on how the
/// folders were listed.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Rank {
    symbol: bool,
    slanted: bool,
    off_weight: u16,
    off_width: u16,
    proportional: bool,
    family: String,
    file: PathBuf,
    index: u32,
}

impl Rank {
    /// `face`'s, in its file `file`.
    fn of(face: &fontdb::FaceInfo, file: &Path) -> Rank {
        let family = face
            .families
            .first()
            .map(|(name, _)| name.to_lowercase())
            .unwrap_or_default();
        Rank {
            symbol: family.contains("symbol") || family.contains("dingbat"),
            slanted: face.style != fontdb::Style::Normal,
            off_weight: face.weight.0.abs_diff(fontdb::Weight::NORMAL.0),
            off_width: face
                .stretch
                .to_number()
                .abs_diff(fontdb::Stretch::Normal.to_number()),
            proportional: !face.monospaced,
            family,
            file: file.to_path_buf(),
            index: face.index,
        }
    }
}

/// An installed font file and its faces, best first.
struct File {
    /// A face of it: how its data is read ([`fontdb::Database::with_face_data`]).
    id: fontdb::ID,
    path: PathBuf,
    /// Each face's place and index in the file, in the order of [`Rank`].
    faces: Vec<(Rank, u32)>,
}

/// The installed fonts: the database and its files, in the order of each
/// one's best face.
struct System {
    db: fontdb::Database,
    files: Vec<File>,
}

/// The installed fonts, read once: on [`start`]'s thread (a call before it
/// is done waits for it), else at the first call.
fn system() -> &'static System {
    static SYSTEM: OnceLock<System> = OnceLock::new();
    SYSTEM.get_or_init(|| {
        let mut db = fontdb::Database::new();
        db.load_system_fonts();
        let mut by_file: HashMap<PathBuf, File> = HashMap::new();
        for face in db.faces() {
            let (fontdb::Source::File(path) | fontdb::Source::SharedFile(path, _)) = &face.source
            else {
                continue;
            };
            let file = by_file.entry(path.clone()).or_insert_with(|| File {
                id: face.id,
                path: path.clone(),
                faces: Vec::new(),
            });
            file.faces.push((Rank::of(face, path), face.index));
        }
        let mut files: Vec<_> = by_file.into_values().collect();
        for file in &mut files {
            file.faces.sort();
        }
        files.sort_by(|a, b| a.faces[0].cmp(&b.faces[0]));
        System { db, files }
    })
}

/// The file and face, first in the order of [`Rank`] among `files` (in the
/// order of each one's best face), that has what is looked for: `has`
/// gives a file's first face, best first, that has it (one mapping of the
/// file). Files are probed best first and no further than a face found
/// ranks.
fn first_with<'a>(
    files: &'a [File],
    mut has: impl FnMut(&'a File) -> Option<&'a (Rank, u32)>,
) -> Option<(&'a File, u32)> {
    let mut best: Option<(&Rank, &File, u32)> = None;
    for file in files {
        if best.is_some_and(|(rank, ..)| *rank < file.faces[0].0) {
            break;
        }
        if let Some((rank, index)) = has(file) {
            if best.is_none_or(|(b, ..)| rank < b) {
                best = Some((rank, file, *index));
            }
        }
    }
    best.map(|(_, file, index)| (file, index))
}

/// Starts reading the installed fonts on a thread of their own: call it as
/// the window starts, so the first glyph the window's fonts lack does not
/// wait for them on the drawing thread.
pub(crate) fn start() {
    let _ = std::thread::Builder::new()
        .name("system fonts".into())
        .spawn(|| {
            system();
        });
}

/// The installed face that has a glyph for `c`, first in the order of
/// [`Rank`]: its file and index. Each file is mapped once a search, all
/// its faces probed in that mapping, and never kept, so a missing
/// character cannot pin every font; the files are searched best first and
/// no further than a face found ranks. The answer is kept.
pub(super) fn font_for(c: char) -> Option<(PathBuf, u32)> {
    type Found = Option<(PathBuf, u32)>;
    static ASKED: OnceLock<Mutex<HashMap<char, Found>>> = OnceLock::new();
    let asked = ASKED.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(found) = asked.lock().unwrap_or_else(|e| e.into_inner()).get(&c) {
        return found.clone();
    }
    let System { db, files } = system();
    let found = first_with(files, |file| {
        db.with_face_data(file.id, |bytes, _| {
            file.faces.iter().find(|(_, index)| {
                FontRef::try_from_slice_and_index(bytes, *index).is_ok_and(|f| f.glyph_id(c).0 != 0)
            })
        })
        .flatten()
    })
    .map(|(file, index)| (file.path.clone(), index));
    asked
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(c, found.clone());
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use fontdb::Style::{Italic, Normal, Oblique};

    /// A face of `family` in a collection, regular width and proportional
    /// unless changed.
    fn face(family: &str, style: fontdb::Style, weight: u16, index: u32) -> fontdb::FaceInfo {
        fontdb::FaceInfo {
            id: fontdb::ID::dummy(),
            source: fontdb::Source::File(PathBuf::from("/fonts/a.ttc")),
            index,
            families: vec![(family.into(), fontdb::Language::English_UnitedStates)],
            post_script_name: family.into(),
            style,
            weight: fontdb::Weight(weight),
            stretch: fontdb::Stretch::Normal,
            monospaced: false,
        }
    }

    /// The order a missing character tries the faces in: a regular upright
    /// text face first, whatever order the folders listed them in and
    /// wherever it is in its collection; at a weight and slant alike, the
    /// normal width, then fixed width; symbol faces last.
    #[test]
    fn regular_upright_text_faces_come_first() {
        let mono = fontdb::FaceInfo {
            monospaced: true,
            ..face("Noto Sans Mono CJK", Normal, 400, 5)
        };
        let condensed = fontdb::FaceInfo {
            stretch: fontdb::Stretch::Condensed,
            ..face("Noto Sans CJK", Normal, 400, 4)
        };
        let faces = [
            face("Standard Symbols", Normal, 400, 0),
            face("Noto Sans CJK", Normal, 700, 6),
            face("Noto Sans CJK", Italic, 400, 1),
            face("Noto Sans CJK", Oblique, 400, 2),
            condensed,
            face("Noto Sans CJK", Normal, 400, 3),
            mono,
        ];
        let mut ranks: Vec<_> = faces
            .iter()
            .map(|f| Rank::of(f, Path::new("/fonts/a.ttc")))
            .collect();
        ranks.sort();
        let order: Vec<_> = ranks.iter().map(|r| r.index).collect();
        assert_eq!(order, [5, 3, 4, 6, 1, 2, 0]);
    }

    /// A file `name` whose faces rank `places` (lower first; its face `k`
    /// the `k`-th of them), the files then in the order of their best face.
    fn files(of: &[(&str, &[u16])]) -> Vec<File> {
        let mut files: Vec<_> = of
            .iter()
            .map(|&(name, places)| {
                let mut faces: Vec<_> = (0u32..)
                    .zip(places)
                    .map(|(index, &place)| {
                        let rank = Rank {
                            off_weight: place,
                            ..Rank::of(&face("Sans", Normal, 400, index), Path::new(name))
                        };
                        (rank, index)
                    })
                    .collect();
                faces.sort();
                File {
                    id: fontdb::ID::dummy(),
                    path: PathBuf::from(name),
                    faces,
                }
            })
            .collect();
        files.sort_by(|a, b| a.faces[0].cmp(&b.faces[0]));
        files
    }

    /// The search that stops early finds the face a full scan of every
    /// face finds, for every set of faces that have the glyph, and probes
    /// fewer files where a face found ranks before the rest.
    #[test]
    fn the_early_stop_finds_what_a_full_scan_finds() {
        let all = files(&[("/a.ttc", &[1, 9]), ("/b.ttf", &[2]), ("/c.ttc", &[3, 4])]);
        let faces: Vec<(&File, &(Rank, u32))> = all
            .iter()
            .flat_map(|f| f.faces.iter().map(move |face| (f, face)))
            .collect();
        let mut stopped_early = false;
        for set in 0u32..1 << faces.len() {
            let has = |file: &File, face: &(Rank, u32)| {
                let k = faces
                    .iter()
                    .position(|(f, x)| f.path == file.path && x.1 == face.1);
                k.is_some_and(|k| set & 1 << k != 0)
            };
            let full = faces
                .iter()
                .filter(|&&(f, x)| has(f, x))
                .min_by(|a, b| a.1.cmp(b.1))
                .map(|(f, x)| (f.path.clone(), x.1));
            let mut probed = 0;
            let found = first_with(&all, |file| {
                probed += 1;
                file.faces.iter().find(|face| has(file, face))
            })
            .map(|(f, index)| (f.path.clone(), index));
            assert_eq!(found, full, "faces with the glyph: {set:#b}");
            stopped_early |= probed < all.len();
        }
        assert!(stopped_early);
        // Only /b.ttf's face and /a.ttc's second: /b.ttf's, after probing
        // /a.ttc and /b.ttf, never /c.ttc.
        let mut probed = Vec::new();
        let found = first_with(&all, |file| {
            probed.push(file.path.clone());
            file.faces
                .iter()
                .find(|face| face.0.off_weight == 2 || face.0.off_weight == 9)
        });
        assert_eq!(
            found.map(|(f, i)| (f.path.clone(), i)),
            Some(("/b.ttf".into(), 0))
        );
        assert_eq!(probed, [PathBuf::from("/a.ttc"), PathBuf::from("/b.ttf")]);
    }
}
