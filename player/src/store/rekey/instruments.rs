//! The Synth tab's patches as kept before there were themes' folders
//! (`patches/<theme>-<atom>.txt` in the data folder, [`cache::PATCH`]
//! version 1), taken over with the rest and by its rules: each moves, as
//! it is, to its theme's instruments in the user's themes
//! (`themes/<theme>/instruments/<atom>.txt`), across volumes too, which
//! the sound library then takes in ([`crate::themes::migrate`], which
//! reads version 1: [`crate::sounds::from_v1_text`]); one kept under a theme's name before
//! ([`crate::theme::Theme::formerly`]: `spooky-Pop.txt`) to the theme's
//! name now. Where a file is there already (one kept under the name now,
//! which stands, or one kept since), and for a file that is not a theme's
//! patch, it is kept apart in `unmatched/patches/`. Nothing is rewritten
//! or deleted.

use std::path::{Path, PathBuf};

use super::{files_under, Step, UNMATCHED};
use crate::sfx::conductor::Atom;
use crate::store::cache;
use crate::theme::Theme;
use crate::themes::migrate;

/// The old patches' folder, in the data folder.
pub const OLD: &str = "patches";

/// Whether the data folder `data` still has patches kept the old way.
pub fn needed(data: &Path) -> bool {
    data.join(OLD).exists()
}

/// Whose patch the old file `file` is: the theme (and whether under its
/// name now) and the atom its name says, when it reads as a patch of
/// [`cache::PATCH`] version 1 saying the same.
fn whose(file: &Path) -> Option<(&'static Theme, bool, Atom)> {
    let name = file.file_name()?.to_str()?.strip_suffix(".txt")?;
    let (theme_name, atom) = name.rsplit_once('-')?;
    let (theme, atom) = (Theme::named(theme_name)?, Atom::named(atom)?);
    let text = std::fs::read_to_string(file).ok()?;
    let (version, body) = cache::PATCH.open(&text)?;
    let says = body.starts_with(&format!("theme {theme_name}\natom {}\n", atom.name()));
    (version == 1 && says && crate::sounds::from_v1_text(&text, None).is_some()).then_some((
        theme,
        theme.name == theme_name,
        atom,
    ))
}

/// The steps of taking the old patches in `data` over: each to its
/// theme's instruments in the user's themes `themes`, those under the
/// themes' names now first (so they stand), the rest kept apart.
pub fn steps(data: &Path, themes: &Path, steps: &mut Vec<Step>) {
    let old = data.join(OLD);
    let mut moves: Vec<(bool, PathBuf, PathBuf)> = (files_under(&old).into_iter())
        .map(|file| match whose(&file) {
            Some((theme, now, atom)) => {
                let to = (themes.join(theme.name))
                    .join(migrate::OLD)
                    .join(format!("{}.txt", atom.name()));
                (now, file, to)
            }
            None => {
                let rest = file.strip_prefix(data).unwrap_or(&file).to_owned();
                (true, file, data.join(UNMATCHED).join(rest))
            }
        })
        .collect();
    moves.sort_by_key(|(now, file, _)| (!now, file.clone()));
    steps.extend(moves.into_iter().map(|(_, from, to)| Step::Keep(from, to)));
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::super::{run, UNMATCHED};
    use super::*;
    use crate::store::song::{self, Songs};
    use crate::theme::{CLASSIC, HALLOWEEN};
    use crate::themes::Themes;

    /// A patch as version 1 kept it, under `name` for `theme`'s `atom`.
    fn v1(theme: &str, atom: Atom, patch: &jodel_synth::Patch) -> String {
        let body = format!("theme {theme}\natom {}\n{}", atom.name(), patch.to_text());
        format!("jodeldiplom-cache patch 1 by jodeldiplom x\n{body}")
    }

    fn put(path: &Path, text: &str) {
        durable::write_atomic(path, text.as_bytes()).unwrap();
    }

    /// The old patches move to their themes' instruments as they were and
    /// are kept there (one under a theme's name before too); where its
    /// theme's name now has one, and what is not a patch, they are kept
    /// apart. Again: nothing to do.
    #[test]
    fn the_old_patches_move_to_their_themes_instruments() {
        let dir = jodel_testkit::TempDir::new("rekey-instruments");
        let (data, settings) = (dir.join("data"), dir.join("settings"));
        let old = data.join(OLD);
        let mut pop = CLASSIC.patch(Atom::Pop);
        pop.level += 3.0;
        let mut chime = HALLOWEEN.patch(Atom::Chime);
        chime.reverb = 0.9;
        let mut glint = HALLOWEEN.patch(Atom::Glint);
        glint.level -= 2.0;
        let spooky_chime = v1("spooky", Atom::Chime, &CLASSIC.patch(Atom::Chime));
        put(
            &old.join("classic-Pop.txt"),
            &v1("classic", Atom::Pop, &pop),
        );
        put(
            &old.join("halloween-Chime.txt"),
            &v1("halloween", Atom::Chime, &chime),
        );
        put(&old.join("spooky-Chime.txt"), &spooky_chime);
        put(
            &old.join("spooky-Glint.txt"),
            &v1("spooky", Atom::Glint, &glint),
        );
        put(&old.join("classic-Kazoo.txt"), "not a patch");
        put(&old.join("notes/read me.txt"), "mine");
        assert!(super::super::needed(&data, &settings));
        let songs = Songs::open(data.join(song::SONGS));
        run(&data, &settings, &songs, &mut |_, _| {});
        assert!(!old.exists() && !super::super::needed(&data, &settings));
        // The sound library takes them in from there.
        let folder = crate::store::dirs::Data(data.clone());
        assert!(migrate::run(&folder));
        let themes = Themes::over(folder.themes());
        let sounds = crate::sounds::Sounds::over(folder.sounds());
        let patch = |theme: &crate::theme::Theme, atom| {
            crate::themes::roles::patch(&themes, &sounds, theme.name, atom).1
        };
        assert_eq!(patch(&CLASSIC, Atom::Pop), pop);
        assert_eq!(patch(&HALLOWEEN, Atom::Chime), chime);
        assert_eq!(patch(&HALLOWEEN, Atom::Glint), glint);
        assert_eq!(patch(&CLASSIC, Atom::Chime), CLASSIC.patch(Atom::Chime));
        let apart = data.join(UNMATCHED).join(OLD);
        assert_eq!(
            fs::read_to_string(apart.join("spooky-Chime.txt")).unwrap(),
            spooky_chime
        );
        assert_eq!(
            fs::read_to_string(apart.join("classic-Kazoo.txt")).unwrap(),
            "not a patch"
        );
        assert_eq!(
            fs::read_to_string(apart.join("notes/read me.txt")).unwrap(),
            "mine"
        );
        let listing = files_under(&dir);
        run(&data, &settings, &songs, &mut |_, _| {});
        assert_eq!(files_under(&dir), listing);
    }
}
