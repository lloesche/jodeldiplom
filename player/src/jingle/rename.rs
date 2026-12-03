//! A jingle's file as a rename changes it, its remarks kept: the jingle
//! renamed keeps its seed ([`renamed`], through [`Jingle::named`]), and an
//! instrument renamed is renamed in the user's jingles that play it
//! ([`rename_instrument`]). Each changes only the lines it must, and checks
//! the file then reads as the jingle it should be (else it is written
//! anew, its remarks lost, rather than wrong).

use super::{Jingle, Track};
use crate::library::{Library, Origin};

/// `value` as a TOML string.
fn quoted(value: &str) -> String {
    toml::Value::String(value.to_owned()).to_string()
}

/// The jingle file `bytes` as the jingle renamed from `from` to `to`
/// keeps it: its seed kept ([`Jingle::named`]: the old name made its seed
/// where it had none), the line saying so put before its first key.
pub(super) fn renamed(bytes: &[u8], from: &str, to: &str) -> Vec<u8> {
    let Some(text) = std::str::from_utf8(bytes).ok() else {
        return bytes.to_vec();
    };
    let Ok(was) = Jingle::read(from, text) else {
        return bytes.to_vec();
    };
    let named = was.named(to);
    let Some(seed) = named.seed.as_deref().filter(|_| named.seed != was.seed) else {
        return bytes.to_vec();
    };
    let mut out = String::with_capacity(text.len() + seed.len() + 8);
    let mut put = false;
    for line in text.split_inclusive('\n') {
        let code = line.trim_start();
        if !put && !code.is_empty() && !code.starts_with('#') {
            out += &format!("seed = {}\n", quoted(seed));
            put = true;
        }
        out += line;
    }
    match Jingle::read(to, &out) {
        Ok(j) if j == named => out.into_bytes(),
        _ => named.to_toml().into_bytes(),
    }
}

/// `text` (a jingle's file) with the instrument `from` named `to` on the
/// lines that name a track's instruments (`instrument = …`, `instruments =
/// [ … ]`, the array over lines too).
fn instruments_renamed(text: &str, from: &str, to: &str) -> String {
    let (old, new) = (quoted(from), quoted(to));
    let mut inside = false;
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let key = line.split('=').next().unwrap_or("").trim();
        let names = key == "instrument" || key == "instruments";
        if names || inside {
            out += &line.replace(&old, &new);
            if key == "instruments" && line.contains('[') {
                inside = !line.contains(']');
            } else if inside && line.contains(']') {
                inside = false;
            }
        } else {
            out += line;
        }
    }
    out
}

/// Every jingle of the user's in `library` that plays the instrument
/// `from` made to play `to` in its place (the instrument renamed), kept
/// again, its file's remarks kept; the jingles not rewritten (their file
/// could not be written), if any. One whose file does not read plays
/// nothing, and is left as it is.
pub fn rename_instrument(
    library: &mut Library<Jingle>,
    from: &str,
    to: &str,
) -> Result<(), Vec<String>> {
    let mine: Vec<(Jingle, Vec<u8>)> = (library.items().list().into_iter())
        .filter(|e| e.origin != Origin::BuiltIn)
        .filter_map(|e| {
            let j = library.items().split(&e.name).1?;
            let (_, bytes) = library.items().user_bytes(&e.name)?;
            Some((j, bytes))
        })
        .filter(|(j, _)| j.instruments().contains(&from))
        .collect();
    let mut failed = Vec::new();
    for (mut j, bytes) in mine {
        j.edit_tracks(|tracks| {
            for i in tracks.iter_mut().flat_map(Track::instruments_mut) {
                if i == from {
                    to.clone_into(i);
                }
            }
        });
        let text = instruments_renamed(&String::from_utf8_lossy(&bytes), from, to);
        let done = match Jingle::read(&j.name, &text) {
            Ok(read) if read == j => library.save_text(&j.name, &j, text.as_bytes()),
            _ => library.save(&j.name, &j),
        };
        if let Err(e) = done {
            crate::trace::note(format_args!("jingles: {}: {e}", j.name));
            failed.push(j.name);
        }
    }
    match failed.is_empty() {
        true => Ok(()),
        false => Err(failed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DING: &str = "# A ding, of my own.\nlands = \"now\"\n\n[[track]]\n# The bell.\nkind = \"notes\"\ninstrument = \"My Bell\"\nnotes = [{ degree = 1 }]\n\n[[track]]\nkind = \"clink\"\ninstruments = [\n  \"Pop\",\n  \"My Bell\",\n]\ndegrees = [1, 3]\nkeyless = [96, 103]\nthick = 0.5\nwithin = 0.1\n";

    /// A jingle renamed keeps its seed (its old name), its remarks kept;
    /// one with a seed keeps that one, its file as it was.
    #[test]
    fn a_renamed_jingle_keeps_its_seed_and_remarks() {
        let out = String::from_utf8(renamed(DING.as_bytes(), "ding", "dong")).unwrap();
        let (was, now) = (
            Jingle::read("ding", DING).unwrap(),
            Jingle::read("dong", &out).unwrap(),
        );
        assert_eq!(now.seed.as_deref(), Some("ding"));
        assert_eq!(now.key(), was.key(), "it sounds as it did");
        assert!(out.contains("# A ding, of my own.") && out.contains("# The bell."));
        assert_eq!(renamed(out.as_bytes(), "dong", "dung"), out.as_bytes());
    }

    /// An instrument renamed in a jingle's file: on its tracks' lines alone
    /// (an array over lines too), the remarks kept.
    #[test]
    fn an_instrument_is_renamed_on_its_lines_alone() {
        let out = instruments_renamed(DING, "My Bell", "Our Bell");
        let j = Jingle::read("ding", &out).unwrap();
        assert_eq!(j.instruments(), ["Our Bell", "Pop"]);
        assert!(out.contains("# A ding, of my own.") && out.contains("# The bell."));
        assert_eq!(out.replace("Our Bell", "My Bell"), DING);
    }

    /// A jingle of the user's renamed in the library (in case alone, too)
    /// sounds as it did: its seed kept, its remarks kept.
    #[test]
    fn a_jingle_renamed_in_the_library_sounds_as_it_did() {
        let dir = jodel_testkit::TempDir::new("jingle-rename");
        durable::write_atomic(&dir.join("jingles").join("ding.toml"), DING.as_bytes()).unwrap();
        let mut library = Library::<Jingle>::open(dir.join("jingles"));
        let key = Jingle::read("ding", DING).unwrap().key();
        library.rename("ding", "dong", || Ok(())).unwrap();
        library.rename("dong", "Dong", || Ok(())).unwrap();
        let dong = library.items().get("Dong").unwrap();
        assert_eq!((dong.seed.as_deref(), dong.key()), (Some("ding"), key));
        let (_, bytes) = library.items().user_bytes("Dong").unwrap();
        assert!(String::from_utf8(bytes).unwrap().contains("# The bell."));
    }
}
