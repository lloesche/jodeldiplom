//! The jingle each of the game's events plays in a theme: its
//! `events.toml` ([`FILE`], read through its layers: [`super::table`]), an
//! event a line:
//!
//! ```toml
//! points-good = "chime-good"
//! ```
//!
//! An event no theme maps plays the jingle named like it, and none where
//! there is no such jingle (it is silent). The first line whose jingle
//! there is is taken ([`resolve`]); one naming a jingle there is none of is
//! passed over (and noted). The events are the conductor's
//! ([`crate::sfx::conductor::events`]); the jingles the library's, one for
//! every theme ([`crate::jingle`]). Plain maps the events whose built-in
//! jingle is another's (the diploma's points play the phrases' chimes, the
//! rungs that sound alike one jingle); every built-in theme is based on
//! it. The user's file of a theme holds the user's lines alone ([`set`]).

use std::io;
use std::path::Path;

use super::table::{self, Maps, Resolved};
use super::Themes;
use crate::jingle::Shelf;

/// A theme's file of events.
pub const FILE: &str = "events.toml";

/// `theme`'s events in `themes`.
pub fn maps(themes: &Themes, theme: &str) -> Maps {
    Maps::of(themes, theme, FILE)
}

/// The jingle the event `event` plays in `maps`' theme, of those in
/// `shelf` (not found: it is silent).
pub fn resolve(maps: &Maps, shelf: &Shelf, event: &str) -> Resolved {
    maps.resolve(event, |jingle| shelf.entry(jingle).is_some())
}

/// Maps `event` to `jingle` in the user's file of `theme` in the user's
/// themes' folder `user`; `None` takes the user's line away (the one
/// beneath stands: the built-in theme's, a base's, or the jingle named
/// like the event).
pub fn set(user: &Path, theme: &str, event: &str, jingle: Option<&str>) -> io::Result<()> {
    table::set(user, theme, FILE, event, jingle)
}

/// Every event mapped to the jingle `from` in the user's themes in `user`
/// mapped to `to` (the jingle renamed); the themes whose file did not read
/// or could not be written, if any.
pub fn rename(user: &Path, from: &str, to: &str) -> Result<(), Vec<String>> {
    table::rename_value(user, FILE, from, to)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jingle::Jingles;
    use crate::sfx::conductor::events::EventId;

    /// The built-in themes' table walk: every event an built-in theme maps
    /// names a jingle there is, every jingle's instruments are instruments
    /// there are, every swap's instrument too; an event no line maps plays
    /// the jingle named like it; the events silent are the ones a rung
    /// below where a sound starts.
    #[test]
    fn every_built_in_event_plays_a_jingle_there_is() {
        let themes = Themes::built_in();
        let jingles = Shelf::of(&Jingles::built_in());
        let instruments =
            crate::instruments::Shelf::of(&crate::instruments::Instruments::built_in());
        let set = crate::jingle::built_in();
        for j in &set.jingles {
            for i in j.instruments() {
                assert!(instruments.entry(i).is_some(), "{}: {i}", j.name);
            }
        }
        let mut silent = Vec::new();
        for theme in themes.names() {
            let maps = maps(&themes, &theme);
            for key in maps.keys() {
                assert!(EventId::named(&key).is_some(), "{theme}: no event {key}");
            }
            for jingle in maps.values() {
                assert!(
                    jingles.entry(&jingle).is_some(),
                    "{theme}: no jingle {jingle}"
                );
            }
            let swaps = super::super::swaps::maps(&themes, &theme);
            for to in swaps.values().into_iter().chain(swaps.keys()) {
                assert!(
                    instruments.entry(&to).is_some(),
                    "{theme}: no instrument {to}"
                );
            }
            for event in EventId::all() {
                let r = resolve(&maps, &jingles, event.name());
                assert!(r.passed.is_empty(), "{theme}: {}", event.name());
                if !r.found {
                    silent.push(event.name());
                }
            }
        }
        silent.sort_unstable();
        silent.dedup();
        assert_eq!(
            silent,
            [
                "riser-x2",
                "riser-x4",
                "riser-x8",
                "shimmer",
                "shimmer-x2",
                "shimmer-x4",
                "shimmer-x8",
                "trail",
                "trail-x16",
                "trail-x2",
                "trail-x4",
                "trail-x8"
            ]
        );
        assert_eq!(
            resolve(&maps(&themes, "winter"), &jingles, "zap").value,
            "zap"
        );
        let points = resolve(&maps(&themes, "winter"), &jingles, "points-good");
        assert_eq!(points.value, "chime-good");
        assert!(matches!(points.from, table::Mapped::Base { .. }));
    }

    /// The user's line maps an event of a theme of theirs to a jingle (one
    /// there is none of passed over for the one beneath), and taken away
    /// the built-in line stands again; a jingle renamed takes its lines
    /// along.
    #[test]
    fn a_user_s_line_maps_an_event_and_follows_a_rename() {
        let dir = jodel_testkit::TempDir::new("events-set");
        let user = dir.join("themes");
        let jingles = Shelf::of(&Jingles::built_in());
        set(&user, "winter", "points-good", Some("chime-diva")).unwrap();
        set(&user, "winter", "zap", Some("Nowhere")).unwrap();
        let themes = Themes::over(&user);
        let m = maps(&themes, "winter");
        let points = resolve(&m, &jingles, "points-good");
        assert_eq!(points.value, "chime-diva");
        assert!(points.user_mapped());
        let zap = resolve(&m, &jingles, "zap");
        assert_eq!((zap.value.as_str(), zap.passed.len()), ("zap", 1));
        assert!(zap.user_mapped());
        rename(&user, "chime-diva", "My Chime").unwrap();
        let m = maps(&Themes::over(&user), "winter");
        assert_eq!(m.mappings("points-good")[0].value, "My Chime");
        set(&user, "winter", "points-good", None).unwrap();
        set(&user, "winter", "zap", None).unwrap();
        let m = maps(&Themes::over(&user), "winter");
        assert_eq!(resolve(&m, &jingles, "points-good").value, "chime-good");
        assert!(set(&user, "nowhere", "zap", Some("zap")).is_err());
    }
}
