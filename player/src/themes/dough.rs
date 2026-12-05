//! A theme's dough as data (`dough.toml`, [`FILE`]): the pairs of doughs
//! its songs take, each with its confetti chips (`[[pair]]`), and its
//! mix-ins (`[sparkle]`, `[confetti]`), read through the theme's layers
//! ([`look`]): the pairs whole from the first layer that lists any that
//! read, each mix-in's key from the first layer where it reads (the
//! user's file over the built-in theme's, over its base's, up its chain,
//! and last the built-in Plain's). Plain's built-in file is the only place
//! the defaults are written: it says every key, so every key reads from
//! some layer, and a theme lists only what it changes. A value that does
//! not read, or reads out of its range, is noted in the trace and passed
//! over (the layer beneath it stands); so is a pair without both its
//! doughs or without a chip that reads.

use std::borrow::Cow;
use std::sync::LazyLock;

use super::{built_in_file, Source, Themes, PLAIN};
use crate::dough::colour::parse_hex;
use crate::dough::{Confetti, Look, Pair, Sparkle, Srgb, CHIPS};
use crate::tiers::Tier;

/// The file a theme's dough is in.
pub const FILE: &str = "dough.toml";

/// The built-in themes' looks, read once each.
static BUILT_IN: LazyLock<Vec<(String, Look)>> = LazyLock::new(|| {
    let themes = Themes::built_in();
    (themes.names().into_iter())
        .map(|name| {
            let l = look(&themes, &name);
            (name, l)
        })
        .collect()
});

/// The built-in theme `theme`'s dough (one not built in: Plain's).
pub fn built_in(theme: &str) -> &'static Look {
    let find = |name: &str| BUILT_IN.iter().find(|(n, _)| n == name).map(|(_, l)| l);
    find(theme)
        .or_else(|| find(PLAIN))
        .expect("the built-in Plain theme has its dough")
}

/// One layer's file, read: its table (one that does not read: none, noted).
fn table(theme: &str, bytes: &[u8]) -> Option<toml::Table> {
    let text = std::str::from_utf8(bytes).map_err(|e| e.to_string());
    match text.and_then(|t| toml::from_str::<toml::Table>(t).map_err(|e| e.to_string())) {
        Ok(t) => Some(t),
        Err(e) => {
            crate::trace::note(format_args!("themes: {theme}/{FILE} does not read: {e}"));
            None
        }
    }
}

/// `theme`'s dough in `themes`, through its layers, the built-in Plain's
/// file last.
///
/// # Panics
///
/// If the built-in Plain's file leaves a key out or a value of it does not
/// read (a test holds it whole).
pub fn look(themes: &Themes, theme: &str) -> Look {
    let plain = built_in_file(PLAIN, FILE).expect("the built-in Plain theme has its dough");
    let mut files = themes.layers(theme, FILE);
    files.push(super::Layer {
        theme: PLAIN.to_owned(),
        source: Source::BuiltIn,
        bytes: Cow::Borrowed(plain),
    });
    let layers: Vec<(String, toml::Table)> = (files.into_iter())
        .filter_map(|l| table(&l.theme, &l.bytes).map(|t| (l.theme, t)))
        .collect();
    let said = "the built-in Plain's dough.toml says every key, each as it reads";
    let pairs = (layers.iter())
        .find_map(|(theme, t)| t.get("pair").and_then(|v| pairs(theme, v)))
        .expect(said);
    let flag = |section: &str, name: &str| {
        read(&layers, (section, name), toml::Value::as_bool).expect(said)
    };
    let within =
        |lo: f32, hi: f32| move |v: &toml::Value| number_of(v).filter(|x| (lo..=hi).contains(x));
    let number = |section: &str, name: &str, (lo, hi): (f32, f32)| {
        read(&layers, (section, name), within(lo, hi)).expect(said)
    };
    let tiers = read(&layers, ("sparkle", "tiers"), |v| {
        let all: Option<Vec<f32>> = v.as_array()?.iter().map(within(0.0, 1.0)).collect();
        <[f32; Tier::COUNT]>::try_from(all?).ok()
    })
    .expect(said);
    let full_at = read(&layers, ("confetti", "full_at"), |v| {
        v.as_integer().filter(|n| (1..=1000).contains(n))
    })
    .expect(said);
    Look {
        pairs,
        sparkle: Sparkle {
            on: flag("sparkle", "on"),
            tiers,
            tint: number("sparkle", "tint", (0.0, 1.0)),
            twinkle: number("sparkle", "twinkle", (0.0, 1.0)),
            size: number("sparkle", "size", (0.2, 4.0)),
        },
        confetti: Confetti {
            on: flag("confetti", "on"),
            full_at: full_at as u32,
            under: number("confetti", "under", (0.0, 1.0)),
            size: number("confetti", "size", (0.01, 0.3)),
        },
    }
}

/// The key `name` of the table `section`, as `with` reads it, from the
/// first of `layers` (each its theme and its table) where it reads; each
/// value before it that does not read (or is out of its range) noted and
/// passed over.
fn read<T>(
    layers: &[(String, toml::Table)],
    (section, name): (&str, &str),
    with: impl Fn(&toml::Value) -> Option<T>,
) -> Option<T> {
    layers.iter().find_map(|(theme, t)| {
        let v = t.get(section)?.as_table()?.get(name)?;
        let got = with(v);
        if got.is_none() {
            crate::trace::note(format_args!(
                "themes: {theme}/{FILE}: [{section}] {name} = {v} does not read: passed over"
            ));
        }
        got
    })
}

/// A TOML number (an integer or a float) as an `f32`.
fn number_of(v: &toml::Value) -> Option<f32> {
    v.as_float()
        .map(|f| f as f32)
        .or_else(|| v.as_integer().map(|i| i as f32))
}

/// The pairs `theme`'s file lists (`[[pair]]`), each that reads: its
/// background dough (`unsung`), its pushed dough (`pushed`), its chips
/// (`chips`, the first [`CHIPS`] that read, one at least); none where none
/// reads.
fn pairs(theme: &str, v: &toml::Value) -> Option<Vec<Pair>> {
    let colour = |v: Option<&toml::Value>| v.and_then(|v| v.as_str()).and_then(parse_hex);
    let list: Vec<Pair> = (v.as_array()?.iter())
        .filter_map(|p| {
            let t = p.as_table()?;
            let pair = (colour(t.get("unsung")), colour(t.get("pushed")));
            let (Some(unsung), Some(pushed)) = pair else {
                crate::trace::note(format_args!(
                    "themes: {theme}/{FILE}: a pair without its two doughs: passed over"
                ));
                return None;
            };
            let chips: Vec<Srgb> = (t.get("chips").and_then(|c| c.as_array()))
                .map(|c| {
                    c.iter()
                        .filter_map(|v| colour(Some(v)))
                        .take(CHIPS)
                        .collect()
                })
                .unwrap_or_default();
            if chips.is_empty() {
                crate::trace::note(format_args!(
                    "themes: {theme}/{FILE}: a pair without a chip that reads: passed over"
                ));
                return None;
            }
            Some(Pair {
                unsung,
                pushed,
                chips,
            })
        })
        .collect();
    (!list.is_empty()).then_some(list)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::dough::chip_rule;
    use crate::dough::colour::hex;
    use crate::themes::user_file;

    /// Every built-in theme's dough: its pairs as its sheet lists them (as
    /// many, each keeping the chip rule), its felt apart from its doughs;
    /// Plain and Classic Classic's pairs, their default look's words
    /// classic yellow; the made doughs where they belong.
    #[test]
    fn every_theme_has_its_pairs() {
        let counts = [
            ("plain", 10),
            ("classic", 10),
            ("halloween", 9),
            ("winter", 9),
            ("spring", 10),
            ("summer", 10),
            ("fall", 8),
        ];
        for (name, n) in counts {
            let l = built_in(name);
            assert_eq!(l.pairs.len(), n, "{name}");
            for (i, p) in l.pairs.iter().enumerate() {
                let breaches = chip_rule(p);
                assert!(breaches.is_empty(), "{name} pair {i}: {breaches:?}");
            }
        }
        assert_eq!(built_in("plain"), built_in("classic"));
        assert_eq!(built_in("classic").default_pair().unsung, hex(0xFFE805));
        assert_eq!(built_in("fabulous"), built_in("plain"));
        let has = |theme: &str, c: u32| {
            (built_in(theme).pairs.iter()).any(|p| p.unsung == hex(c) || p.pushed == hex(c))
        };
        assert!(has("halloween", 0xA4E03A), "slime lime");
        assert!(has("winter", 0xD9AE3A), "gold");
        assert!(has("spring", 0x93C83E), "new-leaf green");
        assert!(has("fall", 0xC9A227), "mustard");
        // Each theme's doughs stand apart from its own felt.
        for t in crate::theme::THEMES {
            let panel = t.ui.panel;
            let felt = [panel.r, panel.g, panel.b];
            for p in &built_in(t.name).pairs {
                for d in [p.unsung, p.pushed] {
                    assert!(
                        crate::dough::colour::delta_e(d, felt) >= 15.0,
                        "{}: {d:?}",
                        t.name
                    );
                }
            }
        }
    }

    /// The mix-ins: on in every theme, none at Good, denser up the tiers,
    /// Winter's denser than Classic's; confetti at its most by a long
    /// streak.
    #[test]
    fn the_mix_ins_are_as_the_themes_say() {
        for t in crate::theme::THEMES {
            let l = built_in(t.name);
            assert!(l.sparkle.on && l.confetti.on, "{}", t.name);
            assert_eq!(l.sparkle.at(Some(Tier::ALL[0])), 0.0, "{}", t.name);
            assert!(l.sparkle.tiers.is_sorted(), "{}", t.name);
            assert_eq!(l.sparkle.at(Some(Tier::TOP)), 1.0, "{}", t.name);
            assert!((l.sparkle.tint - 0.12).abs() < 1e-6);
        }
        let (w, c) = (built_in("winter"), built_in("classic"));
        assert!(w.sparkle.tiers[1] > c.sparkle.tiers[1]);
    }

    /// The user's file stands over the built-in one key by key: its pairs
    /// whole, its sparkles' density alone (the rest the theme's); a value
    /// that does not read passed over; a user's theme on Fall takes Fall's.
    #[test]
    fn the_user_s_dough_stands_over_the_built_in_one() {
        let dir = jodel_testkit::TempDir::new("themes-dough");
        let user = dir.join("themes");
        let put = |theme: &str, path: &str, text: &str| {
            durable::write_atomic(&user_file(&user, theme, path).unwrap(), text.as_bytes())
                .unwrap();
        };
        put(
            "winter",
            FILE,
            "[sparkle]\ntiers = [0, 0.1, 0.2, 0.3, 0.4]\ntint = \"lots\"\nsize = 9\n\
             [confetti]\nfull_at = 2.7\nunder = 5\n\
             [[pair]]\nunsung = \"#000000\"\npushed = \"#FFFFFF\"\nchips = [\"#FF0000\", \"x\"]\n\
             [[pair]]\nunsung = \"#000000\"\npushed = \"#FFFFFF\"\nchips = [\"x\"]\n",
        );
        let themes = Themes::over(&user);
        let l = look(&themes, "winter");
        assert_eq!(l.pairs.len(), 1);
        assert_eq!(l.pairs[0].chips, vec![hex(0xFF0000)]);
        assert_eq!(l.sparkle.tiers, [0.0, 0.1, 0.2, 0.3, 0.4]);
        // What does not read, or reads out of its range, is passed over.
        assert_eq!(l.sparkle.tint, built_in("winter").sparkle.tint);
        assert_eq!(l.sparkle.size, built_in("winter").sparkle.size);
        assert_eq!(l.confetti, built_in("winter").confetti);
        // A user's theme on Fall: Fall's dough.
        put(
            "mine",
            super::super::MANIFEST,
            "name = \"mine\"\nbase = \"fall\"\n",
        );
        let themes = Themes::over(&user);
        assert_eq!(&look(&themes, "mine"), built_in("fall"));
        // A file that does not read: the layers beneath it.
        put("fall", FILE, "[[pair]\n");
        assert_eq!(&look(&Themes::over(&user), "fall"), built_in("fall"));
        // A theme of the user's with no base: Plain's built-in dough under it.
        put("alone", super::super::MANIFEST, "name = \"alone\"\n");
        put("alone", FILE, "[sparkle]\non = false\n");
        let alone = look(&Themes::over(&user), "alone");
        assert!(!alone.sparkle.on);
        assert_eq!(alone.pairs, built_in("plain").pairs);
    }

    /// Plain's built-in file, the defaults' one place, says every key, each
    /// as it reads.
    #[test]
    fn plain_says_every_key() {
        let plain = table(PLAIN, built_in_file(PLAIN, FILE).unwrap()).unwrap();
        let keys = [
            (
                "sparkle",
                ["on", "tiers", "tint", "twinkle", "size"].as_slice(),
            ),
            ("confetti", ["on", "full_at", "under", "size"].as_slice()),
        ];
        for (section, names) in keys {
            let t = plain[section].as_table().unwrap();
            for name in names {
                assert!(t.contains_key(*name), "[{section}] {name}");
            }
        }
        let only = vec![(PLAIN.to_owned(), plain.clone())];
        assert!(read(&only, ("sparkle", "tint"), number_of).is_some());
        assert!(pairs(PLAIN, &plain["pair"]).is_some_and(|p| p.len() == 10));
    }
}
