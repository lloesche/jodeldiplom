//! The moments' files: the built-in ones read, written and read back the
//! same; what a file may not say refused, naming where.

use super::*;
use crate::themes::Themes;

/// Plain's moment files, built in: each its name and its text.
fn built_in() -> Vec<(String, String)> {
    let themes = Themes::built_in();
    (themes.files(crate::themes::PLAIN, FOLDER).into_iter())
        .map(|file| {
            let layer = &themes.layers(crate::themes::PLAIN, &format!("{FOLDER}/{file}"))[0];
            let name = file.strip_suffix(".toml").expect("a .toml").to_owned();
            (name, String::from_utf8(layer.bytes.to_vec()).expect("text"))
        })
        .collect()
}

/// Plain's moments with `files` (name, text) in place of their own or
/// added.
fn book_of(files: &[(&str, &str)]) -> Result<Book, String> {
    let mut all = built_in();
    for &(name, text) in files {
        // Where it lands, unless the case is about that.
        let text = if text.contains("lands") {
            text.to_owned()
        } else {
            format!("lands = \"now\"\n{text}")
        };
        match all.iter_mut().find(|(n, _)| n == name) {
            Some(slot) => slot.1 = text,
            None => all.push((name.to_owned(), text)),
        }
    }
    Book::parse(all.iter().map(|(n, t)| (n.as_str(), t.as_str())))
}

/// Every built-in moment reads (strictly: none left out), every built-in
/// theme has every moment the conductor plays, and each is written and
/// read back as the very same moment.
#[test]
fn every_built_in_moment_reads_and_writes_back_the_same() {
    let strict = book_of(&[]).unwrap();
    for theme in crate::theme::THEMES.iter() {
        let book = book(theme.place());
        assert_eq!(book.moments, strict.moments, "{}", theme.name);
        for name in crate::sfx::conductor::MOMENTS {
            assert!(book.named(name).is_some(), "{}: {name}", theme.name);
        }
    }
    for m in &strict.moments {
        let text = m.to_toml();
        let again =
            book_of(&[(&m.name, &text)]).unwrap_or_else(|e| panic!("{}: {e}\n{text}", m.name));
        assert_eq!(again.named(&m.name), Some(m), "{}\n{text}", m.name);
    }
}

/// A file of a user's theme that does not read is left for the one
/// beneath it (the built-in one), and a moment playing one not there is
/// left out; the rest stand.
#[test]
fn a_file_that_does_not_read_is_the_one_beneath_it() {
    let dir = jodel_testkit::TempDir::new("moments-layers");
    let user = dir.join("themes");
    let put = |theme: &str, file: &str, text: &str| {
        let path = crate::themes::user_file(&user, theme, &format!("{FOLDER}/{file}")).unwrap();
        durable::write_atomic(&path, text.as_bytes()).unwrap();
    };
    put("fall", "zap.toml", "lands = \"never\"\n");
    put(
        "fall",
        "odd.toml",
        "[[track]]\nkind = \"moment\"\nmoment = \"nowhere\"\n",
    );
    let themes = Themes::over(&user);
    let book = Book::of(&themes, &crate::sounds::Sounds::built_in(), "fall");
    let built = book_of(&[]).unwrap();
    assert_eq!(book.named("zap"), built.named("zap"));
    assert!(book.named("odd").is_none());
    assert_eq!(book.moments.len(), built.moments.len());
}
/// Two notes of a track on the same pitch at once, or one held over the
/// other, are refused; on other pitches, or one after the other, they
/// are not.
#[test]
fn notes_on_the_same_pitch_never_overlap() {
    let file = |head: &str, notes: &str| {
        format!("[[track]]\nkind = \"notes\"\ninstrument = \"Pluck\"\n{head}notes = [{notes}]\n")
    };
    let refused = |head: &str, notes: &str| {
        let text = file(head, notes);
        book_of(&[("extra", &text)]).expect_err(&text)
    };
    let fine = |head: &str, notes: &str| {
        let text = file(head, notes);
        book_of(&[("extra", &text)]).unwrap_or_else(|e| panic!("{e}: {text}"));
    };
    let e = refused("", "{ degree = 3 }, { degree = 3 }");
    assert!(e.contains("extra.toml: track 1: notes 1 and 2"), "{e}");
    refused(
        "",
        "{ degree = 3, len = 960 }, { step = 480, degree = 3, len = 240 }",
    );
    refused(
        "time = \"secs\"\ndrum = 60\n",
        "{ secs = 0.1 }, { secs = 0.1 }",
    );
    refused(
        "",
        "{ degree = 1, tiers = [\"Good\"] }, { degree = 1, tiers = [\"Good\", \"Great\"] }",
    );
    fine(
        "",
        "{ degree = 3, len = 480 }, { step = 480, degree = 3, len = 480 }",
    );
    fine("", "{ degree = 3 }, { degree = 5 }");
    fine("", "{ degree = 3 }, { degree = 3, detune = 0.07 }");
    fine(
        "",
        "{ degree = 1, tiers = [\"Good\"] }, { degree = 1, tiers = [\"Great\"] }",
    );
    fine("", "{ degree = [1, 8] }, { degree = [1, 8] }");
}

/// What a file may not say is refused, naming where: a key no track (or
/// no such kind of track) has, an instrument there is none of, a tier
/// there is none of, a degree outside its scale's rows, a note timed
/// otherwise than its track, a "chord" keyless note outside the chord
/// scale, a moment inside another that is not there or one playing
/// itself, a velocity over 1, notes out of time order, a note without a
/// degree on a track without a drum (or one with a degree on a drum's), a
/// tier without its level where a track sets them, a note's tiers not its
/// track's, brightness on a track not following the ladder, a climb off
/// the chord.
#[test]
fn what_a_file_may_not_say_is_refused() {
    let notes = |more: &str| format!("[[track]]\nkind = \"notes\"\ninstrument = \"Pop\"\n{more}");
    let cases = [
        (notes("loud = 1\n"), "loud"),
        (notes("says = \"name\"\n"), "says"),
        ("[[track]]\nkind = \"notes\"\ninstrument = \"Kazoo\"\n".into(), "Kazoo"),
        (notes("tiers = [\"Fabulous\"]\n"), "Fabulous"),
        (notes("notes = [{ degree = 16 }]\n"), "degree"),
        (notes("notes = [{ degree = 0 }]\n"), "degree"),
        (notes("scale = \"chord\"\nnotes = [{ degree = 9 }]\n"), "degree"),
        (notes("notes = [{ degree = 1, secs = 0.1 }]\n"), "secs"),
        (notes("time = \"secs\"\nnotes = [{ degree = 1, step = 240 }]\n"), "step"),
        (notes("scale = \"pentatonic\"\nkeyless = \"chord\"\nnotes = [{ degree = 1 }]\n"), "chord"),
        (notes("keyless = \"chord\"\nnotes = [{ degree = 2 }]\n"), "chord tone"),
        (notes("keyless = \"chord\"\nfollows = \"count\"\nnotes = [{ degree = 1 }]\n"), "follows"),
        (notes("size_level = [0, 2]\nnotes = [{ degree = 1 }]\n"), "size_level"),
        ("[[track]]\nkind = \"notes\"\ninstrument = \"Tuba\"\nnotes = [{ degree = 1 }]\n".into(), "Tuba"),
        ("[[track]]\nkind = \"moment\"\nmoment = \"nowhere\"\n".into(), "nowhere"),
        ("[[track]]\nkind = \"moment\"\nmoment = \"extra\"\n".into(), "plays itself"),
        ("lands = \"soon\"\n".into(), "lands"),
        ("[[track]]\nkind = \"notes\"\nnotes = [{ degree = 1 }]\n".into(), "instrument"),
        ("[[track]]\ninstrument = \"Pop\"\n".into(), "kind"),
        (notes("drum = 60\nnotes = [{ vel = 1.5 }]\n"), "vel"),
        (notes("notes = [{ step = 480, degree = 1 }, { degree = 1 }]\n"), "out of order"),
        (notes("notes = [{ degree = 5 }, { degree = 1 }]\n"), "out of order"),
        (notes("notes = [{ vel = 0.5 }]\n"), "drum"),
        (notes("at_secs = -0.1\nnotes = [{ degree = 1 }]\n"), "at_secs"),
        (notes("echo = { secs = 0.03, semitones = 1, vel = 2 }\nnotes = [{ degree = 1 }]\n"), "echo"),
        (notes("time = \"secs\"\nnotes = [{ degree = 1, len = { bars = 1 } }]\n"), "len"),
        ("lands = \"now\"\n[[track]]\nkind = \"clink\"\ninstruments = [\"CoinA\"]\ndegrees = [1]\nthick = 0.5\nwithin = -1\n".into(), "within"),
        (notes("drum = 60\nnotes = [{ degree = 1 }]\n"), "drum"),
        (notes("tiers = [\"Good\", \"Great\"]\ntier_level = { Good = 0.5 }\nnotes = [{ degree = 1 }]\n"), "tier_level"),
        (notes("tiers = [\"Good\"]\nnotes = [{ degree = 1, tiers = [\"Diva\"] }]\n"), "tiers"),
        (notes("bright = [1, 0, 0]\nnotes = [{ degree = 1 }]\n"), "bright"),
        (
            "[[track]]\nkind = \"climb\"\ninstrument = \"Chime\"\nscale = \"diatonic\"\nkeyless = \"chord\"\nvel = 0.5\nvel_step = 0\npan = 0\npan_step = 0\nsixteenths = 4\n".into(),
            "chord",
        ),
    ];
    for (text, says) in cases {
        let e = book_of(&[("extra", &text)]).expect_err(&text);
        assert!(e.contains(says), "{text}: {e}");
    }
    // Every file says where its moment lands.
    let unsaid = Moment::read("x", "[[track]]\nkind = \"call\"\nsays = \"name\"\n");
    assert!(unsaid.is_err_and(|e| e.contains("lands")));
}
/// A track's tiers, none first; all of them by default.
#[test]
fn a_track_s_tiers_are_the_tier_table_s() {
    let t = Tiers::NONE.with(Some(Tier::TOP)).with(None);
    assert_eq!(t.iter().collect::<Vec<_>>(), [None, Some(Tier::TOP)]);
    assert!(t.has(None) && t.has(Some(Tier::TOP)) && !t.has(Some(Tier::ALL[0])));
    assert_eq!(Tiers::ALL.iter().count(), Tier::COUNT + 1);
}

/// A layered instrument strikes each of its layers: Plain's brass both of
/// its patches, in the order its file lists them.
#[test]
fn a_layered_instrument_is_its_layers() {
    use crate::sfx::conductor::Atom;
    let book = book_of(&[]).unwrap();
    let stinger = book.named("stinger").unwrap();
    let brass = (stinger.tracks().iter())
        .flat_map(Track::instruments)
        .find(|i| i.name == "Brass")
        .expect("the stinger's brass");
    assert_eq!(brass.atoms, [Atom::BrassSaw, Atom::BrassPd]);
}

/// A track's key is its kind, name and instrument's (and its place among
/// tracks alike in those), the moment's its name's: a track added before
/// others, or the moment's tracks reordered, changes no other's key; an
/// edit keeps a key a track.
#[test]
fn a_track_s_key_stays_with_it() {
    let track = |name: &str, instrument: &str| {
        format!("[[track]]\nkind = \"notes\"\nname = \"{name}\"\ninstrument = \"{instrument}\"\nnotes = [{{ degree = 1 }}]\n")
    };
    let read = |tracks: &[String]| {
        Moment::read("m", &format!("lands = \"now\"\n{}", tracks.concat())).unwrap()
    };
    let (a, b, c) = (track("a", "Pop"), track("b", "Chime"), track("a", "Pop"));
    let first = read(&[a.clone(), b.clone()]);
    let more = read(&[b.clone(), track("x", "Pluck"), a.clone(), c]);
    let (f, m) = (&first.keys().tracks, &more.keys().tracks);
    assert_eq!(m[0], f[1], "b");
    assert_eq!(m[2], f[0], "a");
    assert_ne!(m[3], m[2], "the second track alike");
    assert_eq!(first.key(), read(&[]).key());
    assert_ne!(
        first.key(),
        Moment::read("n", "lands = \"now\"\n").unwrap().key()
    );
    // An editor's track added in front: every track keyed, the others as
    // they were.
    let mut edited = first.clone();
    let added = more.tracks()[1].clone();
    edited.edit_tracks(|tracks| tracks.insert(0, added));
    assert_eq!(edited.keys().tracks.len(), edited.tracks().len());
    assert_eq!(edited.keys().tracks[1..], first.keys().tracks[..]);
    assert_eq!(edited.keys().tracks[0], m[1]);
}
