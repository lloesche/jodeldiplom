//! The jingles' files: the built-in ones read, written and read back the
//! same; what a file may not say refused, naming where.

use super::*;

/// The built-in jingles' files: each its name and its text.
fn built_in_files() -> Vec<(String, String)> {
    (Jingle::built_in().files())
        .map(|(name, _, bytes)| {
            let text = String::from_utf8(bytes.to_vec()).expect("text");
            (name.to_owned(), text)
        })
        .collect()
}

/// The built-in jingles with `files` (name, text) in place of their own or
/// added, read strictly.
fn set_of(files: &[(&str, &str)]) -> Result<JingleSet, String> {
    let mut all = built_in_files();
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
    JingleSet::parse(all.iter().map(|(n, t)| (n.as_str(), t.as_str())))
}

/// Every built-in jingle reads (strictly: none left out), LF alone, and
/// each is written and read back as the very same jingle.
#[test]
fn every_built_in_jingle_reads_and_writes_back_the_same() {
    let strict = set_of(&[]).unwrap();
    assert_eq!(built_in().jingles, strict.jingles);
    assert!(strict.jingles.len() > 40, "{}", strict.jingles.len());
    for (name, text) in built_in_files() {
        assert!(!text.contains('\r'), "{name}: LF line endings");
    }
    for j in &strict.jingles {
        let text = j.to_toml();
        let again =
            set_of(&[(&j.name, &text)]).unwrap_or_else(|e| panic!("{}: {e}\n{text}", j.name));
        assert_eq!(again.named(&j.name), Some(j), "{}\n{text}", j.name);
    }
}

/// A user's file that does not read is left for the one beneath it (the
/// built-in one), and a jingle playing one not there is left out; the
/// rest stand.
#[test]
fn a_file_that_does_not_read_is_the_one_beneath_it() {
    let dir = jodel_testkit::TempDir::new("jingles-layers");
    let user = dir.join("jingles");
    let put = |file: &str, text: &str| {
        durable::write_atomic(&user.join(file), text.as_bytes()).unwrap();
    };
    put("zap.toml", "lands = \"never\"\n");
    put(
        "odd.toml",
        "lands = \"now\"\n[[track]]\nkind = \"jingle\"\njingle = \"nowhere\"\n",
    );
    let set = JingleSet::of(&Jingles::over(&user));
    let built = set_of(&[]).unwrap();
    assert_eq!(set.named("zap"), built.named("zap"));
    assert!(set.named("odd").is_none());
    assert_eq!(set.jingles.len(), built.jingles.len());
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
        set_of(&[("extra", &text)]).expect_err(&text)
    };
    let fine = |head: &str, notes: &str| {
        let text = file(head, notes);
        set_of(&[("extra", &text)]).unwrap_or_else(|e| panic!("{e}: {text}"));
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
    fine(
        "",
        "{ degree = 3, len = 480 }, { step = 480, degree = 3, len = 480 }",
    );
    fine("", "{ degree = 3 }, { degree = 5 }");
    fine("", "{ degree = 3 }, { degree = 3, detune = 0.07 }");
    fine("", "{ degree = [1, 8] }, { degree = [1, 8] }");
}

/// What a file may not say is refused, naming where: a key no track (or
/// no such kind of track) has (a tier's among them: a jingle knows no
/// game), a degree outside its scale's rows, a note timed otherwise than
/// its track, a "chord" keyless note outside the chord scale, a jingle
/// inside another that is not there or one playing itself, a velocity
/// over 1, notes out of time order, a note without a degree on a track
/// without a drum (or one with a degree on a drum's), brightness on a
/// track not following the transpose, a word the announcer has not, a
/// climb off the chord.
#[test]
fn what_a_file_may_not_say_is_refused() {
    let notes = |more: &str| format!("[[track]]\nkind = \"notes\"\ninstrument = \"Pop\"\n{more}");
    let cases = [
        (notes("loud = 1\n"), "loud"),
        (notes("says = \"diva\"\n"), "says"),
        (notes("tiers = [\"Good\"]\n"), "tiers"),
        (notes("follows = \"ladder\"\n"), "follows"),
        (notes("notes = [{ degree = 1, tiers = [\"Good\"] }]\n"), "tiers"),
        (notes("notes = [{ degree = 16 }]\n"), "degree"),
        (notes("notes = [{ degree = 0 }]\n"), "degree"),
        (notes("scale = \"chord\"\nnotes = [{ degree = 9 }]\n"), "degree"),
        (notes("notes = [{ degree = 1, secs = 0.1 }]\n"), "secs"),
        (notes("time = \"secs\"\nnotes = [{ degree = 1, step = 240 }]\n"), "step"),
        (notes("scale = \"pentatonic\"\nkeyless = \"chord\"\nnotes = [{ degree = 1 }]\n"), "chord"),
        (notes("keyless = \"chord\"\nnotes = [{ degree = 2 }]\n"), "chord tone"),
        (notes("keyless = \"chord\"\ntransposes = true\nnotes = [{ degree = 1 }]\n"), "transposes"),
        (notes("size_level = [0, 2]\nnotes = [{ degree = 1 }]\n"), "size_level"),
        ("[[track]]\nkind = \"jingle\"\njingle = \"nowhere\"\n".into(), "nowhere"),
        ("[[track]]\nkind = \"jingle\"\njingle = \"extra\"\n".into(), "plays itself"),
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
        (notes("bright = [1, 0, 0]\nnotes = [{ degree = 1 }]\n"), "bright"),
        ("[[track]]\nkind = \"call\"\nsays = \"fabulous\"\n".into(), "announcer"),
        (
            "[[track]]\nkind = \"climb\"\ninstrument = \"Chime\"\nscale = \"diatonic\"\nkeyless = \"chord\"\nvel = 0.5\nvel_step = 0\npan = 0\npan_step = 0\nsixteenths = 4\n".into(),
            "chord",
        ),
    ];
    for (text, says) in cases {
        let e = set_of(&[("extra", &text)]).expect_err(&text);
        assert!(e.contains(says), "{text}: {e}");
    }
    // Every file says where its jingle lands.
    let unsaid = Jingle::read("x", "[[track]]\nkind = \"call\"\nsays = \"diva\"\n");
    assert!(unsaid.is_err_and(|e| e.contains("lands")));
}

/// A track's key is its kind, name and instrument's (and its place among
/// tracks alike in those), the jingle's its seed's (none: its name's): a track
/// added before others, or the jingle's tracks reordered, changes no
/// other's key; an edit keeps a key a track; a jingle named apart that
/// has another's name for its seed is keyed as that one, and so is one
/// named anew from it ([`Jingle::named`]), which keeps a seed it had.
#[test]
fn a_track_s_key_stays_with_it() {
    let track = |name: &str, instrument: &str| {
        format!("[[track]]\nkind = \"notes\"\nname = \"{name}\"\ninstrument = \"{instrument}\"\nnotes = [{{ degree = 1 }}]\n")
    };
    let read = |tracks: &[String]| {
        Jingle::read("m", &format!("lands = \"now\"\n{}", tracks.concat())).unwrap()
    };
    let (a, b, c) = (track("a", "Pop"), track("b", "Chime"), track("a", "Pop"));
    let first = read(&[a.clone(), b.clone()]);
    let more = read(&[b.clone(), track("x", "Pluck"), a.clone(), c]);
    let (f, m) = (&first.keys().tracks, &more.keys().tracks);
    assert_eq!(m[0], f[1], "b");
    assert_eq!(m[2], f[0], "a");
    assert_ne!(m[3], m[2], "the second track alike");
    assert_eq!(first.key(), read(&[]).key());
    let n = Jingle::read("n", "lands = \"now\"\n").unwrap();
    assert_ne!(first.key(), n.key());
    let like_m = Jingle::read("n", "seed = \"m\"\nlands = \"now\"\n").unwrap();
    assert_eq!(like_m.key(), first.key());
    let copy = first.named("copy");
    assert_eq!((copy.name.as_str(), copy.key()), ("copy", first.key()));
    assert_eq!(copy.named("again").seed.as_deref(), Some("m"));
    assert_eq!(first.named("m").seed, None, "its own name: no seed");
    // An editor's track added in front: every track keyed, the others as
    // they were.
    let mut edited = first.clone();
    let added = more.tracks()[1].clone();
    edited.edit_tracks(|tracks| tracks.insert(0, added));
    assert_eq!(edited.keys().tracks.len(), edited.tracks().len());
    assert_eq!(edited.keys().tracks[1..], first.keys().tracks[..]);
    assert_eq!(edited.keys().tracks[0], m[1]);
}

/// A jingle lists the instruments it plays, each once, and the jingles it
/// plays inside it (what the library keeps from being named away).
#[test]
fn a_jingle_names_its_instruments_and_jingles() {
    let set = built_in();
    let rung = set.named("rung-x32").unwrap();
    assert_eq!(rung.names(), ["stinger-x32", "payout"]);
    let stinger = set.named("stinger-x32").unwrap();
    let instruments = stinger.instruments();
    assert!(instruments.contains(&"Brass") && instruments.contains(&"Pluck"));
    let mut once = instruments.clone();
    once.dedup();
    assert_eq!(once.len(), instruments.len());
    let place = set.find("rung-x32").unwrap();
    let played: Vec<&str> = (set.played_from(place).into_iter())
        .map(|k| set.at(k).name.as_str())
        .collect();
    assert_eq!(played, ["rung-x32", "stinger-x32", "payout"]);
}
