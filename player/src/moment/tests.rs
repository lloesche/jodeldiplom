//! The moments' files: the built-in ones read, written and read back the
//! same; what a file may not say refused, naming where.

use super::*;

fn book_of(files: &[(&str, &str)]) -> Result<Book, String> {
    // The conductor's own, with the moment tried in place of its own name.
    let mut all: Vec<(&str, &str)> = BUILT_IN.to_vec();
    for &(name, text) in files {
        match all.iter_mut().find(|(n, _)| *n == name) {
            Some(slot) => slot.1 = text,
            None => all.push((name, text)),
        }
    }
    Book::parse(all)
}

/// Every built-in moment reads, has the moments the conductor plays,
/// and is written and read back as the very same moment.
#[test]
fn every_built_in_moment_reads_and_writes_back_the_same() {
    let book = book(0);
    for name in NEEDED {
        assert!(book.named(name).is_some(), "{name}");
    }
    for m in &book.moments {
        let text = m.to_toml();
        let again = Book::parse(
            BUILT_IN
                .iter()
                .map(|&(n, t)| (n, if n == m.name { &text[..] } else { t })),
        )
        .unwrap_or_else(|e| panic!("{}: {e}\n{text}", m.name));
        assert_eq!(again.named(&m.name), Some(m), "{}\n{text}", m.name);
    }
}

/// Two notes of a track on the same pitch at once, or one held over the
/// other, are refused; on other pitches, or one after the other, they
/// are not.
#[test]
fn notes_on_the_same_pitch_never_overlap() {
    let file = |notes: &str| format!("[[track]]\ninstrument = \"Pluck\"\nnotes = [{notes}]\n");
    let refused = |notes: &str| {
        let text = file(notes);
        book_of(&[("extra", &text)]).expect_err(&text)
    };
    let fine = |notes: &str| {
        let text = file(notes);
        book_of(&[("extra", &text)]).unwrap_or_else(|e| panic!("{e}: {text}"));
    };
    let e = refused("{ degree = 3 }, { degree = 3 }");
    assert!(e.contains("extra.toml: track 1: notes 1 and 2"), "{e}");
    refused("{ degree = 3, len = 4 }, { step = 2, degree = 3, len = 1 }");
    refused("{ pitch = 60, secs = 0.1 }, { pitch = 60, secs = 0.1 }");
    refused("{ degree = 1, instrument = \"Chime\" }, { degree = 1, instrument = \"Chime\" }");
    fine("{ degree = 3, len = 2 }, { step = 2, degree = 3, len = 2 }");
    fine("{ degree = 3 }, { degree = 5 }");
    fine("{ degree = 3 }, { degree = 3, semitones = -12 }");
    fine("{ degree = 1 }, { degree = 1, instrument = \"Chime\" }");
    fine("{ degree = [1, 8] }, { degree = [1, 8] }");
}

/// What a file may not say is refused, naming where: a key no track has,
/// a key of another kind of track, an instrument there is none of, a
/// tier there is none of, a "high" keyless note outside the chord scale,
/// a moment inside another that is not there, or one playing itself, a
/// velocity over 1, notes out of time order.
#[test]
fn what_a_file_may_not_say_is_refused() {
    let cases = [
        ("[[track]]\ninstrument = \"Pop\"\nloud = 1\n", "loud"),
        ("[[track]]\ninstrument = \"Pop\"\nsays = \"name\"\n", "says"),
        ("[[track]]\ninstrument = \"Kazoo\"\n", "Kazoo"),
        (
            "[[track]]\ninstrument = \"Pop\"\ntiers = [\"Fabulous\"]\n",
            "Fabulous",
        ),
        (
            "[[track]]\ninstrument = \"Pop\"\nnotes = [{ degree = 1, keyless = \"high\" }]\n",
            "chord",
        ),
        (
            "[[track]]\nkind = \"moment\"\nmoment = \"nowhere\"\n",
            "nowhere",
        ),
        (
            "[[track]]\nkind = \"moment\"\nmoment = \"extra\"\n",
            "plays itself",
        ),
        ("lands = \"soon\"\n", "lands"),
        ("[[track]]\nnotes = [{ degree = 1 }]\n", "instrument"),
        (
            "[[track]]\ninstrument = \"Pop\"\nnotes = [{ vel = 1.5, pitch = 60 }]\n",
            "vel",
        ),
        (
            "[[track]]\ninstrument = \"Pop\"\nnotes = [{ step = 2, degree = 1 }, { degree = 1 }]\n",
            "out of order",
        ),
        (
            "[[track]]\ninstrument = \"Pop\"\nnotes = [{ degree = 5 }, { degree = 1 }]\n",
            "out of order",
        ),
    ];
    for (text, says) in cases {
        let e = book_of(&[("extra", text)]).expect_err(text);
        assert!(e.contains(says), "{text}: {e}");
    }
}

/// A track's tiers, none first; all of them by default.
#[test]
fn a_track_s_tiers_are_the_tier_table_s() {
    let t = Tiers::NONE.with(Some(Tier::TOP)).with(None);
    assert_eq!(t.iter().collect::<Vec<_>>(), [None, Some(Tier::TOP)]);
    assert!(t.has(None) && t.has(Some(Tier::TOP)) && !t.has(Some(Tier::ALL[0])));
    assert_eq!(Tiers::ALL.iter().count(), Tier::COUNT + 1);
}
