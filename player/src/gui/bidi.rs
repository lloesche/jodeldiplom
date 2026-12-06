//! Which way text runs: its letters' strong directions (the Unicode
//! bidirectional classes R and AL right to left: Hebrew, Arabic, Persian,
//! Urdu, Syriac, Thaana and the like; L left to right), a song's lane
//! decided from all its lyrics once ([`rtl_song`]), a line's from its
//! first strong letter ([`rtl_line`]).

use unicode_bidi::{bidi_class, BidiClass};

/// A letter's strong direction: right to left, left to right, or none
/// (digits, spaces, punctuation, marks).
fn strong(c: char) -> Option<bool> {
    match bidi_class(c) {
        BidiClass::R | BidiClass::AL => Some(true),
        BidiClass::L => Some(false),
        _ => None,
    }
}

/// Whether `text` has a letter running right to left.
pub fn has_rtl(text: &str) -> bool {
    text.chars().any(|c| strong(c) == Some(true))
}

/// Whether a line of `text` runs right to left: its first strong letter
/// does (the bidirectional algorithm's own rule for a paragraph's
/// direction); none, left to right.
pub fn rtl_line(text: &str) -> bool {
    text.chars().find_map(strong).unwrap_or(false)
}

/// Whether a song of `words` runs right to left: more of its strong
/// letters run right to left than left to right. A song in two scripts
/// that both run left to right (Korean and English) never does; one
/// Hebrew word in an English song does not tip it.
pub fn rtl_song<'a>(words: impl IntoIterator<Item = &'a str>) -> bool {
    let (mut rtl, mut ltr) = (0usize, 0usize);
    for c in words.into_iter().flat_map(str::chars) {
        match strong(c) {
            Some(true) => rtl += 1,
            Some(false) => ltr += 1,
            None => {}
        }
    }
    rtl > ltr
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_song_runs_right_to_left_where_most_of_its_letters_do() {
        let hebrew = ["שלום", "עולם", "אני", "שר"];
        let arabic = ["حبيبي", "يا", "نور", "العين"];
        let korean = ["사랑해", "baby", "너무", "좋아", "tonight"];
        let english = ["I", "said", "shalom", "שלום", "to", "everyone"];
        assert!(rtl_song(hebrew));
        assert!(rtl_song(arabic));
        assert!(!rtl_song(korean));
        assert!(!rtl_song(english));
        assert!(!rtl_song(["123", "!"]));
    }

    #[test]
    fn a_line_runs_the_way_its_first_strong_letter_does() {
        assert!(rtl_line("«שלום» 2024 world"));
        assert!(rtl_line("123 مرحبا"));
        assert!(!rtl_line("hello שלום"));
        assert!(!rtl_line("..."));
        assert!(has_rtl("hello שלום"));
        assert!(!has_rtl("사랑해 baby"));
    }
}
