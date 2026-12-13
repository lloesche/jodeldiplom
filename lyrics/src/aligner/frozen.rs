//! How the frozen versions ([`super::V35`], [`super::V27`]) read their
//! text and give their results: as when each was the latest, reading the
//! text from an Enhanced LRC file and writing its timing to one.

use super::{steps, Recording};
use crate::prepare;
use crate::{Detail, Lyrics, Source};

/// `text` as a frozen version reads it: through an Enhanced LRC file (its
/// times to the hundredth), fitted to what a recogniser heard in
/// `recording` and with the repeats it heard put in by the version itself
/// ([`prepare::text`], no other text in its place).
pub(super) fn input(recording: &Recording, text: &Lyrics) -> Lyrics {
    let through_file = Lyrics::parse(&text.to_lrc(), Source::Unknown);
    let others = prepare::Text::Found(&Vec::new);
    prepare::text(
        &through_file,
        Some(recording.transcript),
        recording.glimpses,
        &others,
    )
    .0
}

/// `out`, timed by the frozen version `version`, as it gave it: through
/// an Enhanced LRC file, made by the speech model's emissions aligned at
/// `version` ([`steps::maker`]). `Err` where it is no timing: not timed
/// word by word, or by another version, no lead word timed, or one (not
/// left out) untimed, ending before it starts or starting before the one
/// before ends.
pub(super) fn output(out: &Lyrics, version: u32) -> Result<Lyrics, String> {
    let mut l = Lyrics::parse(&out.to_lrc(), Source::Unknown);
    let mut end = 0.;
    let mut count = 0;
    let valid = l.words().all(|(_, w)| {
        if w.backing || w.edit.not_sung {
            return true;
        }
        if w.omitted {
            return !w.is_timed();
        }
        let Some((a, b)) = w.start.zip(w.end) else {
            return false;
        };
        let ok = a.is_finite() && b.is_finite() && a >= end && b > a;
        count += 1;
        end = b;
        ok
    });
    if !valid
        || count == 0
        || l.timing.detail != Detail::Words
        || l.timing.origin.aligner().map(|m| m.version) != Some(version)
    {
        return Err(format!("Invalid result from aligner v{version}"));
    }
    l.timing.origin = crate::Origin::Aligner(steps::maker(version));
    l.timing.fit = None;
    Ok(l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_untimed_or_another_versions_result_is_refused() {
        let read = |lrc: &str, version| output(&Lyrics::parse(lrc, Source::Unknown), version);
        assert!(read("[aligner:test 27]\n[00:01.00]plain line", 27).is_err());
        let timed = "[aligner:test 27]\n[00:01.00]<00:01.00>hello<00:01.50>";
        assert!(read(timed, 27).is_ok());
        assert!(read(timed, 28).is_err());
    }
}
