//! The aligners installed in the player ([`INSTALLED`]): each a version
//! built into it, run on the same evidence kept of a song
//! ([`super::evidence::Capture::recording`]), so their timings can be
//! compared. Which run is the settings' ([`selected`]): the one place that
//! says which aligner times the songs.

use jodel_lyrics::aligner::Aligner;

/// Every aligner installed, in the settings' order, the default first:
/// all the lyrics crate has.
pub use jodel_lyrics::aligner::ALL as INSTALLED;

/// The default aligner: the one run where no other is chosen.
pub fn default() -> &'static dyn Aligner {
    INSTALLED[0]
}

/// The installed aligners of the versions `ids` (the settings' choice), in
/// that order, each once; the default where none is. Songs are timed by
/// the first; the others are compared ([`super::versions`]).
pub fn selected(ids: &[u32]) -> Vec<&'static dyn Aligner> {
    let mut aligners: Vec<&'static dyn Aligner> = Vec::new();
    for &id in ids {
        if let Some(&aligner) = INSTALLED.iter().find(|a| a.version() == id) {
            if !aligners.iter().any(|a| a.version() == id) {
                aligners.push(aligner);
            }
        }
    }
    if aligners.is_empty() {
        aligners.push(default());
    }
    aligners
}

/// What the settings keep of the aligners to run, `run` (by their
/// versions, the one songs are timed by first): none for the default
/// alone, so a player with another default times by that.
pub fn chosen(run: &[u32]) -> Vec<u32> {
    match run {
        [only] if *only == default().version() => Vec::new(),
        run => run.to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::work::lyrics::evidence::{self, Capture};
    use jodel_lyrics::{prepare, Lyrics, Source, VERSION};
    use std::path::{Path, PathBuf};

    #[test]
    #[ignore = "requires local GPU captures and archived results"]
    fn replay_installed_engine() {
        let root = PathBuf::from(std::env::var_os("JODEL_REPLAY_ROOT").unwrap());
        let version = std::env::var("JODEL_TEST_VERSION")
            .unwrap()
            .parse::<u32>()
            .unwrap();
        let aligner = INSTALLED
            .into_iter()
            .find(|a| a.version() == version)
            .unwrap();
        let plan: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("plan.json")).unwrap()).unwrap();
        let mut count = 0;
        for item in plan["recordings"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["holdout"] == false)
        {
            let id = item["id"].as_str().unwrap();
            let input =
                std::fs::read_to_string(root.join("inputs").join(id).join("text.lrc")).unwrap();
            let text = Lyrics::parse_text(input.split_once('\n').unwrap().1, Source::Lrclib);
            let c = Capture::load(Path::new(item["capture"].as_str().unwrap())).unwrap();
            // Through a song's evidence's bytes, as a later run reads it.
            let (mut c, complete) = evidence::from_bytes(&evidence::to_bytes(&c, true)).unwrap();
            assert!(complete);
            c.glimpses = c.observed();
            let (_, fit) = prepare::fitting(&text, &c.transcript.text, &Vec::new);
            let actual = aligner
                .align(&c.recording(), &text, fit)
                .unwrap_or_else(|e| panic!("{id}: {e}"));
            let body = std::fs::read_to_string(root.join(format!("runs/maker{version}/{id}.lrc")))
                .unwrap();
            let expected = Lyrics::parse(&body, Source::Unknown);
            let actual = Lyrics::parse(&actual.to_lrc(), Source::Unknown);
            assert_eq!(actual.lines.len(), expected.lines.len(), "{id}");
            for (i, (a, b)) in actual.lines.iter().zip(&expected.lines).enumerate() {
                assert_eq!(a, b, "{id} line {i}");
            }
            count += 1;
        }
        assert!(count > 0);
    }

    #[test]
    fn only_compiled_versions_can_be_selected() {
        let versions = |ids: &[u32]| {
            selected(ids)
                .iter()
                .map(|a| a.version())
                .collect::<Vec<_>>()
        };
        assert_eq!(versions(&[999]), [VERSION]);
        assert_eq!(versions(&[35, 27, 35, 999]), [35, 27]);
        let mut state = crate::core::State::new("/m".into(), crate::config::Config::default());
        let mut fx = Vec::new();
        use crate::core::settings::{aligner, enabled, Run};
        assert_eq!(enabled(&state), [VERSION]);
        aligner(&mut state, 27, Run::On, &mut fx);
        assert_eq!(enabled(&state), [VERSION, 27]);
        aligner(&mut state, 27, Run::Default, &mut fx);
        assert_eq!(enabled(&state), [27, VERSION]);
        aligner(&mut state, VERSION, Run::Off, &mut fx);
        aligner(&mut state, 27, Run::Off, &mut fx);
        assert_eq!(enabled(&state), [27]);
    }
}
