//! What the analysis's worker owes a song whose analysis, waveforms and
//! stems are kept, but not their loudness (stems kept before it was part
//! of their step, or kept at another voice level): the loudness alone,
//! measured from the stems kept ([`crate::work::loudness::measure_kept`]);
//! nothing analysed nor separated again.

use std::path::Path;

use jodel_rhythm::waveform::Waveform;
use jodel_rhythm::Analysis;

use super::{load, Report};
use crate::core::RhythmRecipe;

/// The analysis by `recipe` and its waveform kept in the song's folder
/// `song` where only its stems' loudness is owed: the stems kept, their
/// loudness not; none where it is not owed, or cannot be read now
/// (nothing measured then).
pub(super) fn only_loudness(song: &Path, recipe: &RhythmRecipe) -> Option<(Analysis, Waveform)> {
    if !recipe.stems || !crate::store::stems::is_kept(song) {
        return None;
    }
    match crate::work::loudness::standing(song) {
        Ok(None) => load(song, recipe),
        Ok(Some(_)) | Err(_) => None,
    }
}

/// The loudness of the stems kept in the song's folder `song` measured
/// and kept, the step told to `report`; whether it was (not: noted in the
/// trace, the song still owing it).
pub(super) fn measure(song: &Path, report: &Report) -> bool {
    match crate::work::loudness::measure_kept(song, &|part| report(part)) {
        Ok(_) => true,
        Err(e) => {
            crate::trace::note(format_args!("loudness: {}: {e}", song.display()));
            false
        }
    }
}
