//! State and orchestration for background theme look-strength preparation
//! ([`crate::work::look_strengths::LookStrengthsWorker`]).
//!
//! Each prepared song's look strengths depend on its rhythm recipe, settled
//! lyrics (including `not_sung` flags), hand-fixed beat grid revision, and the
//! resolved theme looks (which include [`jodel_looks::GUARD_VERSION`]). All of
//! those are captured in [`LookStrengthStamp`], and the theme-looks fingerprint
//! is cached against `(theme.name, book.stored_revision())` so high-frequency
//! actions (`Position`, `Tick`, `PointerMoved`) do zero allocations or hashing.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::core::work::{job_done, rhythm_recipe};
use crate::core::{
    karaoke, Effect, Job, QueueFacts, Rhythm, RhythmRecipe, Rhythmed, SettledLyrics, State,
};
use crate::work::look_strengths::{self, LookStrengths};

/// Version stamp of every input a song's precomputed theme look strengths were
/// measured against.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LookStrengthStamp {
    /// Rhythm recipe the analysis and waveform were made under.
    pub recipe: RhythmRecipe,
    /// Settled lyrics fingerprint (`0` when no lyrics or untimed/absent).
    pub lyrics_print: u64,
    /// Hand-fixed beat grid revision for this song (`0` initially, bumped on
    /// every `regrid` / `reset`).
    pub grid_gen: u64,
    /// Fingerprint of the resolved theme looks and [`jodel_looks::GUARD_VERSION`].
    pub looks_hash: u64,
}

/// One song queued for background look-strength verification / measurement.
#[derive(Clone, Debug, PartialEq)]
pub struct LookStrengthAsk {
    /// The track's file path.
    pub path: PathBuf,
    /// Stamp of the inputs being measured (includes the rhythm recipe).
    pub stamp: LookStrengthStamp,
    /// Optional in-memory grid-adjusted analysis (avoids racing async grid
    /// writes after a Transition tab re-grid).
    pub analysis: Option<Arc<jodel_rhythm::Analysis>>,
    /// Optional in-memory waveform paired with `analysis`.
    pub waveform: Option<Arc<jodel_rhythm::waveform::Waveform>>,
    /// Optional in-memory sung-line spans `(start, end)` when settled lyrics
    /// are already loaded.
    pub sung_lines: Option<Vec<(f64, f64)>>,
}

#[derive(Clone, Debug, Default)]
struct TrackStrengths {
    strengths: Option<Arc<LookStrengths>>,
    ready: Option<LookStrengthStamp>,
    grid_gen: u64,
}

/// Look-strength preparation state held on [`State`].
#[derive(Clone, Debug, Default)]
pub struct LookStrengthsState {
    /// Whether a background [`look_strengths::LookStrengthsWorker`] is running.
    pub enabled: bool,
    tracks: HashMap<PathBuf, TrackStrengths>,
    wanted: Vec<(PathBuf, LookStrengthStamp)>,
    /// Cached `(theme.name, looks.stored_revision(), fingerprint)` so per-frame
    /// actions do zero allocations or hashing when theme/looks are unchanged.
    cached_looks: Option<(&'static str, u64, Option<u64>)>,
}

impl LookStrengthsState {
    /// Records a hand-fixed beat grid change for `path` so its look strengths
    /// are re-measured against the new grid.
    pub(crate) fn bump_grid(&mut self, path: &Path) {
        self.tracks.entry(path.to_path_buf()).or_default().grid_gen += 1;
    }

    /// Marks `path`'s look strengths as ready at `stamp` (used by display-hint
    /// hydration and `StatusVerifier` verification).
    pub(crate) fn mark_ready(&mut self, path: &Path, stamp: LookStrengthStamp) {
        let entry = self.tracks.entry(path.to_path_buf()).or_default();
        entry.ready = Some(stamp);
    }

    /// Clears ready/cached look strengths for `path` while preserving its
    /// `grid_gen` counter (used on invalidation / corruption / verification
    /// reporting owed).
    pub(crate) fn forget(&mut self, path: &Path) {
        if let Some(entry) = self.tracks.get_mut(path) {
            entry.ready = None;
            entry.strengths = None;
        }
    }

    /// Latest precomputed strengths received from the background worker for
    /// `path`, if any.
    pub(crate) fn get(&self, path: &Path) -> Option<Arc<LookStrengths>> {
        self.tracks.get(path)?.strengths.clone()
    }

    /// Cached fingerprint of the resolved theme looks (`None` when no theme
    /// defines a look), recomputing only when `theme` or `book.stored_revision()`
    /// changed.
    fn looks_hash_cached(
        &mut self,
        theme: &'static crate::theme::Theme,
        book: &crate::core::book::LookBook,
    ) -> Option<u64> {
        let rev = book.stored_revision();
        if let Some((name, cached_rev, hash)) = self.cached_looks {
            if name == theme.name && cached_rev == rev {
                return hash;
            }
        }
        let hash = look_strengths::theme_looks_fingerprint(theme, book);
        self.cached_looks = Some((theme.name, rev, hash));
        hash
    }

    /// Read-only lookup of the theme looks fingerprint: uses the cache when
    /// fresh, otherwise computes zero-alloc without mutating state.
    pub(crate) fn looks_hash(
        &self,
        theme: &'static crate::theme::Theme,
        book: &crate::core::book::LookBook,
    ) -> Option<u64> {
        let rev = book.stored_revision();
        if let Some((name, cached_rev, hash)) = self.cached_looks {
            if name == theme.name && cached_rev == rev {
                return hash;
            }
        }
        look_strengths::theme_looks_fingerprint(theme, book)
    }
}

fn active_recipe(state: &State) -> Option<RhythmRecipe> {
    state
        .prepared
        .recipe
        .as_ref()
        .cloned()
        .or_else(|| rhythm_recipe(state))
}

pub(crate) fn stamp_for(
    state: &State,
    path: &Path,
    recipe: RhythmRecipe,
    looks_hash: u64,
) -> LookStrengthStamp {
    LookStrengthStamp {
        recipe,
        lyrics_print: state.facts.get(path).map_or(0, QueueFacts::lyrics_print),
        grid_gen: state
            .look_strengths
            .tracks
            .get(path)
            .map_or(0, |t| t.grid_gen),
        looks_hash,
    }
}

/// Whether `path`'s look strengths can be measured now: its analysis done,
/// and its lyrics too where lyrics are made (their sung lines shape the
/// curves). Until then the song's own jobs are what it waits on, never its
/// look strengths, so a job that never ends (no GPU found, no lyrics model)
/// holds nothing on their account; a look meanwhile stays off
/// (`Fallback(0.0)`), never unguarded.
fn measurable(state: &State, path: &Path) -> bool {
    job_done(state, path, Job::Rhythm)
        && (!state.prepares(Job::Lyrics) || job_done(state, path, Job::Lyrics))
}

/// Whether `path` still needs its theme look strengths verified/measured by the
/// background worker before playback: only once they can be ([`measurable`]).
pub fn pending(state: &State, path: &Path) -> bool {
    if !state.look_strengths.enabled || !state.config.bpm || !state.prepares(Job::Rhythm) {
        return false;
    }
    let Some(looks_hash) = state.look_strengths.looks_hash(state.theme(), &state.looks) else {
        return false;
    };
    let Some(recipe) = active_recipe(state).filter(|_| measurable(state, path)) else {
        return false;
    };
    let stamp = stamp_for(state, path, recipe, looks_hash);
    state
        .look_strengths
        .tracks
        .get(path)
        .and_then(|t| t.ready.as_ref())
        != Some(&stamp)
}

/// Applies precomputed theme look strengths returned by the background worker,
/// ignoring stale responses whose recipe/lyrics/grid/looks stamp no longer
/// matches or whose rhythm job is no longer done.
pub(crate) fn take(
    state: &mut State,
    path: PathBuf,
    stamp: LookStrengthStamp,
    strengths: Arc<LookStrengths>,
) {
    if !state.look_strengths.enabled || !state.config.bpm || !job_done(state, &path, Job::Rhythm) {
        return;
    }
    let Some(looks_hash) = state
        .look_strengths
        .looks_hash_cached(state.theme(), &state.looks)
    else {
        return;
    };
    let Some(recipe) = active_recipe(state) else {
        return;
    };
    let expected = stamp_for(state, &path, recipe, looks_hash);
    if stamp != expected {
        return;
    }
    let entry = state.look_strengths.tracks.entry(path.clone()).or_default();
    entry.strengths = Some(Arc::clone(&strengths));
    entry.ready = Some(stamp);
    if let Some(Rhythm::Ready(r)) = state.rhythm.get(&path).cloned() {
        state.rhythm.insert(
            path,
            Rhythm::Ready(Arc::new(Rhythmed {
                look_strengths: strengths,
                ..(*r).clone()
            })),
        );
    }
}

/// Queues background verification/measurement of theme look strengths for any
/// queued song whose rhythm and lyrics are done and whose strengths are missing
/// or stale (after cached load, look edit, lyric edit/audit, recipe change, or
/// grid fix), and cancels queued work when no songs need measuring.
pub(crate) fn want(state: &mut State, fx: &mut Vec<Effect>) {
    if !state.look_strengths.enabled {
        return;
    }
    let looks_hash = state
        .look_strengths
        .looks_hash_cached(state.theme(), &state.looks);
    let recipe = if state.config.bpm && state.prepares(Job::Rhythm) {
        active_recipe(state)
    } else {
        None
    };

    let mut keys = Vec::new();
    if let (Some(looks_hash), Some(recipe)) = (looks_hash, recipe) {
        for path in &state.prepared.order {
            if !(state.verify).is_verified(path, crate::work::status::Domain::Looks) {
                continue;
            }
            if !measurable(state, path) {
                continue;
            }
            let stamp = stamp_for(state, path, recipe.clone(), looks_hash);
            if state
                .look_strengths
                .tracks
                .get(path)
                .and_then(|t| t.ready.as_ref())
                == Some(&stamp)
            {
                continue;
            }
            keys.push((path.clone(), stamp));
        }
    }

    if keys == state.look_strengths.wanted {
        return;
    }
    state.look_strengths.wanted.clone_from(&keys);
    if keys.is_empty() {
        fx.push(Effect::WantLookStrengths(Vec::new(), Vec::new()));
        return;
    }
    let looks = look_strengths::theme_looks_of(state.theme(), &state.looks);
    let asks: Vec<LookStrengthAsk> = keys
        .into_iter()
        .map(|(path, stamp)| {
            let (analysis, waveform) = match state.rhythm.get(&path) {
                Some(Rhythm::Ready(r)) => (Some(Arc::clone(&r.analysis)), r.waveform.clone()),
                _ => (None, None),
            };
            let sung_lines = match state.karaoke.lyrics.get(&path) {
                Some(karaoke::SongLyrics::Found { shown, .. })
                    if SettledLyrics::print(shown) == stamp.lyrics_print =>
                {
                    Some(crate::core::singing::sung_lines_of(shown))
                }
                _ => None,
            };
            LookStrengthAsk {
                path,
                stamp,
                analysis,
                waveform,
                sung_lines,
            }
        })
        .collect();
    fx.push(Effect::WantLookStrengths(asks, looks));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A song that cannot be measured yet waits on its own jobs, never on
    /// its look strengths: none while the analysis's recipe is unknown (the
    /// GPU still looked for) or its lyrics are not settled; once they are,
    /// it waits for its strengths until they come.
    #[test]
    fn only_a_measurable_song_waits_for_its_look_strengths() {
        static THEME_WITH_LOOK: crate::theme::Theme = crate::theme::Theme {
            look: Some("noir"),
            ..crate::theme::Theme::PLAIN
        };
        let path = PathBuf::from("song.wav");
        let mut state = State::new(PathBuf::from("."), crate::config::Config::default());
        state.config.karaoke_theme = &THEME_WITH_LOOK;
        state.look_strengths.enabled = true;
        state.preparing = vec![Job::Rhythm, Job::Lyrics];
        assert!(
            state
                .look_strengths
                .looks_hash(state.theme(), &state.looks)
                .is_some(),
            "a theme with a look"
        );
        // The GPU still looked for: no recipe, nothing to measure.
        state.gpu = crate::core::Gpu::Looking;
        assert!(!pending(&state, &path));
        // Analysed, its lyrics still coming.
        state.prepared.recipe = Some(RhythmRecipe::default());
        state.rhythm.insert(path.clone(), Rhythm::Failed);
        assert!(!pending(&state, &path));
        // Its lyrics settled too: measurable, so it waits for them.
        state.ready.insert(path.clone(), vec![Job::Lyrics]);
        assert!(pending(&state, &path));
    }
}
