//! The background work on the files: their details read for what is on
//! screen, their beats analysed ahead of the queue, the whole queue got
//! ready (its stories made once their lyrics are settled), and how far
//! each file is.

#[cfg(test)]
mod tests;
mod verify;

pub(crate) use verify::{
    apply_done, ask_unread_again, display_payload, extras_done, invalidate_domain, piece_corrupt,
    recheck, settings_changed, song_verified, stems_evicted, unread_due, want_display_payloads,
    want_verify, worked,
};
pub use verify::{hydrate, VerifyState};

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::browser::EntryKind;
use crate::core::browse::{browser_rows, list_cursor, list_height, row_entry};
use crate::core::{
    karaoke, look_strengths, prep, Effect, Facts, Gpu, Heard, Job, ListKind, QueueFacts, Rhythm,
    RhythmRecipe, Rhythmed, Screen, Side, State, Took, RHYTHM_AHEAD,
};
use crate::work::status::{Domain, Extras};

/// The files on screen whose details are not known yet.
pub fn visible_missing(state: &State) -> Vec<PathBuf> {
    // Karaoke (the tab or the mode): the song it shows and the next
    // [`karaoke::SONGS_AHEAD`], their titles and artists shown before they play.
    if state.screen == Screen::Karaoke || state.showing(Side::Karaoke) {
        let Some(index) = karaoke::song_index(state) else {
            return Vec::new();
        };
        return state
            .queue
            .paths
            .iter()
            .skip(index)
            .take(1 + karaoke::SONGS_AHEAD)
            .filter(|p| !state.details.contains_key(*p))
            .cloned()
            .collect();
    }
    if state.screen != Screen::Main {
        return Vec::new();
    }
    let height = list_height(state, state.side);
    let (_, scroll) = list_cursor(state, state.side);
    let paths: Vec<PathBuf> = match state.side.list() {
        Some(ListKind::Browser) => browser_rows(state)
            .into_iter()
            .skip(scroll)
            .take(height)
            .filter_map(|row| row_entry(state, row))
            .filter(|e| e.kind == EntryKind::File)
            .map(|e| e.path.clone())
            .collect(),
        Some(ListKind::Queue) => state
            .queue
            .paths
            .iter()
            .skip(scroll)
            .take(height)
            .cloned()
            .collect(),
        None => Vec::new(),
    };
    paths
        .into_iter()
        .filter(|p| !state.details.contains_key(p))
        .collect()
}

/// Asks for everything on screen still unknown, including what is already
/// asked for (the worker replaces its queue with this), when some of it
/// is not asked for yet.
pub(crate) fn want_details(state: &mut State, fx: &mut Vec<Effect>) {
    let wanted = visible_missing(state);
    if wanted.iter().any(|p| !state.pending.contains(p)) {
        state.pending.extend(wanted.iter().cloned());
        fx.push(Effect::WantDetails(wanted));
    }
}

/// The files whose beats should be known: the track waiting to play (first,
/// when one is held), plus the playing track and the next [`RHYTHM_AHEAD`] in
/// the queue; none while the tempo is off.
fn rhythm_wanted(state: &State) -> Vec<PathBuf> {
    if !state.config.bpm {
        return Vec::new();
    }
    let mut out = Vec::new();
    if let Some(pending) = &state.pending_play {
        if let Some(path) = state.queue.paths.get(pending.index) {
            out.push(path.clone());
        }
    }
    if let Some(current) = state.queue.current {
        // The track a transition just left, while its block slides away.
        let from = match state.transition.slide {
            Some(_) => current.saturating_sub(1),
            None => current,
        };
        for path in state
            .queue
            .paths
            .iter()
            .skip(from)
            .take(1 + RHYTHM_AHEAD + current - from)
        {
            if !out.contains(path) {
                out.push(path.clone());
            }
        }
    }
    out
}

/// The recipe in force: the methods, and stems when they are on; `None`
/// while stems are on and the GPU is still being looked for, so nothing is
/// analysed twice.
pub(crate) fn rhythm_recipe(state: &State) -> Option<RhythmRecipe> {
    let stems = match state.gpu {
        _ if !state.separate_stems => false,
        Gpu::Looking => return None,
        Gpu::Present(_) => true,
    };
    Some(RhythmRecipe {
        methods: state.config.methods_in_force(),
        stems,
    })
}

/// When the files to analyse or the recipe change, forgets the analyses
/// no longer wanted (all of them, for another recipe) and asks for those
/// not done yet, in order.
pub(crate) fn want_rhythm(state: &mut State, fx: &mut Vec<Effect>) {
    let wanted = rhythm_wanted(state);
    let Some(recipe) = rhythm_recipe(state) else {
        return;
    };
    // Nothing wanted before or now: another recipe changes nothing.
    if wanted == state.rhythm_wanted && (recipe == state.rhythm_recipe || wanted.is_empty()) {
        state.rhythm_recipe = recipe;
        return;
    }
    if recipe != state.rhythm_recipe {
        state.rhythm.clear();
    }
    state.rhythm.retain(|path, _| wanted.contains(path));
    let mut ask = Vec::new();
    for path in &wanted {
        let rhythm = state.rhythm.entry(path.clone()).or_insert(Rhythm::Pending);
        if matches!(rhythm, Rhythm::Pending) {
            ask.push(path.clone());
        }
    }
    state.rhythm_wanted = wanted;
    state.rhythm_recipe = recipe.clone();
    fx.push(Effect::WantRhythm(ask, recipe));
}

/// [`crate::core::Action::Rhythm`]: a file's beats, kept only for a file
/// still wanted, analysed by the recipe in force.
pub(crate) fn rhythm(
    state: &mut State,
    path: PathBuf,
    recipe: RhythmRecipe,
    result: Result<std::sync::Arc<Rhythmed>, String>,
) {
    if state.rhythm_wanted.contains(&path) && recipe == state.rhythm_recipe {
        let rhythm = match result {
            Ok(analysis) => {
                let analysis = match state.look_strengths.get(&path) {
                    Some(strengths) if !Arc::ptr_eq(&analysis.look_strengths, &strengths) => {
                        Arc::new(Rhythmed {
                            look_strengths: strengths,
                            ..(*analysis).clone()
                        })
                    }
                    _ => analysis,
                };
                Rhythm::Ready(analysis)
            }
            Err(_) => Rhythm::Failed,
        };
        state.rhythm.insert(path, rhythm);
    }
}

/// Gets the whole queue ready ahead when it or the track playing changed:
/// from the track playing (or the current one) to the end, then from the
/// start; analysed by the recipe in force (none while the tempo is off)
/// and their lyrics looked up and timed, into the caches: to each worker
/// only the songs checked this session and found to owe its work
/// ([`crate::work::status::StatusVerifier`]), clean ones never.
pub(crate) fn prepare(state: &mut State, fx: &mut Vec<Effect>) {
    let recipe = if state.config.bpm {
        // Stems on and the GPU still being looked for: not yet.
        let Some(recipe) = rhythm_recipe(state) else {
            return;
        };
        Some(recipe)
    } else {
        None
    };
    let paths = &state.queue.paths;
    let from = state
        .pending_play
        .as_ref()
        .map(|p| p.index)
        .or(state.karaoke.start_when_ready)
        .or_else(|| state.playing.track.as_ref().map(|t| t.index))
        .or(state.queue.current)
        .unwrap_or(0)
        .min(paths.len());
    let order = || paths[from..].iter().chain(&paths[..from]);
    let old = &state.prepared;
    let order_changed =
        !(old.recipe == recipe && old.order.len() == paths.len() && old.order.iter().eq(order()));
    if order_changed {
        let next_order: Vec<PathBuf> = order().cloned().collect();
        // Another recipe: the analyses made by the last are not this one's
        // (not at the start, the first recipe found: hints from the status
        // cache are this one's).
        if state.prepared.recipe != recipe && !state.prepared.order.is_empty() {
            for jobs in state.ready.values_mut() {
                jobs.retain(|j| *j != Job::Rhythm);
            }
            for facts in state.facts.values_mut() {
                facts.forget(Job::Rhythm);
            }
        }
        state.verify.bump_bg_epoch();
        state.prepared.order = next_order;
        state.prepared.recipe.clone_from(&recipe);
    }
    // The songs checked whose `job`, or one of its extras, is owed.
    let owed = |job: Job| -> Vec<PathBuf> {
        let domain = Domain::of_job(job);
        (state.prepared.order.iter())
            .filter(|p| {
                let extras = state.verify.extras_owed.get(*p);
                state.verify.is_verified(p, domain)
                    && (!job_done(state, p, job)
                        || extras.is_some_and(|e| e.overlaps(domain.extras())))
            })
            .cloned()
            .collect()
    };
    let rhythm_owed = if recipe.is_some() {
        owed(Job::Rhythm)
    } else {
        Vec::new()
    };
    let lyrics_owed = owed(Job::Lyrics);
    if rhythm_owed != state.prepared.rhythm_order || order_changed {
        state.prepared.rhythm_order.clone_from(&rhythm_owed);
        fx.push(Effect::PrepareRhythm(rhythm_owed, recipe));
    }
    if lyrics_owed != state.prepared.lyrics_order {
        state.prepared.lyrics_order.clone_from(&lyrics_owed);
        fx.push(Effect::PrepareLyrics(lyrics_owed));
    }
}
/// [`crate::core::Action::Working`]: a worker started (`on`) or stopped
/// `job` for `path`.
pub(crate) fn working(state: &mut State, path: PathBuf, job: Job, on: bool) {
    let jobs = state.working.entry(path.clone()).or_default();
    jobs.retain(|j| *j != job);
    if on {
        jobs.push(job);
    }
    if jobs.is_empty() {
        state.working.remove(&path);
    }
}

/// [`crate::core::Action::Heard`]: part of what a file's work finds out.
pub(crate) fn heard(state: &mut State, path: PathBuf, part: &Heard) {
    match part {
        Heard::Key(found) => state.facts.entry(path).or_default().key = Some(found.is_some()),
        Heard::Stems => state.facts.entry(path).or_default().stems = Some(true),
        Heard::Outlines(o) => state.facts.entry(path).or_default().outlines = Some(Arc::clone(o)),
        Heard::Told(t) => state.facts.entry(path).or_default().told = Some(Arc::clone(t)),
        Heard::Gaussians(g) => {
            let facts = state.facts.entry(path).or_default();
            if g.whole() {
                facts.gaussians_done = true;
            }
            facts.gaussians = Some(g.clone().after(facts.gaussians.as_ref()));
        }
        Heard::Separating(_)
        | Heard::Measuring
        | Heard::Beats(_)
        | Heard::Lyrics(_)
        | Heard::Story(_) => {}
    }
}

/// [`crate::core::Action::Ready`]: `job` is done for `path`, with what it
/// found, as its facts make of it ([`QueueFacts::take`]): still to come
/// (its why kept), or stale (dropped); another result than before makes
/// every job made from it ([`Job::needs`]) one still to come. Whether it
/// was taken (not stale).
pub(crate) fn ready(state: &mut State, path: PathBuf, job: Job, facts: Option<Facts>) -> bool {
    let known = state.facts.entry(path.clone()).or_default();
    let took = facts.map_or(Took::Done, |f| known.take(f));
    if took == Took::Stale {
        return false;
    }
    let jobs = state.ready.entry(path).or_default();
    // What it found is kept meanwhile: a story stays shown while it is
    // looked at again (lyrics timed anew keep it, its spans set again).
    if took == Took::Changed {
        for dependant in Job::ALL.into_iter().filter(|d| d.needs() == Some(job)) {
            jobs.retain(|j| *j != dependant);
        }
    }
    if took != Took::StillToCome && !jobs.contains(&job) {
        jobs.push(job);
    }
    true
}

/// A song wanted for a story: its file, which lyrics it is of (their
/// fingerprint, [`crate::core::SettledLyrics::print`]), and any non-blocking
/// story extras (`MOODS`, `SCENE_PREVIEW`) still owed for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StorySong {
    /// Its file.
    pub path: PathBuf,
    /// Its lyrics' fingerprint.
    pub lyrics: u64,
    /// Non-blocking story extras (`MOODS` | `SCENE_PREVIEW`) still owed (U2).
    pub extras: Extras,
}

/// The songs whose stories are wanted, where stories are made
/// ([`State::preparing`]): the songs got ready ([`crate::core::Prepared::order`]: from
/// the one playing to the end, then from the start) whose lyrics are
/// settled, in that order, each with its lyrics' fingerprint and owed story
/// extras.
fn stories_wanted(state: &State) -> impl Iterator<Item = (&PathBuf, u64, Extras)> {
    let made = state.prepares(Job::Story);
    let story = Domain::Story.extras();
    (state.prepared.order.iter())
        .filter(move |path| {
            let extras = state.verify.extras_owed.get(*path).copied();
            made && job_done(state, path, Job::Lyrics)
                && state.verify.is_verified(path, Domain::Story)
                && (!job_done(state, path, Job::Story) || extras.is_some_and(|e| e.overlaps(story)))
        })
        .map(move |path| {
            let lyrics = state.facts.get(path).map_or(0, QueueFacts::lyrics_print);
            let extras = state
                .verify
                .extras_owed
                .get(path)
                .copied()
                .unwrap_or_default();
            (path, lyrics, extras.within(story))
        })
}
/// Asks for the stories wanted ([`stories_wanted`]) when they changed:
/// other songs, other lyrics or owed extras of one, or the first of them held
/// to play ([`State::pending_play`]) or no more. The song held is first in the
/// order got ready, its story wanted once its lyrics are settled as any
/// other's.
pub(crate) fn want_stories(state: &mut State, fx: &mut Vec<Effect>) {
    let pending = state.pending_play.as_ref().map(|p| &p.path);
    let held = stories_wanted(state)
        .next()
        .is_some_and(|(path, _, _)| Some(path) == pending);
    let asked = state
        .prepared
        .stories
        .iter()
        .map(|s| (&s.path, s.lyrics, s.extras));
    if held == state.prepared.held && stories_wanted(state).eq(asked) {
        return;
    }
    let songs: Vec<StorySong> = stories_wanted(state)
        .map(|(path, lyrics, extras)| StorySong {
            path: path.clone(),
            lyrics,
            extras,
        })
        .collect();
    state.prepared.stories.clone_from(&songs);
    state.prepared.held = held;
    fx.push(Effect::WantStories { songs, held });
}

/// How far a file in the queue is got ready.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Readiness {
    /// A worker is at it.
    Working,
    /// Not yet: some work for it is still to come.
    Waiting,
    /// Everything is in the caches: its analysis and waveforms (while the
    /// tempo is on), its lyrics, looked up and timed, and its story made
    /// (where they are got ready).
    Done,
}

/// How far `path` is got ready ([`Readiness`]).
pub fn readiness(state: &State, path: &Path) -> Readiness {
    if state.working.contains_key(path) {
        return Readiness::Working;
    }
    if still_to_do(state, path).is_empty() && !look_strengths::pending(state, path) {
        Readiness::Done
    } else {
        Readiness::Waiting
    }
}

impl State {
    /// Installed workers stay available when a queue job is switched off.
    pub fn prepares(&self, job: Job) -> bool {
        self.preparing.contains(&job) && (job != Job::Story || self.config.story_mode)
    }
}

/// The jobs the queue is got ready by ([`State::preparing`]) not done for
/// `path` yet ([`job_done`]), in the order the queue's icons show them:
/// none once it is fully prepared.
pub fn still_to_do(state: &State, path: &Path) -> Vec<Job> {
    (state.preparing.iter().copied())
        .filter(|&job| state.prepares(job) && !job_done(state, path, job))
        .collect()
}

/// Human-readable summary of every unfinished job in `jobs` plus pending theme
/// look strengths for `path`, or `None` when nothing remains.
pub(crate) fn describe_remaining(
    state: &State,
    path: &Path,
    jobs: impl IntoIterator<Item = Job>,
) -> Option<String> {
    let mut parts: Vec<String> = jobs
        .into_iter()
        .filter(|&job| !job_done(state, path, job))
        .map(|job| job_words(state, path, job))
        .collect();
    if look_strengths::pending(state, path) {
        parts.push("its theme look strengths".to_owned());
    }
    (!parts.is_empty()).then(|| parts.join("; "))
}

/// What `job` gets ready for `path`, in the words the queue's icons are
/// told by (its analysis and waveforms, and its stems and their loudness
/// where they are separated; its lyrics; its story), with where it is: the step a worker
/// is at now ([`prep::doing`]), or for the story, where it stands
/// ([`prep::StoryStand::status`]: "its story: drawing scene 4 of 23…").
pub fn job_words(state: &State, path: &Path, job: Job) -> String {
    let (what, status) = match job {
        Job::Rhythm => {
            let stems = state.prepared.recipe.as_ref().map_or_else(
                || rhythm_recipe(state).is_some_and(|r| r.stems),
                |r| r.stems,
            );
            let what = if stems {
                "its analysis, waveforms, stems and loudness"
            } else {
                "its analysis and waveforms"
            };
            (what, prep::doing(state, path, job).map(prep::Step::caption))
        }
        Job::Lyrics => (
            "its lyrics, found or heard, and timed",
            prep::doing(state, path, job).map(prep::Step::caption),
        ),
        Job::Story => ("its story", prep::StoryStand::of(state, path).status()),
    };
    match status {
        Some(status) => format!("{what}: {status}"),
        None => what.to_owned(),
    }
}

/// Whether `job` is done for `path`: told by its worker, or known here
/// already (an analysis wanted and read in, where no stems are separated;
/// lyrics shown with their words timed), and no worker at it now.
pub fn job_done(state: &State, path: &Path, job: Job) -> bool {
    if state
        .working
        .get(path)
        .is_some_and(|jobs| jobs.contains(&job))
    {
        return false;
    }
    let told = state
        .ready
        .get(path)
        .is_some_and(|jobs| jobs.contains(&job));
    match job {
        // With stems, only as told: the stems and their loudness kept too
        // (an analysis read in for the track playing may come before them).
        Job::Rhythm => {
            if !state.config.bpm {
                return true;
            }
            let Some(recipe) = state
                .prepared
                .recipe
                .as_ref()
                .cloned()
                .or_else(|| rhythm_recipe(state))
            else {
                return false;
            };
            told || match state.rhythm.get(path) {
                Some(Rhythm::Failed) => true,
                Some(Rhythm::Ready(_)) => !recipe.stems,
                _ => false,
            }
        }
        // As the worker told it; else as what it delivered shows.
        Job::Lyrics => told || karaoke::lyrics_answered(state, path),
        Job::Story => told,
    }
}
