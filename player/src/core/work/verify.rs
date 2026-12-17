//! What this session knows the songs' kept work to be: each queued song
//! checked once ([`crate::work::status::StatusVerifier`]) before its
//! preparation is scheduled, display hints from the status cache meanwhile
//! ([`hydrate`]), and the generation that orders a check against the work
//! done on the song since it was asked for.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::rhythm_recipe;
use crate::core::browse::{list_cursor, list_height};
use crate::core::{
    karaoke, look_strengths, Effect, Job, RhythmFacts, Screen, SettledLyrics, Side, State,
};
use crate::store::pieces::PieceId;
use crate::store::song::SongKey;
use crate::store::status::{GlobalStamps, StatusCache};
use crate::work::status::{
    DisplayPayload, Domain, Domains, Extras, Payloads, SongVerified, VerifyAsk,
};

/// What this session knows of the queued songs' kept work, held on
/// [`crate::core::State`].
#[derive(Clone, Debug, Default)]
pub struct VerifyState {
    /// The domains of each song known this session (checked, or the work
    /// done on it told): only these are scheduled from (never from a hint).
    pub verified: HashMap<PathBuf, Domains>,
    /// Each song's generation, moved on by every change of its kept work:
    /// a check asked for before is dropped when it comes back.
    pub gen: HashMap<PathBuf, u64>,
    /// Songs whose work changed what is kept: checked again at once, every
    /// domain, for the status cache (their state stays as the work told).
    pub recheck: HashSet<PathBuf>,
    /// The songs shown as the status cache has them, not all checked yet:
    /// Karaoke waits on their check ([`karaoke::NotSingable::Checking`]).
    pub hinted: HashSet<PathBuf>,
    /// When each song asked for first now was ([`State::now_ms`]): Karaoke
    /// waits on its check that long at most ([`karaoke::CHECK_TIMEOUT_MS`]).
    pub asked: HashMap<PathBuf, u64>,
    /// Non-blocking extra pieces each checked song owes.
    pub extras_owed: HashMap<PathBuf, Extras>,
    /// The extras given up on this run, never asked again (so a check
    /// again never loops).
    pub extras_failed: HashMap<PathBuf, Extras>,
    /// The songs a check could not read now (their file, or a domain):
    /// when each is asked again (none: asked, its answer awaited), and how
    /// many times in a row it was not read.
    pub unread_at: HashMap<PathBuf, (Option<u64>, u32)>,
    /// The work under way as its domain's settings changed: told done, it
    /// is checked again instead ([`apply_done`]).
    pub made_before: HashSet<(PathBuf, Domain)>,
    /// The pieces found broken this run, by song and domain: made again
    /// once, not more.
    pub corrupt_retried: HashSet<(PathBuf, Domain)>,
    /// The key of each song known (for stems evicted by their key).
    pub song_keys: HashMap<PathBuf, SongKey>,
    /// Moved on when the queue changes, or a check is to be asked again:
    /// the background list is sent anew only then.
    pub bg_epoch: u64,
    /// The epoch the background list was last sent for.
    pub bg_sent_epoch: Option<u64>,
    /// The checks last asked for at once (`Now`, `Next`, Karaoke's).
    pub urgent: Vec<VerifyAsk>,
    /// The checks last asked for of the queue's rows on screen.
    pub visible: Vec<VerifyAsk>,
    /// The checks last asked for of the rest of the queue.
    pub background: Vec<VerifyAsk>,
    /// The display payloads last asked for.
    pub display_payloads: Vec<(PathBuf, Payloads)>,
}

impl VerifyState {
    /// The domains of `path` known this session.
    pub fn domains(&self, path: &Path) -> Domains {
        self.verified.get(path).copied().unwrap_or_default()
    }

    /// Whether `domain` of `path` is known this session.
    pub fn is_verified(&self, path: &Path, domain: Domain) -> bool {
        self.domains(path).has(domain)
    }

    /// Whether every domain of `path` is known this session.
    pub fn is_fully_verified(&self, path: &Path) -> bool {
        self.domains(path) == Domains::ALL
    }

    /// `domains` of `path` known from now on.
    pub fn mark(&mut self, path: &Path, domains: Domains) {
        let known = self.verified.entry(path.to_path_buf()).or_default();
        *known = known.with(domains);
    }

    /// The background list sent anew.
    pub fn bump_bg_epoch(&mut self) {
        self.bg_epoch = self.bg_epoch.wrapping_add(1);
    }
}

/// How long a check not read now waits before it is asked again: the
/// first time, then each time after.
pub const UNREAD_AGAIN_MS: [u64; 2] = [2_000, 10_000];

/// `path` not read now by its check: asked again after a while
/// ([`UNREAD_AGAIN_MS`], longer once it was not read before).
fn unread(state: &mut State, path: &Path) {
    let now = state.now_ms;
    let (due, tries) = state
        .verify
        .unread_at
        .entry(path.to_path_buf())
        .or_default();
    let wait = UNREAD_AGAIN_MS[usize::from(*tries > 0)];
    *due = Some(now + wait);
    *tries = tries.saturating_add(1);
}

/// When the next check not read now is to be asked again.
pub(crate) fn unread_due(state: &State) -> Option<u64> {
    state
        .verify
        .unread_at
        .values()
        .filter_map(|(due, _)| *due)
        .min()
}

/// The checks not read now whose time came asked again.
pub(crate) fn ask_unread_again(state: &mut State) {
    let now = state.now_ms;
    let due: Vec<PathBuf> = (state.verify.unread_at.iter_mut())
        .filter(|(_, (due, _))| due.is_some_and(|d| d <= now))
        .map(|(path, (due, _))| {
            *due = None;
            path.clone()
        })
        .collect();
    for path in &due {
        bump_gen(state, path);
    }
    if !due.is_empty() {
        state.verify.bump_bg_epoch();
    }
}

/// `path`'s generation moved on: a check asked for before is dropped.
fn bump_gen(state: &mut State, path: &Path) {
    let gen = state.verify.gen.entry(path.to_path_buf()).or_insert(0);
    *gen = gen.wrapping_add(1);
}

/// A worker started (`on`) or stopped on `path`: a check under way is
/// dropped; one dropped while it worked is asked again once it stops.
pub(crate) fn worked(state: &mut State, path: &Path, on: bool) {
    bump_gen(state, path);
    if !on && !state.verify.is_fully_verified(path) {
        state.verify.bump_bg_epoch();
    }
}

/// `path` checked again at once, every domain, for the status cache: what
/// is kept changed (its state stays as the work told it).
pub(crate) fn recheck(state: &mut State, path: &Path) {
    bump_gen(state, path);
    state.verify.recheck.insert(path.to_path_buf());
}

/// The work on `domain` of `path` told done (or given up): known from it,
/// and checked again for the status cache ([`recheck`]).
/// Work begun before what `domain` is made by changed (its settings) is
/// not taken as done: `domain` checked again under the new ones instead.
pub(crate) fn apply_done(state: &mut State, path: &Path, domain: Domain) {
    if state
        .verify
        .made_before
        .remove(&(path.to_path_buf(), domain))
    {
        forget(state, path, domain);
        return;
    }
    state.verify.mark(path, Domains::of(domain));
    recheck(state, path);
}

/// `domain` of `path` (and what is made from it) no longer known: checked
/// again before anything is scheduled for it; its state meanwhile a hint.
pub(crate) fn forget(state: &mut State, path: &Path, domain: Domain) {
    let dropped = domain.with_dependants();
    if let Some(known) = state.verify.verified.get_mut(path) {
        *known = known.without(dropped);
    }
    if let Some(owed) = state.verify.extras_owed.get_mut(path) {
        *owed = owed.without(domain.extras());
    }
    bump_gen(state, path);
    state.verify.bump_bg_epoch();
}

/// What the checks are made by changed (settings, looks, models): every
/// check asked for before is dropped as it comes back (asked again), never
/// taken nor cached under the new settings.
pub(crate) fn settings_changed(state: &mut State) {
    let asked: HashSet<PathBuf> = (state.verify.urgent.iter())
        .chain(&state.verify.visible)
        .chain(&state.verify.background)
        .map(|a| a.path.clone())
        .chain(state.verify.gen.keys().cloned())
        .collect();
    for path in asked {
        bump_gen(state, &path);
    }
    state.verify.bump_bg_epoch();
}

/// `domain` of every song no longer known (what it is made by changed:
/// settings, looks, models), its extras given up on asked again; the work
/// on it under way then is not taken as done once told ([`apply_done`]).
pub(crate) fn invalidate_domain(state: &mut State, domain: Domain) {
    if let Some(job) = domain.job() {
        let working = (state.working.iter())
            .filter(|(_, jobs)| jobs.contains(&job))
            .map(|(path, _)| (path.clone(), domain));
        state.verify.made_before.extend(working.collect::<Vec<_>>());
    }
    let paths: Vec<PathBuf> = (state.verify.verified.iter())
        .filter(|(_, known)| known.has(domain))
        .map(|(path, _)| path.clone())
        .collect();
    for path in paths {
        forget(state, &path, domain);
    }
    for failed in state.verify.extras_failed.values_mut() {
        *failed = failed.without(domain.extras());
    }
}

/// Populates **display-only** hints (`state.facts`, `state.ready`,
/// `state.look_strengths.tracks[path].ready`, `state.verify.song_keys`) from
/// `status_cache` in RAM with zero disk I/O; nothing is scheduled from them
/// (no song is marked known).
pub fn hydrate(
    state: &mut State,
    paths: &[PathBuf],
    known_key: impl Fn(&Path) -> Option<SongKey>,
    cache: &StatusCache,
    stamps: &GlobalStamps,
    now_secs: u64,
) {
    let recipe = (state.prepared.recipe.clone()).or_else(|| rhythm_recipe(state));
    let looks_hash = state.look_strengths.looks_hash(state.theme(), &state.looks);
    for path in paths {
        if state.verify.is_fully_verified(path) || state.working.contains_key(path) {
            continue;
        }
        let Some(key) = known_key(path) else {
            continue;
        };
        state.verify.song_keys.insert(path.clone(), key);
        let Some(cached) = cache.entries.get(&key) else {
            continue;
        };
        let unknown = |state: &State, domain| !state.verify.is_verified(path, domain);
        let mark_ready_job = |state: &mut State, job: Job| {
            state.verify.hinted.insert(path.clone());
            let jobs = state.ready.entry(path.clone()).or_default();
            if !jobs.contains(&job) {
                jobs.push(job);
            }
        };
        if unknown(state, Domain::Rhythm)
            && state.prepares(Job::Rhythm)
            && cached.rhythm_matches(stamps)
        {
            let facts = state.facts.entry(path.clone()).or_default();
            if facts.tempo.is_none() {
                facts.analysed(&RhythmFacts {
                    bpm: cached.bpm,
                    key: cached.camelot.clone(),
                    stems: cached.stems,
                });
            }
            mark_ready_job(state, Job::Rhythm);
        }
        if unknown(state, Domain::Lyrics)
            && state.prepares(Job::Lyrics)
            && cached.lyrics_matches(stamps, now_secs)
        {
            if let Some(how) = cached.lyrics_how {
                let facts = state.facts.entry(path.clone()).or_default();
                if facts.lyrics.is_none() {
                    facts.lyrics = Some(SettledLyrics {
                        how,
                        print: cached.lyrics_print,
                        said: String::new(),
                    });
                }
                facts.audited = cached.audited;
                mark_ready_job(state, Job::Lyrics);
            }
        }
        if unknown(state, Domain::Story) && state.prepares(Job::Story) {
            let titled = (state.details.get(path)).is_some_and(|d| d.title.is_some());
            let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned());
            let untagged_stem = stem.filter(|_| !titled && cached.untagged_stem.is_some());
            if let (true, Some(fact)) = (
                cached.story_matches(stamps, untagged_stem.as_deref()),
                &cached.story,
            ) {
                let facts = state.facts.entry(path.clone()).or_default();
                if facts.story.is_none() {
                    facts.story = Some(fact.clone());
                }
                facts.gaussians_done = cached.gaussians_done;
                mark_ready_job(state, Job::Story);
            }
        }
        if unknown(state, Domain::Looks)
            && state.look_strengths.enabled
            && cached.looks_matches(stamps)
        {
            if let (Some(recipe), Some(looks_hash)) = (recipe.clone(), looks_hash) {
                let stamp = look_strengths::stamp_for(state, path, recipe, looks_hash);
                state.look_strengths.mark_ready(path, stamp);
            }
        }
    }
}

/// `path`'s file is another than its key was found for: all it was known
/// by gone from memory (the status cache keeps the old key's), every domain
/// owed, so its work reads it for its new key.
pub(crate) fn fingerprint_invalidated(state: &mut State, path: &Path) {
    bump_gen(state, path);
    state.ready.remove(path);
    state.facts.remove(path);
    state.rhythm.remove(path);
    state.karaoke.lyrics.remove(path);
    state.look_strengths.forget(path);
    state.verify.extras_owed.remove(path);
    state.verify.song_keys.remove(path);
    state.verify.hinted.remove(path);
    state.verify.mark(path, Domains::ALL);
}

/// [`crate::core::Action::SongVerified`]: a check of a song, taken where it
/// is still of the song's generation and no worker is at the song (else
/// dropped, and asked again). Applied to the domains not known since it was
/// asked; told to the status cache ([`Effect::CacheVerified`]).
pub(crate) fn song_verified(state: &mut State, verified: SongVerified, fx: &mut Vec<Effect>) {
    let path = verified.path.clone();
    let gen = state.verify.gen.get(&path).copied().unwrap_or(0);
    if verified.gen != gen || state.working.contains_key(&path) {
        state.verify.bump_bg_epoch();
        return;
    }
    state.verify.recheck.remove(&path);
    if verified.fingerprint_changed {
        fingerprint_invalidated(state, &path);
        return;
    }
    // Its file not read now: left unknown, its hints as they are, asked
    // again after a while.
    if verified.key.is_none() && verified.io_error.is_some() {
        unread(state, &path);
        return;
    }
    if verified.unread.is_empty() {
        state.verify.unread_at.remove(&path);
    } else {
        unread(state, &path);
    }
    // A domain not read now stays unknown: asked again later, its hints as
    // they are, nothing scheduled from it.
    let read = verified.domains.without(verified.unread);
    let fresh = read.without(state.verify.domains(&path));
    state.verify.mark(&path, read);
    if state.verify.is_fully_verified(&path) {
        state.verify.hinted.remove(&path);
    }
    for domain in Domain::ALL.into_iter().filter(|d| fresh.has(*d)) {
        // Not indexed yet: every domain owed (its work reads it for its key).
        let done = match verified.key {
            Some(_) => verified.done(domain),
            None => Some(false),
        };
        if let Some(done) = done {
            take_check(state, &path, domain, done, &verified);
        }
    }
    let checked = (Domain::ALL.into_iter())
        .filter(|d| fresh.has(*d))
        .fold(Extras::NONE, |m, d| m.with(d.extras()));
    if !checked.is_empty() {
        let failed = state.verify.extras_failed.get(&path).copied();
        let owed = (state.verify.extras_owed.get(&path).copied())
            .unwrap_or_default()
            .without(checked)
            .with(verified.extras.within(checked))
            .without(failed.unwrap_or_default());
        if owed.is_empty() {
            state.verify.extras_owed.remove(&path);
        } else {
            state.verify.extras_owed.insert(path.clone(), owed);
        }
    }
    match verified.key {
        Some(key) => {
            state.verify.song_keys.insert(path, key);
            if verified.io_error.is_none() {
                fx.push(Effect::CacheVerified(Box::new(verified)));
            }
        }
        None => {
            state.verify.song_keys.remove(&path);
        }
    }
}

/// `domain` of `path` as checked: `done`, else owed (its hint gone).
fn take_check(state: &mut State, path: &Path, domain: Domain, done: bool, v: &SongVerified) {
    let Some(job) = domain.job() else {
        let recipe = (state.prepared.recipe.clone()).or_else(|| rhythm_recipe(state));
        let looks_hash = (state.look_strengths).looks_hash(state.theme(), &state.looks);
        match (done, recipe, looks_hash) {
            (true, Some(recipe), Some(looks_hash)) => {
                let stamp = look_strengths::stamp_for(state, path, recipe, looks_hash);
                state.look_strengths.mark_ready(path, stamp);
            }
            (true, ..) => {}
            (false, ..) => state.look_strengths.forget(path),
        }
        return;
    };
    let jobs = state.ready.entry(path.to_path_buf()).or_default();
    jobs.retain(|j| *j != job);
    if done {
        jobs.push(job);
    }
    let facts = state.facts.entry(path.to_path_buf()).or_default();
    if !done {
        facts.forget(job);
        return;
    }
    let found = &v.facts;
    match job {
        Job::Rhythm => {
            facts.key = found.key;
            facts.stems = found.stems;
            facts.tempo = found.tempo;
            facts.bpm = found.bpm;
            facts.camelot.clone_from(&found.camelot);
        }
        Job::Lyrics => {
            if found.lyrics.is_some() {
                facts.lyrics.clone_from(&found.lyrics);
            }
            facts.audited = found.audited;
        }
        Job::Story => {
            facts.story.clone_from(&found.story);
            facts.gaussians_done = found.gaussians_done;
        }
    }
}

/// Applies visual-only queue row payloads loaded by
/// [`crate::work::status::DisplayPayloadLoader`].
pub(crate) fn display_payload(state: &mut State, payload: DisplayPayload) {
    let facts = state.facts.entry(payload.path).or_default();
    if let Some(outlines) = payload.outlines {
        facts.outlines = Some(outlines);
    }
    if let Some(said) = payload.lyrics_said {
        if let Some(lyrics) = facts.lyrics.as_mut() {
            if lyrics.said.is_empty() {
                lyrics.said = said;
            }
        }
    }
    if let Some(told) = payload.told {
        facts.told = Some(told);
    }
    if let Some(gaussians) = payload.gaussians {
        if gaussians.whole() {
            facts.gaussians_done = true;
        }
        facts.gaussians = Some(gaussians.after(facts.gaussians.as_ref()));
    }
}

/// [`crate::core::Action::PieceCorrupt`]: the piece `piece` of `path` (none:
/// its look strengths) was found broken and removed by its reader: its
/// domain checked again (and so made again), once a run; what memory holds
/// made from that piece read again (the beats and lyrics only where the
/// piece is what they are read from: stems, loudness or a shine broken
/// leave them playing).
pub(crate) fn piece_corrupt(
    state: &mut State,
    path: PathBuf,
    piece: Option<PieceId>,
    fx: &mut Vec<Effect>,
) {
    use crate::store::pieces::registry::{
        ANALYSIS, EDITED_TIMING, LYRICS_TEXT, WAVEFORMS, WORD_TIMING,
    };
    let domain = piece.map_or(Domain::Looks, Domain::of_piece);
    if !state.verify.corrupt_retried.insert((path.clone(), domain)) {
        return;
    }
    let read_from = |ids: &[PieceId]| piece.is_some_and(|p| ids.contains(&p));
    match domain {
        Domain::Rhythm if read_from(&[ANALYSIS, WAVEFORMS]) => {
            state.rhythm.remove(&path);
            state.rhythm_wanted.clear();
        }
        Domain::Lyrics if read_from(&[LYRICS_TEXT, WORD_TIMING, EDITED_TIMING]) => {
            state.karaoke.lyrics.remove(&path);
            state.karaoke.lyrics_wanted.clear();
        }
        Domain::Story => fx.push(Effect::RetryStory(path.clone())),
        Domain::Looks => state.look_strengths.forget(&path),
        Domain::Rhythm | Domain::Lyrics => {}
    }
    forget(state, &path, domain);
}

/// [`crate::core::Action::StemsEvicted`]: the queued songs whose stems were
/// let go no longer known for their rhythm (with stems in the recipe).
pub(crate) fn stems_evicted(state: &mut State, evicted: &[SongKey]) {
    let recipe = (state.prepared.recipe.clone()).or_else(|| rhythm_recipe(state));
    if evicted.is_empty() || !recipe.is_some_and(|r| r.stems) {
        return;
    }
    let matching: Vec<PathBuf> = (state.queue.paths.iter())
        .filter(|path| {
            (state.verify.song_keys.get(*path))
                .or_else(|| state.karaoke.keys.get(*path))
                .is_some_and(|k| evicted.contains(k))
        })
        .cloned()
        .collect();
    for path in matching {
        forget(state, &path, Domain::Rhythm);
    }
}

/// Extras of `path` made (`cleared`) or given up on this run (`failed`,
/// never asked again): no longer owed.
pub(crate) fn extras_done(state: &mut State, path: &Path, cleared: Extras, failed: Extras) {
    if !failed.is_empty() {
        let given_up = state
            .verify
            .extras_failed
            .entry(path.to_path_buf())
            .or_default();
        *given_up = given_up.with(failed);
    }
    if let Some(owed) = state.verify.extras_owed.get_mut(path) {
        *owed = owed.without(cleared.with(failed));
        if owed.is_empty() {
            state.verify.extras_owed.remove(path);
        }
    }
}

/// The check of `path` asked for: its domains not known, every one where it is checked
/// again ([`VerifyState::recheck`]).
fn verify_ask(state: &State, path: &Path, check_fingerprint: bool) -> VerifyAsk {
    let domains = if state.verify.recheck.contains(path) {
        Domains::ALL
    } else {
        Domains::ALL.without(state.verify.domains(path))
    };
    VerifyAsk {
        path: path.to_path_buf(),
        gen: state.verify.gen.get(path).copied().unwrap_or(0),
        domains,
        check_fingerprint,
    }
}

/// Whether `p` is to be checked now (not while a worker is at it).
fn needs_verify(state: &State, p: &Path) -> bool {
    (!state.verify.is_fully_verified(p) || state.verify.recheck.contains(p))
        && !state.working.contains_key(p)
}

/// The checks asked for, as they changed: at once the songs about to play
/// or sing and those checked again, then the queue's rows on screen, then
/// (sent anew only as [`VerifyState::bg_epoch`] moves) the rest.
pub(crate) fn want_verify(state: &mut State, fx: &mut Vec<Effect>) {
    let mut urgent_paths: Vec<PathBuf> = Vec::new();
    let mut push = |p: &PathBuf| {
        if needs_verify(state, p) && !urgent_paths.contains(p) {
            urgent_paths.push(p.clone());
        }
    };
    let karaoke_shown = state.screen == Screen::Karaoke || state.showing(Side::Karaoke);
    let now = (state.playing.track.as_ref().map(|t| t.index)).or(state.queue.current);
    let indices = [
        state.karaoke.start_when_ready,
        state.pending_play.as_ref().map(|p| p.index),
        karaoke::song_index(state).filter(|_| karaoke_shown),
        karaoke::song_index(state)
            .filter(|_| karaoke_shown)
            .map(|i| i + 1),
        now,
        now.map(|i| i + 1),
    ];
    for index in indices.into_iter().flatten() {
        if let Some(p) = state.queue.paths.get(index) {
            push(p);
        }
    }
    for p in &state.verify.recheck {
        push(p);
    }
    let now_ms = state.now_ms;
    let asked = &mut state.verify.asked;
    asked.retain(|p, _| urgent_paths.contains(p));
    for p in &urgent_paths {
        asked.entry(p.clone()).or_insert(now_ms);
    }
    let urgent: Vec<VerifyAsk> = (urgent_paths.iter())
        .map(|p| verify_ask(state, p, true))
        .collect();
    if urgent != state.verify.urgent {
        state.verify.urgent.clone_from(&urgent);
        fx.push(Effect::VerifyUrgent(urgent));
    }

    let mut visible_paths: Vec<&PathBuf> = Vec::new();
    if state.showing(Side::Queue) {
        let height = list_height(state, Side::Queue);
        let (_, scroll) = list_cursor(state, Side::Queue);
        for p in state.queue.paths.iter().skip(scroll).take(height) {
            if needs_verify(state, p) && !urgent_paths.contains(p) && !visible_paths.contains(&p) {
                visible_paths.push(p);
            }
        }
    }
    let visible: Vec<VerifyAsk> = (visible_paths.iter())
        .map(|p| verify_ask(state, p, false))
        .collect();
    if visible != state.verify.visible {
        state.verify.visible.clone_from(&visible);
        fx.push(Effect::VerifyVisible(visible));
    }

    if state.verify.bg_sent_epoch != Some(state.verify.bg_epoch) {
        let source = if state.prepared.order.is_empty() {
            &state.queue.paths
        } else {
            &state.prepared.order
        };
        let mut seen = HashSet::new();
        let background: Vec<VerifyAsk> = (source.iter())
            .filter(|p| needs_verify(state, p) && seen.insert(*p))
            .map(|p| verify_ask(state, p, true))
            .collect();
        state.verify.bg_sent_epoch = Some(state.verify.bg_epoch);
        if background != state.verify.background {
            state.verify.background.clone_from(&background);
            fx.push(Effect::VerifyBackground(background));
        }
    }
}

/// Requests lazy visual payloads (`outlines`, `lyrics.said`, `StoryTold`,
/// cached `SCENE_PREVIEW`) for visible queue rows missing them.
pub(crate) fn want_display_payloads(state: &mut State, fx: &mut Vec<Effect>) {
    let mut wanted: Vec<(PathBuf, Payloads)> = Vec::new();
    if state.showing(Side::Queue) {
        let height = list_height(state, Side::Queue);
        let (_, scroll) = list_cursor(state, Side::Queue);
        for p in state.queue.paths.iter().skip(scroll).take(height) {
            let Some(facts) = state.facts.get(p) else {
                continue;
            };
            let need = Payloads::of(facts);
            if !need.is_empty() && !wanted.iter().any(|(path, _)| path == p) {
                wanted.push((p.clone(), need));
            }
        }
    }
    if wanted != state.verify.display_payloads {
        state.verify.display_payloads.clone_from(&wanted);
        fx.push(Effect::WantDisplayPayloads(wanted));
    }
}
