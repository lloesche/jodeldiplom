//! The queue status cache's life in the app: display hints read from it as
//! songs are queued ([`core::hydrate`]), the checker and the display
//! payload loader fed, the global stamps followed as what they are made of
//! changes (a stamp moved: its domain checked again, the one invalidation
//! there is), and the checks core takes written back
//! ([`Effect::CacheVerified`]): the checker is the cache's one source, so
//! only what is kept on disk is ever cached. The cache is encoded here and
//! written on a thread of its own (with the index's id), a few seconds after
//! it changed and as the app ends.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use super::App;
use crate::core::{self, Action, Job, LyricsFacts, RhythmRecipe, StoryFact};
use crate::store::song::{Check, SongKey, Songs};
use crate::store::status::{GlobalStamps, StampInputs, StatusCache};
use crate::work::lyrics::WordTimer;
use crate::work::outbox::Outbox;
use crate::work::status::{
    DisplayPayloadAsk, DisplayPayloadLoader, Domain, Payloads, SongVerified, StatusVerifier,
    VerifyAsk, VerifyConfig,
};

/// How long the cache waits, changed, before it is written.
const STATUS_CACHE_DEBOUNCE: Duration = Duration::from_secs(5);

/// How often the word timer is asked whether it can run (its model put in
/// or gone): a look at the disk, never at every action.
const SPEECH_EVERY: Duration = Duration::from_secs(10);

/// The queue status cache, its stamps, the checker and the display payload
/// loader, held by [`App`].
pub(super) struct StatusSubsystem {
    /// The cache (none without a songs' folder).
    cache: Option<StatusCache>,
    /// The global stamps as they are now.
    stamps: GlobalStamps,
    /// What the stamps and the checker's settings were last made of.
    made_of: Option<MadeOf>,
    /// When the cache changed first since it was last written.
    dirty_since: Option<Instant>,
    /// The checker (none without a songs' folder: every song owes all).
    verifier: Option<StatusVerifier>,
    /// The loader of the queue rows' pictures and tooltips.
    display_payloads: Option<DisplayPayloadLoader>,
    /// The queued songs given their hints this session.
    hydrated: HashSet<PathBuf>,
    /// The queue's epoch ([`core::work::VerifyState::bg_epoch`]) the hints
    /// were last given for.
    hydrated_at: Option<u64>,
    /// The word timer, asked whether it can run now.
    lyrics_timer: Option<Arc<dyn WordTimer>>,
    /// Whether it could when last asked, and when that was.
    speech: Option<(bool, Instant)>,
    /// Whether the speech recogniser is installed.
    has_asr_model: bool,
    /// The thread the cache is written on.
    writer: Option<Writer>,
}

impl StatusSubsystem {
    /// The subsystem over `songs` (none: no cache, no checker).
    pub(super) fn new(
        songs: Option<&Songs>,
        outbox: &Outbox,
        lyrics_timer: Option<Arc<dyn WordTimer>>,
        has_asr_model: bool,
    ) -> StatusSubsystem {
        StatusSubsystem {
            cache: songs.map(|s| StatusCache::load(s.dir(), s.index_id())),
            stamps: GlobalStamps::default(),
            made_of: None,
            dirty_since: None,
            verifier: (songs.cloned())
                .map(|s| StatusVerifier::new(s, outbox.clone(), VerifyConfig::default())),
            display_payloads: (songs.cloned())
                .map(|s| DisplayPayloadLoader::new(s, outbox.clone())),
            hydrated: HashSet::new(),
            hydrated_at: None,
            lyrics_timer,
            speech: None,
            has_asr_model,
            writer: songs.cloned().and_then(Writer::start),
        }
    }

    /// The cache's last write waited for (the app ending).
    pub(super) fn stop_writing(&mut self) {
        self.writer = None;
    }
}

/// What the global stamps and the checker's settings are made of, compared
/// after each action: they are made again only as it changes.
#[derive(Clone, PartialEq)]
struct MadeOf {
    recipe: Option<RhythmRecipe>,
    aligners: Vec<u32>,
    online: bool,
    speech: bool,
    story_mode: bool,
    preparing: Vec<Job>,
    looks_enabled: bool,
    moods: bool,
    theme: &'static str,
    looks: u64,
}

impl App {
    /// What the stamps and the checker's settings are made of now.
    fn made_of(&self) -> MadeOf {
        let state = &self.state;
        MadeOf {
            recipe: (state.config.bpm)
                .then(|| core::work::rhythm_recipe(state))
                .flatten(),
            aligners: state.config.karaoke_aligners.clone(),
            online: state.config.karaoke_online,
            speech: self.status.speech.is_some_and(|(ready, _)| ready),
            story_mode: state.config.story_mode,
            preparing: state.preparing.clone(),
            looks_enabled: state.look_strengths.enabled,
            moods: self.stories.is_some(),
            theme: state.theme().name,
            looks: state.looks.stored_revision(),
        }
    }

    /// The five global stamps of `made`.
    fn stamps_of(&self, made: &MadeOf) -> GlobalStamps {
        let looks = crate::work::look_strengths::theme_looks_fingerprint(
            self.state.theme(),
            &self.state.looks,
        );
        GlobalStamps::compute(&StampInputs {
            rhythm_recipe: made.recipe.as_ref(),
            karaoke_aligners: &made.aligners,
            karaoke_online: made.online,
            has_speech_model: made.speech,
            has_asr_model: self.status.has_asr_model,
            story_mode: made.story_mode,
            theme_looks_fingerprint: looks,
        })
    }

    /// The checker's settings of `made`.
    fn verify_config(&self, made: &MadeOf) -> VerifyConfig {
        let state = &self.state;
        let default_aligner = (self.status.lyrics_timer.as_deref())
            .filter(|t| t.ready())
            .map(WordTimer::maker);
        let compare_aligners = crate::work::lyrics::aligners::selected(&made.aligners)
            .into_iter()
            .skip(1)
            .map(|a| a.version())
            .collect();
        VerifyConfig {
            rhythm_recipe: made.recipe.clone(),
            lyrics_enabled: state.prepares(Job::Lyrics),
            default_aligner,
            compare_aligners,
            story_enabled: state.prepares(Job::Story),
            check_moods: made.moods,
            looks_enabled: made.looks_enabled && state.config.bpm && state.prepares(Job::Rhythm),
            theme_looks: crate::work::look_strengths::theme_looks_of(state.theme(), &state.looks)
                .into(),
        }
    }

    /// Hints for the songs a playlist read or a folder walked brings, given
    /// before the action is taken, so the play gate settling in it sees them.
    pub(super) fn pre_hydrate_incoming(&mut self, action: &Action) {
        let paths = match action {
            Action::PlaylistRead {
                tracks: Ok(paths), ..
            }
            | Action::Walked { paths, .. } => paths.as_slice(),
            _ => return,
        };
        let (Some(songs), Some(cache)) = (&self.songs, &self.status.cache) else {
            return;
        };
        let now = crate::work::lyrics::store::now();
        let stamps = &self.status.stamps;
        core::work::hydrate(
            &mut self.state,
            paths,
            |p| songs.key(p, Check::Known).ok().flatten(),
            cache,
            stamps,
            now,
        );
        self.status.hydrated.extend(paths.iter().cloned());
    }

    /// After each action: the stamps and the checker's settings made again
    /// where what they are made of changed (a domain whose stamp moved
    /// checked again), and the queue's new songs given their hints (only as
    /// the queue changed); what to check asked for anew where either was.
    pub(super) fn follow_status(&mut self) {
        let asked = self.status.speech.map(|(_, at)| at);
        if asked.is_none_or(|at| self.clock.since(at) >= SPEECH_EVERY) {
            let ready = (self.status.lyrics_timer.as_deref()).is_some_and(WordTimer::ready);
            self.status.speech = Some((ready, self.clock.now()));
        }
        let made = self.made_of();
        let mut changed = false;
        if self.status.made_of.as_ref() != Some(&made) {
            let stamps = self.stamps_of(&made);
            if let Some(verifier) = &self.status.verifier {
                verifier.set_config(self.verify_config(&made));
            }
            self.status.made_of = Some(made);
            // A check under way by the settings before is not taken.
            core::work::settings_changed(&mut self.state);
            changed = true;
            let old = std::mem::replace(&mut self.status.stamps, stamps);
            let moved = [
                (Domain::Rhythm, old.rhythm != stamps.rhythm),
                (Domain::Lyrics, old.lyrics != stamps.lyrics),
                (Domain::Story, old.story != stamps.story),
                (Domain::Looks, old.looks != stamps.looks),
            ];
            for (domain, _) in moved.into_iter().filter(|(_, moved)| *moved) {
                core::work::invalidate_domain(&mut self.state, domain);
                changed = true;
            }
            if old != stamps {
                self.status.hydrated.clear();
                self.status.hydrated_at = None;
            }
        }
        if self.status.hydrated_at != Some(self.state.verify.bg_epoch) {
            self.hydrate_queue();
            changed = true;
        }
        if changed {
            let mut fx = Vec::new();
            core::work::want_verify(&mut self.state, &mut fx);
            core::work::want_display_payloads(&mut self.state, &mut fx);
            for effect in fx {
                self.run(effect);
            }
        }
    }

    /// `state` shown as it is (the shots' and the screens' tests'): taken
    /// as made under its own settings, so what its checks are made of is
    /// recorded from it and none of its songs is checked again for it.
    pub(crate) fn show(&mut self, state: core::State) {
        self.state = state;
        let made = self.made_of();
        self.status.stamps = self.stamps_of(&made);
        if let Some(verifier) = &self.status.verifier {
            verifier.set_config(self.verify_config(&made));
        }
        self.status.made_of = Some(made);
    }

    /// Hints for the queued songs not given theirs yet; the play gate
    /// settled on them.
    fn hydrate_queue(&mut self) {
        self.status.hydrated_at = Some(self.state.verify.bg_epoch);
        let (Some(songs), Some(cache)) = (&self.songs, &self.status.cache) else {
            return;
        };
        let queued: HashSet<&PathBuf> = self.state.queue.paths.iter().collect();
        self.status.hydrated.retain(|p| queued.contains(p));
        let fresh: Vec<PathBuf> = (self.state.queue.paths.iter())
            .filter(|p| !self.status.hydrated.contains(*p))
            .cloned()
            .collect();
        if fresh.is_empty() {
            return;
        }
        let now = crate::work::lyrics::store::now();
        let stamps = &self.status.stamps;
        core::work::hydrate(
            &mut self.state,
            &fresh,
            |p| songs.key(p, Check::Known).ok().flatten(),
            cache,
            stamps,
            now,
        );
        self.status.hydrated.extend(fresh);
        let mut fx = Vec::new();
        core::play_gate::settle(&mut self.state, &mut fx);
        for effect in fx {
            self.run(effect);
        }
    }

    /// `asks` given to the checker by `set`; with no songs' folder (nothing
    /// kept to check), each answered at once: every domain owed.
    pub(super) fn ask_verify(
        &self,
        asks: Vec<VerifyAsk>,
        set: fn(&StatusVerifier, Vec<VerifyAsk>),
    ) {
        match &self.status.verifier {
            Some(verifier) => set(verifier, asks),
            None => {
                for ask in &asks {
                    let answer = SongVerified::unindexed(ask);
                    self.outbox.send(Action::SongVerified(Box::new(answer)));
                }
            }
        }
    }

    /// Asks the display payload loader for the rows' payloads.
    pub(super) fn dispatch_display_payloads(&self, asks: Vec<(PathBuf, Payloads)>) {
        let (Some(loader), Some(songs)) = (&self.status.display_payloads, &self.songs) else {
            return;
        };
        let asks: Vec<DisplayPayloadAsk> = asks
            .into_iter()
            .filter_map(|(path, need)| {
                let key = songs.key(&path, Check::Known).ok()??;
                (!need.is_empty()).then_some(DisplayPayloadAsk { path, key, need })
            })
            .collect();
        loader.want(asks);
    }

    /// A check core took, into the cache: each domain checked done under the
    /// stamp it is made by now, one checked owed not (failures, offline
    /// answers, a story told not now are never cached: none is kept).
    pub(super) fn cache_verified(&mut self, v: &SongVerified) {
        let (Some(key), Some(cache)) = (v.key, &mut self.status.cache) else {
            return;
        };
        let stamps = self.status.stamps;
        let entry = cache.entries.entry(key).or_default();
        let before = entry.clone();
        let stamp = |slot: &mut u64, now: u64, done: bool| *slot = if done { now } else { 0 };
        if let Some(done) = v.done(Domain::Rhythm) {
            stamp(&mut entry.stamps.rhythm, stamps.rhythm, done);
            if done {
                entry.bpm = v.facts.bpm;
                entry.camelot.clone_from(&v.facts.camelot);
                entry.stems = v.facts.stems == Some(true);
            }
        }
        if let Some(done) = v.done(Domain::Lyrics) {
            let settled = v
                .facts
                .lyrics
                .as_ref()
                .filter(|l| l.how != LyricsFacts::Failed);
            stamp(
                &mut entry.stamps.lyrics,
                stamps.lyrics,
                done && settled.is_some(),
            );
            if let (true, Some(settled)) = (done, settled) {
                entry.lyrics_how = Some(settled.how);
                entry.audited = v.facts.audited;
                entry.lyrics_print = settled.print;
                entry.lyrics_expires_at = v.expires_at;
            }
        }
        if let Some(done) = v.done(Domain::Story) {
            // No story is cached only with lyrics cached under their stamp
            // (never one of lyrics not kept, an offline answer's).
            let lyrics_kept = entry.stamps.lyrics != 0 && entry.stamps.lyrics == stamps.lyrics;
            let fact = v.facts.story.as_ref().filter(|f| match f {
                StoryFact::Made => true,
                StoryFact::NoStory => lyrics_kept,
                StoryFact::NotNow(_) => false,
            });
            stamp(
                &mut entry.stamps.story,
                stamps.story,
                done && fact.is_some(),
            );
            if let (true, Some(fact)) = (done, fact) {
                entry.story = Some(fact.clone());
                entry.picture_count = v.picture_count;
                entry.gaussians_done = v.facts.gaussians_done;
                entry.untagged_stem.clone_from(&v.untagged_stem);
            }
        }
        if let Some(done) = v.done(Domain::Looks) {
            stamp(&mut entry.stamps.looks, stamps.looks, done);
        }

        if *entry != before {
            self.status
                .dirty_since
                .get_or_insert_with(|| self.clock.now());
        }
    }

    /// The cache written where it changed [`STATUS_CACHE_DEBOUNCE`] ago.
    pub(super) fn flush_status_cache_if_due(&mut self) {
        if (self.status.dirty_since)
            .is_some_and(|since| self.clock.since(since) >= STATUS_CACHE_DEBOUNCE)
        {
            self.flush_status_cache();
        }
    }

    /// The cache, changed, encoded (only the songs the index knows) and
    /// handed to its writer.
    pub(super) fn flush_status_cache(&mut self) {
        if self.status.dirty_since.take().is_none() {
            return;
        }
        let (Some(songs), Some(cache), Some(writer)) =
            (&self.songs, &mut self.status.cache, &self.status.writer)
        else {
            return;
        };
        if cache.index_id != songs.index_id() {
            return;
        }
        let known: HashSet<SongKey> = songs.known().into_iter().map(|(_, key)| key).collect();
        cache.entries.retain(|key, _| known.contains(key));
        cache.stamps = self.status.stamps;
        writer.write(cache.to_bytes());
    }
}

/// The thread the cache is written on: the latest bytes handed to it, the
/// index's id first (the cache is matched to it); waited for as it is
/// dropped.
struct Writer {
    to: Option<mpsc::Sender<Vec<u8>>>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Writer {
    /// The writer of `songs`' cache (none where no thread starts).
    fn start(songs: Songs) -> Option<Writer> {
        let (to, from) = mpsc::channel::<Vec<u8>>();
        let thread = thread::Builder::new()
            .name("status cache".into())
            .spawn(move || {
                while let Ok(mut bytes) = from.recv() {
                    while let Ok(newer) = from.try_recv() {
                        bytes = newer;
                    }
                    songs.persist_index_id();
                    if let Err(e) = StatusCache::write(songs.dir(), &bytes) {
                        crate::trace::note(format_args!("status cache: not written: {e}"));
                    }
                }
            });
        match thread {
            Ok(thread) => Some(Writer {
                to: Some(to),
                thread: Some(thread),
            }),
            Err(e) => {
                crate::trace::note(format_args!("status cache: no thread to write it: {e}"));
                None
            }
        }
    }

    /// `bytes` to be written.
    fn write(&self, bytes: Vec<u8>) {
        if let Some(to) = &self.to {
            let _ = to.send(bytes);
        }
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.to = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
