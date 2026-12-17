//! The checker ([`StatusVerifier`]): each queued song's kept work read off
//! its folder by each domain's own rule of done, in three tiers (`Urgent` >
//! `Visible` > `Background`), a check of a lower tier given up between its
//! domains for one of the first.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

use jodel_rhythm::waveform::Waveform;
use jodel_rhythm::Analysis;

use super::{Domain, Domains, Extra, Extras, SongVerified, VerifyAsk};
use crate::core::story::Song;
use crate::core::{Action, RhythmFacts, RhythmRecipe, StoryFact};
use crate::store::song::{self, Check, Songs};
use crate::work::outbox::Outbox;
use crate::work::story::worker::stand::{self, Stand};
use crate::work::{look_strengths, lyrics, rhythm, Queue};

/// The settings the checks are made by.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VerifyConfig {
    /// The rhythm's recipe (none: beats are not prepared now).
    pub rhythm_recipe: Option<RhythmRecipe>,
    /// Whether lyrics are prepared.
    pub lyrics_enabled: bool,
    /// What times the words now (none: nothing can).
    pub default_aligner: Option<jodel_lyrics::Maker>,
    /// The comparison aligners' versions asked for.
    pub compare_aligners: Vec<u32>,
    /// Whether stories are prepared.
    pub story_enabled: bool,
    /// Whether a song's moods are owed (their model there).
    pub check_moods: bool,
    /// Whether look strengths are measured.
    pub looks_enabled: bool,
    /// The themes' looks they are measured for.
    pub theme_looks: Arc<[jodel_looks::Look]>,
}

/// The tier a check is asked in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    /// The songs about to play or sing: before all else, and given up for
    /// by the others.
    Urgent,
    /// The queue's rows on screen (the latest ask only).
    Visible,
    /// The rest of the queue, once a session.
    Background,
}

#[derive(Default)]
struct Asked {
    urgent: VecDeque<VerifyAsk>,
    visible: VecDeque<VerifyAsk>,
    background: VecDeque<VerifyAsk>,
    urgent_seq: u64,
    visible_gen: u64,
    background_gen: u64,
    config: VerifyConfig,
}

/// The checker's thread.
pub struct StatusVerifier {
    queue: Arc<Queue<Asked>>,
    urgent_seq: Arc<AtomicU64>,
}

impl StatusVerifier {
    /// Starts the thread over `songs`, each check told on `outbox`
    /// ([`Action::SongVerified`]).
    pub fn new(songs: Songs, outbox: Outbox, config: VerifyConfig) -> StatusVerifier {
        let queue = Arc::new(Queue::new(Asked {
            config,
            ..Asked::default()
        }));
        let urgent_seq = Arc::new(AtomicU64::new(0));
        let (q, seq) = (Arc::clone(&queue), Arc::clone(&urgent_seq));
        thread::Builder::new()
            .name("status-verifier".into())
            .spawn(move || run(&q, &seq, &songs, &outbox))
            .expect("a thread for status verifier");
        StatusVerifier { queue, urgent_seq }
    }

    /// The settings checks are made by from now on.
    pub fn set_config(&self, config: VerifyConfig) {
        self.queue.change(|s| s.config = config);
    }

    /// The urgent checks, in place of those before; a check of a lower tier
    /// under way gives way to them.
    pub fn set_urgent(&self, asks: Vec<VerifyAsk>) {
        let non_empty = !asks.is_empty();
        self.queue.change(|s| {
            s.urgent = asks.into();
            if non_empty {
                s.urgent_seq = s.urgent_seq.wrapping_add(1);
                self.urgent_seq.store(s.urgent_seq, Ordering::Release);
            }
        });
    }

    /// The checks of the rows on screen, in place of those before.
    pub fn set_visible(&self, asks: Vec<VerifyAsk>) {
        self.queue.change(|s| {
            s.visible = asks.into();
            s.visible_gen = s.visible_gen.wrapping_add(1);
        });
    }

    /// The checks of the rest of the queue, in place of those before.
    pub fn set_background(&self, asks: Vec<VerifyAsk>) {
        self.queue.change(|s| {
            s.background = asks.into();
            s.background_gen = s.background_gen.wrapping_add(1);
        });
    }
}

impl Drop for StatusVerifier {
    fn drop(&mut self) {
        self.queue.stop();
    }
}

fn run(queue: &Queue<Asked>, urgent_seq: &AtomicU64, songs: &Songs, outbox: &Outbox) {
    while let Some((tier, ask, config, seen, lane_gen)) = queue.next(|s| {
        let (tier, ask, lane_gen) = if let Some(ask) = s.urgent.pop_front() {
            (Tier::Urgent, ask, 0)
        } else if let Some(ask) = s.visible.pop_front() {
            (Tier::Visible, ask, s.visible_gen)
        } else {
            (
                Tier::Background,
                s.background.pop_front()?,
                s.background_gen,
            )
        };
        Some((tier, ask, s.config.clone(), s.urgent_seq, lane_gen))
    }) {
        let preempted = || {
            tier != Tier::Urgent && (queue.stopped() || urgent_seq.load(Ordering::Acquire) != seen)
        };
        match verify_one(&ask, &config, songs, &preempted) {
            Some(verified) => {
                if !outbox.send(Action::SongVerified(Box::new(verified))) {
                    return;
                }
            }
            // Given way: back at the front of its tier, unless that was
            // asked anew meanwhile.
            None if !queue.stopped() => queue.change(|s| {
                let lane = match tier {
                    Tier::Visible if s.visible_gen == lane_gen => &mut s.visible,
                    Tier::Background if s.background_gen == lane_gen => &mut s.background,
                    _ => return,
                };
                if !lane.iter().any(|a| a.path == ask.path) {
                    lane.push_front(ask);
                }
            }),
            None => {}
        }
    }
}

/// What the domains checked before give those after them.
#[derive(Default)]
struct MadeOf {
    /// The analysis and waveform kept whole.
    rhythm: Option<(Box<Analysis>, Box<Waveform>)>,
    /// The lyrics as settled (`Some(None)`: none, settled so), where done.
    lyrics: Option<Option<jodel_lyrics::Lyrics>>,
    /// The domains not read now: what is made from them is not read now
    /// either (never owed for it).
    unread: Domains,
}

impl MadeOf {
    /// An error where one of `domains` (that `config` prepares) was not
    /// read now.
    fn read(&self, domains: &[Domain]) -> std::io::Result<()> {
        match domains.iter().find(|d| self.unread.has(**d)) {
            Some(d) => Err(std::io::Error::other(format!(
                "what it is made of ({d:?}) could not be read now"
            ))),
            None => Ok(()),
        }
    }
}

/// The check of `ask` by `config`, read off the song's folder (and, once,
/// its file's headers: [`song::info`]); none where `preempted` says it gave
/// way between its domains. Each domain asked is checked by its own rule,
/// in [`Domain::ALL`]'s order, a domain asked for only as what a later one
/// is made from read but not told.
pub(crate) fn verify_one(
    ask: &VerifyAsk,
    config: &VerifyConfig,
    songs: &Songs,
    preempted: &dyn Fn() -> bool,
) -> Option<SongVerified> {
    let mut out = SongVerified::unindexed(ask);
    if preempted() {
        return None;
    }
    let known = songs.entry(&ask.path).is_some();
    let check = if ask.check_fingerprint {
        Check::Now
    } else {
        Check::Once
    };
    let key = match songs.key(&ask.path, check) {
        Ok(Some(key)) => key,
        Ok(None) => {
            out.fingerprint_changed = known;
            return Some(out);
        }
        Err(e) => {
            out.io_error = Some(e.to_string());
            return Some(out);
        }
    };
    out.key = Some(key);
    let folder = songs.folder_of(key);
    let looks = config.looks_enabled && !config.theme_looks.is_empty();
    let prepared = |domain| match domain {
        Domain::Rhythm => config.rhythm_recipe.is_some(),
        Domain::Lyrics => config.lyrics_enabled,
        Domain::Story => config.story_enabled,
        Domain::Looks => looks && config.rhythm_recipe.is_some(),
    };
    // What each domain is read for: told, or made from by one told.
    let read = |domain| {
        let asked = |d| ask.domains.has(d) && prepared(d);
        match domain {
            Domain::Rhythm => asked(Domain::Rhythm) || asked(Domain::Looks),
            Domain::Lyrics => asked(Domain::Lyrics) || asked(Domain::Story) || asked(Domain::Looks),
            other => asked(other),
        }
    };
    let mut made = MadeOf::default();
    for domain in Domain::ALL {
        if !prepared(domain) || !read(domain) {
            continue;
        }
        if preempted() {
            return None;
        }
        let checked = check_domain(domain, ask, config, &folder, &mut made);
        if checked.is_err() {
            made.unread = made.unread.with(Domains::of(domain));
        }
        if !ask.domains.has(domain) {
            continue;
        }
        match checked {
            Ok(Some(found)) => {
                out.set(domain, true);
                found.into(&mut out);
            }
            Ok(None) => out.set(domain, false),
            Err(e) => out.unread(domain, &e),
        }
    }
    Some(out)
}

/// What a domain done adds to its check.
enum Found {
    Rhythm(RhythmFacts),
    Lyrics(lyrics::Stand),
    Story {
        fact: StoryFact,
        pictures: u16,
        untagged: Option<String>,
        extras: Extras,
    },
    Looks,
}

impl Found {
    fn into(self, out: &mut SongVerified) {
        match self {
            Found::Rhythm(facts) => out.facts.analysed(&facts),
            Found::Lyrics(stand) => {
                out.facts.lyrics = Some(stand.settled);
                out.facts.audited = stand.audited;
                out.expires_at = stand.expires_at;
                out.extras = out.extras.with(stand.extras);
            }
            Found::Story {
                fact,
                pictures,
                untagged,
                extras,
            } => {
                out.facts.gaussians_done = fact == StoryFact::Made;
                out.facts.story = Some(fact);
                out.picture_count = pictures;
                out.untagged_stem = untagged;
                out.extras = out.extras.with(extras);
            }
            Found::Looks => {}
        }
    }
}

/// `domain` of the song in `folder` checked by its worker's own rule:
/// done (what it found), owed (none), or not read now; what it gives the
/// domains after it put in `made`.
fn check_domain(
    domain: Domain,
    ask: &VerifyAsk,
    config: &VerifyConfig,
    folder: &std::path::Path,
    made: &mut MadeOf,
) -> std::io::Result<Option<Found>> {
    let lyrics_done = !config.lyrics_enabled || made.lyrics.is_some();
    match domain {
        Domain::Rhythm => {
            let Some(recipe) = &config.rhythm_recipe else {
                return Ok(None);
            };
            match rhythm::stand(folder, recipe)? {
                rhythm::Stand::Kept {
                    whole: Err(why), ..
                } => Err(why),
                rhythm::Stand::Kept {
                    analysis,
                    waveform,
                    whole: Ok(true),
                } => {
                    let facts = RhythmFacts::of(&analysis);
                    made.rhythm = Some((analysis, waveform));
                    Ok(Some(Found::Rhythm(facts)))
                }
                _ => Ok(None),
            }
        }
        Domain::Lyrics => {
            let check = lyrics::Check {
                now: lyrics::store::now(),
                maker: config.default_aligner.as_ref(),
                compare_aligners: &config.compare_aligners,
                waveform: made.rhythm.as_ref().map(|(_, w)| &**w),
            };
            let stand = lyrics::stand(folder, &ask.path, &check)?;
            made.lyrics = stand.as_ref().map(|s| s.lyrics.clone());
            Ok(stand.map(Found::Lyrics))
        }
        Domain::Story => {
            made.read(&[Domain::Lyrics])?;
            if !lyrics_done {
                return Ok(None);
            }
            let lyrics = made.lyrics.clone().flatten();
            let (song, untagged) = match &lyrics {
                Some(lyrics) => {
                    let info = song::info(folder, &ask.path).ok_or_else(|| {
                        std::io::Error::other("its file's headers could not be read")
                    })?;
                    let untagged = info
                        .title
                        .is_none()
                        .then(|| crate::core::story::untitled(&ask.path));
                    (Some(Song::of(&info, &ask.path, lyrics)), untagged)
                }
                None => (None, None),
            };
            let (fact, pictures) = match stand::stand(folder, song.as_ref())? {
                Stand::Made { pictures } => (StoryFact::Made, pictures),
                Stand::NoStory => (StoryFact::NoStory, 0),
                Stand::Owed => return Ok(None),
            };
            let mut extras = Extras::NONE;
            if config.check_moods && !crate::work::moods::is_standing(folder)? {
                extras.insert(Extra::Moods);
            }
            if fact == StoryFact::Made && !crate::work::scenes::preview_standing(folder)? {
                extras.insert(Extra::ScenePreview);
            }
            Ok(Some(Found::Story {
                fact,
                pictures,
                untagged,
                extras,
            }))
        }
        Domain::Looks => {
            made.read(&[Domain::Rhythm, Domain::Lyrics])?;
            let Some((analysis, waveform)) = made.rhythm.as_ref().filter(|_| lyrics_done) else {
                return Ok(None);
            };
            let lyrics = made.lyrics.clone().flatten();
            let curves = look_strengths::curves_of(folder, analysis, waveform, lyrics.as_ref());
            let done = look_strengths::stands(folder, &config.theme_looks, None, curves);
            Ok(done.then_some(Found::Looks))
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::disallowed_methods,
    reason = "tests: audio files and song folders made for the checker"
)]
mod tests;
