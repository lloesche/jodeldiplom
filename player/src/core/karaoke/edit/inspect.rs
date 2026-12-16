//! Inspect: Edit Mode's comparison rows under its waveform, read only
//! (nothing of it changes the draft, nothing is written). What it shows is
//! derived from the state each time it is drawn
//! ([`crate::view::karaoke::inspect`]): the song's takes, the vocal tracks
//! read once it opens ([`Evidence`]), what was saved by hand. Here are its
//! controls: open or closed, the rows hidden, the time view shared by
//! every row, the waveform and the pill lane, the voice solo, and its keys
//! ([`apply`]).
use super::{edit_mode, edit_mut, Effect, State};
use crate::core::keymap::Op;
pub use crate::work::lyrics::tracks::Mark;
use crate::work::lyrics::tracks::{self, row, NoTracks, NotPrepared, Spectrum, VocalTracks};
use jodel_lyrics::Lyrics;
use std::{path::Path, path::PathBuf, sync::Arc};

/// Inspect's controls.
#[derive(Clone, Debug, PartialEq)]
pub enum Act {
    /// Open or collapse the comparison rows.
    Toggle,
    /// Show or hide the rows of a kind.
    Row(TrackKind),
    /// Open or close the list of rows (the Tracks menu).
    Tracks,
    /// The next rows, by as many as show, on a window too short for all.
    Page(usize),
    /// Vertical wheel motion, including fractional trackpad steps.
    Zoom(f64),
    /// A drag of the view starts (the window works out where it goes, by
    /// Edit Mode's time map: [`PanTo`](Act::PanTo)).
    PanStart,
    /// The view dragged: this time held at the usual playhead.
    PanTo(f64),
    /// Keep the view where the pointer released it.
    PanEnd,
    /// A secondary click on empty track seeks and resumes following.
    Jump(f64),
    /// Audition the vocal stem while inspecting.
    Solo,
}

/// What a row of Inspect shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrackKind {
    /// The isolated voice's spectrogram.
    Spectrogram,
    /// The times the text found gives: its words', else its lines'.
    Source,
    /// The raw path of the take shown (else of the aligner the hand work
    /// corrected), before its words were fitted.
    RawCtc,
    /// An aligner's take, by the aligner's version.
    Aligner(u32),
    /// The strongest letter the recogniser heard in each frame.
    Letters,
    /// The recogniser's transcripts of overlapping windows.
    Windows,
    /// The recogniser's transcript of each phrase.
    Asr,
    /// The lyrics last saved by hand, audited.
    Audit,
    /// The lyrics last saved by hand, not audited.
    Saved,
}

impl TrackKind {
    /// Whether it is a recogniser's transcripts: each describes a whole
    /// clip, and clips may overlap (one row, each clip's text over it).
    pub fn transcript(self) -> bool {
        matches!(self, TrackKind::Windows | TrackKind::Asr)
    }
}

/// A row of Inspect: what it shows, its marks in the order they start, and
/// the voice's spectrogram where it is one.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    /// What it shows.
    pub kind: TrackKind,
    /// Its marks, in the order they start.
    pub marks: Arc<Vec<Mark>>,
    /// The spectrogram it draws, where it is one.
    pub spectrum: Option<Arc<Spectrum>>,
}
impl Track {
    /// A row of `kind` with `marks` (those with times that are numbers), in
    /// the order they start; none where none are left.
    pub(crate) fn of(kind: TrackKind, marks: Vec<Mark>) -> Option<Track> {
        let marks = row(marks);
        (!marks.is_empty()).then(|| Track {
            kind,
            marks: Arc::new(marks),
            spectrum: None,
        })
    }

    /// How many of a row's heights it takes: a spectrogram three.
    pub fn units(&self) -> usize {
        if self.spectrum.is_some() {
            3
        } else {
            1
        }
    }
}

/// What the queue's preparation kept of the song's voice, compact: the
/// recogniser's rows and the voice's spectrogram. The editor never owns a
/// model or the emission matrix.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Evidence {
    /// Its rows.
    pub(crate) tracks: Vec<Track>,
}
impl Evidence {
    /// What Inspect shows of a song's vocal tracks: the spectrogram first,
    /// where there is one, then the rows of marks (one of a name this
    /// player does not know left out: [`tracks::kind`]).
    pub fn of(vocal: VocalTracks) -> Evidence {
        let spectrum = (!vocal.spectrum.0.is_empty()).then(|| voice(vocal.spectrum));
        let rows = vocal.rows.into_iter().filter_map(|(name, marks)| {
            Some(Track {
                kind: tracks::kind(&name)?,
                marks: Arc::new(marks),
                spectrum: None,
            })
        });
        Evidence {
            tracks: spectrum.into_iter().chain(rows).collect(),
        }
    }
}

/// The voice's spectrogram as a row.
fn voice(spectrum: Spectrum) -> Track {
    Track {
        kind: TrackKind::Spectrogram,
        marks: Arc::default(),
        spectrum: Some(Arc::new(spectrum)),
    }
}

/// Inspect's state in Edit Mode: open or not and its controls, and the
/// vocal tracks read.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Inspector {
    /// Whether its rows show.
    pub open: bool,
    /// The time view the rows, the waveform and the pill lane share.
    pub view: crate::core::timeview::TimeView,
    /// Whether the list of rows (the Tracks menu) is open.
    pub tracks: bool,
    /// Whether the voice plays alone.
    pub solo: bool,
    /// The song's lyrics as Edit Mode found them: the take whose raw path
    /// shows where no other is shown.
    pub original: Option<Arc<Lyrics>>,
    /// How far on the rows are paged on a window too short for all of them
    /// (counted round them).
    pub offset: usize,
    /// Log base two of the time scale, shared by every track.
    pub(super) zoom: f64,
    /// The kinds of rows hidden.
    pub hidden: Vec<TrackKind>,
    /// Where the read of the song's vocal tracks stands.
    pub read: Read,
}

/// Where Inspect's read of the song's vocal tracks stands.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Read {
    /// Not asked for yet (Inspect not opened on the song).
    #[default]
    Unasked,
    /// Asked for, by the read's number.
    Pending(u64),
    /// Read: what shows.
    Shown(Arc<Evidence>),
    /// The song's preparation has not kept them yet: why, and why it gave
    /// up on them this run where it did. Its preparation is asked for
    /// (unless it gave up); nothing is made while Inspect shows, and they
    /// are read again once it keeps them ([`prepared`]).
    NotPrepared {
        /// Why.
        why: NotPrepared,
        /// Why preparation gave up on them this run, where it did.
        gave_up: Option<String>,
    },
    /// They could not be read (said as news).
    Unavailable,
}

impl Read {
    /// The read waited for, by its number.
    pub fn pending(&self) -> Option<u64> {
        match self {
            Read::Pending(id) => Some(*id),
            _ => None,
        }
    }

    /// What shows, where they were read.
    pub fn shown(&self) -> Option<&Arc<Evidence>> {
        match self {
            Read::Shown(ev) => Some(ev),
            _ => None,
        }
    }
}
/// Inspect's zoom of Edit Mode's lanes: how many times as wide as Karaoke
/// mode's they are (1: the same), about the time held at the usual playhead
/// (none: the one heard, the view following it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Zoom {
    /// How many times as wide.
    pub by: f64,
    /// The time held at the usual playhead, if any.
    pub held: Option<f64>,
}

impl Zoom {
    /// The time at the usual playhead, `heard` seconds into the song.
    pub fn focus(self, heard: f64) -> f64 {
        self.held.unwrap_or(heard)
    }
}

impl Inspector {
    /// Its zoom of Edit Mode's lanes (without easing evaluation, for tests).
    #[cfg(test)]
    pub fn lane_zoom(&self) -> Zoom {
        Zoom {
            by: self.magnification(),
            held: self.view.leading(0., None),
        }
    }

    /// Its zoom of Edit Mode's lanes at `now_ms`, with `heard` seconds into
    /// the song: smoothly eased while a right-click jump is in progress.
    pub fn lane_zoom_at(&self, now_ms: u64, heard: f64) -> Zoom {
        let held = if self.view.is_easing(now_ms) {
            self.view.leading_at(0., Some(heard), now_ms)
        } else {
            self.view.leading(0., None)
        };
        Zoom {
            by: self.magnification(),
            held,
        }
    }

    /// How much the time scale is magnified (1: the game's).
    pub fn magnification(&self) -> f64 {
        self.zoom.exp2()
    }
}

/// Whether the voice plays alone: Inspect open with its solo on, on Edit
/// Mode's song, with nothing keeping the voice from playing alone.
pub(crate) fn solo(state: &State) -> bool {
    edit_mode(state).is_some_and(|e| e.inspector.open && e.inspector.solo)
        && super::on_its_song(state)
        && crate::core::stems::solo_issue(state).is_none()
}

/// The song's vocal tracks asked for, by a new number.
fn request(state: &mut State, fx: &mut Vec<Effect>) {
    state.karaoke.take_serial += 1;
    let id = state.karaoke.take_serial;
    if let Some(e) = edit_mut(state) {
        e.inspector.read = Read::Pending(id);
        fx.push(Effect::InspectVoice(e.editor.path.clone(), id));
    }
}

/// The keys Inspect takes in Edit Mode, before Edit Mode's own: while its
/// list of rows is open, `esc` and `home` close it and the keys that would
/// change the draft do nothing; `z` the game's zoom again and `.` the
/// playhead followed again (not while anything is held or the view
/// panned). Whether it took `op`.
pub(super) fn apply(state: &mut State, op: Op) -> bool {
    let Some(e) = edit_mut(state) else {
        return false;
    };
    let idle = !e.holding() && !e.inspector.view.panning();
    let i = &mut e.inspector;
    match op {
        Op::Back | Op::KaraokeEdit if i.tracks => i.tracks = false,
        Op::KaraokeEditDelete | Op::Undo | Op::Redo if i.tracks => {}
        Op::KaraokeEditZoomReset if idle => {
            i.zoom = 0.;
            i.view.cancel_ease();
        }
        Op::KaraokeEditFollow if idle => i.view.follow(),
        Op::KaraokeEditZoomReset | Op::KaraokeEditFollow => {}
        _ => return false,
    }
    true
}
/// The vocal tracks read for request `id` of the song at `path`: taken
/// where they are the read waited for (an older one, or another song's,
/// dropped). Not prepared yet: said on Inspect's panel (not as news), read
/// again once its preparation keeps them ([`prepared`]).
pub(crate) fn read(
    state: &mut State,
    (path, id): (PathBuf, u64),
    result: Result<Arc<Evidence>, NoTracks>,
) {
    let Some(i) = edit_mut(state)
        .filter(|e| e.editor.path == path)
        .map(|e| &mut e.inspector)
        .filter(|i| i.read.pending() == Some(id))
    else {
        return;
    };
    match result {
        Ok(ev) => i.read = Read::Shown(ev),
        Err(NoTracks::NotPrepared { why, gave_up }) => i.read = Read::NotPrepared { why, gave_up },
        Err(NoTracks::Unavailable(why)) => {
            i.read = Read::Unavailable;
            state.info(why);
        }
    }
}

/// What the song at `path`'s preparation of its vocal tracks came to
/// ([`crate::core::Action::TracksPrepared`]): kept (`Ok`), read again where
/// Edit Mode is on it and found it not prepared, or is reading it now (that
/// read may have begun before they were kept: its answer, by an older
/// number, is dropped), and while Inspect is closed, read when it opens;
/// given up on this run (`Err`: why), said where it shows not prepared.
pub(crate) fn prepared(
    state: &mut State,
    path: &Path,
    outcome: Result<(), String>,
    fx: &mut Vec<Effect>,
) {
    let Some(i) = edit_mut(state)
        .filter(|e| e.editor.path == path)
        .map(|e| &mut e.inspector)
    else {
        return;
    };
    match (outcome, &mut i.read) {
        (Err(why), Read::NotPrepared { gave_up, .. }) => {
            *gave_up = Some(why);
            return;
        }
        (Ok(()), Read::NotPrepared { .. } | Read::Pending(_)) => {}
        _ => return,
    }
    i.read = Read::Unasked;
    if i.open {
        request(state, fx);
    }
}
/// Carries out `a`.
pub(super) fn handle(state: &mut State, a: Act, fx: &mut Vec<Effect>) {
    if matches!(a, Act::Solo)
        && edit_mode(state).is_some_and(|e| !e.inspector.solo)
        && crate::core::stems::solo_issue(state).is_some()
    {
        return;
    }
    use crate::core::karaoke;
    let seekable = super::seekable(state);
    let duration = if super::active_track(state) {
        state.playing.duration()
    } else {
        None
    }
    .or_else(|| karaoke::rhythm_of(state).map(|r| r.length()))
    .filter(|&t| t > 0.)
    .unwrap_or(f64::INFINITY);
    let now_ms = super::clock_ms(state);
    let heard = state.heard();
    let Some(e) = edit_mut(state) else { return };
    let dragging = e.holding();
    let i = &mut e.inspector;
    match a {
        Act::Toggle => {
            i.open = !i.open;
            i.solo = false;
            i.tracks = false;
            let asked = matches!(i.read, Read::Pending(_) | Read::Shown(_));
            if i.open && !asked {
                request(state, fx)
            }
        }
        Act::PanStart if !dragging => {
            if i.view.is_easing(now_ms) {
                let at = i.lane_zoom_at(now_ms, heard).focus(heard);
                i.view.hold(at);
            }
            i.view.start_drag();
        }
        Act::PanTo(focus) if i.view.panning() && focus.is_finite() => {
            i.view.hold(focus.clamp(0., duration));
        }
        Act::PanEnd => i.view.end_pan(),
        Act::Jump(time) if seekable && time.is_finite() => {
            let target = time.clamp(0., duration);
            let from = i.lane_zoom_at(now_ms, heard).focus(heard);
            if (target - from).abs() > 1e-6 {
                i.view.ease_follow(from, now_ms, Some(target));
            } else {
                i.view.follow();
            }
            state.playing.position = target;
            state.playing.forget_anchor();
            fx.push(Effect::Engine(jodel_playback::Command::Seek(target)));
        }
        Act::Zoom(lines) if !dragging && !i.view.panning() && lines.is_finite() => {
            i.zoom = (i.zoom + lines / 8.).clamp(-2., 4.);
            i.view.cancel_ease();
        }
        Act::Solo if i.open => i.solo = !i.solo,
        Act::Page(count) => i.offset += count,
        Act::Tracks if i.open => i.tracks = !i.tracks,
        Act::Row(kind) => {
            i.offset = 0;
            if i.hidden.contains(&kind) {
                i.hidden.retain(|k| *k != kind)
            } else {
                i.hidden.push(kind)
            }
        }
        _ => {}
    }
}
