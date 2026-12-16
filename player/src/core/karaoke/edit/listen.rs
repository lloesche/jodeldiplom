//! A right-click on the pill box heard ([`EditAct::Listen`]): a word's
//! stretch or a label's, the song's mix or its voice alone ([`Hear`]);
//! while the song plays, a seek there instead (whichever was asked).

use super::*;

/// What a right-click on the pill box hears: the song's mix, or its voice
/// alone (its vocal stem, as Inspect's Solo vocals plays it: the mix where
/// the song has none). Shift held, the voice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Hear {
    /// The mix.
    #[default]
    Mix,
    /// The voice alone.
    Voice,
}

/// What a right-click on the pill box is on: a word (the `word`th of the
/// `line`th line with words, as the stage counts them), or a label (by its
/// place among the song's labels).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clip {
    /// A word.
    Word(usize, usize),
    /// A label.
    Label(usize),
}

/// What an excerpt is of: a word of the timing shown (and its text then),
/// or a label.
#[derive(Clone, Debug, PartialEq)]
pub enum Excerpt {
    /// A word.
    Word {
        /// Where.
        at: WordAt,
        /// Its text then.
        text: String,
    },
    /// A label.
    Label(labels::Label),
}

/// An excerpt asked for ([`Effect::Audition`]), as it was then: it plays
/// while what it is of is still shown so ([`EditMode::heard`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Audition {
    /// The timing shown.
    pub(crate) showing: Showing,
    /// What it is of.
    pub(crate) of: Excerpt,
    /// Its times.
    pub(crate) span: std::ops::Range<f64>,
    /// What of the song is heard.
    pub(crate) hear: Hear,
}

/// An excerpt still playing ([`EditMode::heard`]): the word it is of (none:
/// a label's stretch), and what of the song is heard.
pub(crate) struct Heard<'a> {
    /// The word.
    pub word: Option<&'a jodel_lyrics::Word>,
    /// What of the song.
    pub hear: Hear,
}

impl EditMode {
    /// What `clip` plays, while it is still shown as it was asked (a word:
    /// the same take, text and times, its levels following the word's as
    /// they change; a label: the same label); none once it is not.
    pub(crate) fn heard(&self, clip: &Audition) -> Option<Heard<'_>> {
        if self.showing != clip.showing {
            return None;
        }
        let word = match &clip.of {
            Excerpt::Word { at, text } => Some(self.displayed().word(*at).filter(|w| {
                w.text == *text && w.start == Some(clip.span.start) && w.end == Some(clip.span.end)
            })?),
            Excerpt::Label(label) => {
                self.labels.list().contains(label).then_some(())?;
                None
            }
        };
        Some(Heard {
            word,
            hear: clip.hear,
        })
    }
}

/// A transport event can arrive before TrackStarted or while the next
/// song is held in the editor. Only the matching loaded song can seek.
pub(super) fn active_track(state: &State) -> bool {
    state.playing.track.as_ref().is_some_and(|track| {
        Some(track.index) == song_index(state)
            && edit_mode(state).is_some_and(|e| track.info.path == e.editor.path)
    })
}

/// Whether a click may seek the song: it is loaded, Edit Mode's, and the
/// engine takes a seek now.
pub(super) fn seekable(state: &State) -> bool {
    state.playing.state != PlayState::Stopped
        && !crate::core::karaoke::seek_refused(state)
        && active_track(state)
}

/// `clip`'s stretch heard (a word of the take shown, a label's): a playing
/// song seeks there and carries on; otherwise it is auditioned on its own
/// input, `hear` heard, leaving the transport and the draft untouched.
pub(super) fn listen(state: &mut State, clip: Clip, hear: Hear, fx: &mut Vec<Effect>) {
    let Some(e) = edit_mode(state).filter(|e| matches!(e.doing, Doing::Idle) && on_its_song(state))
    else {
        return;
    };
    let (of, times, untimed) = match clip {
        Clip::Word(line, word) => {
            let lyrics = e.displayed();
            let Some(line) = sung_line(lyrics, line) else {
                return;
            };
            let Some(w) = lyrics.lines[line].words.get(word) else {
                return;
            };
            let at = WordAt { line, word };
            let text = w.text.clone();
            let times = w.start.zip(w.end);
            (
                Excerpt::Word { at, text },
                times,
                "This word has no timed interval",
            )
        }
        Clip::Label(k) => {
            let Some(l) = e.labels.get(k) else {
                return;
            };
            let times = Some((l.start, l.end));
            (Excerpt::Label(l), times, "This label has no length")
        }
    };
    let Some((a, b)) = times.filter(|(a, b)| a.is_finite() && b.is_finite() && *a >= 0. && a < b)
    else {
        return state.info(untimed);
    };
    if state.playing.state == PlayState::Playing {
        if !seekable(state) {
            return;
        }
        let now_ms = clock_ms(state);
        let heard = state.heard();
        if let Some(e) = edit_mut(state) {
            let from = e.inspector.lane_zoom_at(now_ms, heard).focus(heard);
            if (a - from).abs() > 1e-6 {
                e.inspector.view.ease_follow(from, now_ms, Some(a));
            } else {
                e.inspector.view.follow();
            }
        }
        state.playing.position = a;
        state.playing.forget_anchor();
        fx.push(Effect::Engine(Command::Seek(a)));
    } else {
        let clip = Audition {
            showing: e.showing,
            of,
            span: a..b,
            hear,
        };
        fx.push(Effect::Audition(e.editor.path.clone(), clip));
    }
}
