//! The Karaoke tab and Karaoke mode ([`crate::core::karaoke`]).
//!
//! The tab is [`tab`]'s model, which the window draws in its own widgets;
//! here is only the voice's lane under the pane ([`voice_plot`]). The mode
//! is [`mode`]'s: one picture over the whole screen ([`KaraokePicture`]:
//! the lyrics, the count-in, the score) that the window draws over the
//! cover's ground, its controls over it; a song's result is [`result`]'s.

use std::sync::Arc;

use crate::core::lanes::{self, Block, WordLines};
use crate::core::{Gpu, Rhythmed, State};
use crate::view::lanes::WavePlot;

mod mode;
mod result;
mod tab;
pub use mode::{
    break_cue, fill_at, hint, line_color, lines_now, picture, points_text, scrolling, sung_on,
    timed_lines, title_and_artist, Cue, KaraokePicture, LineKind, LyricLine, Next, Score, Word,
    BREAK, SCROLL,
};
pub use result::{
    best_words, date_words, plain_lines, result_now, DiplomaWords, ResultShown, DIPLOMA,
};
pub use tab::{
    keys_line, track_id, Control, Enter, Hint, Mic, SliderRow, Switch, Tab, ENTER, MEASURE,
};

/// The song at queue index `index`'s analysis and its waveform with stems,
/// where the voice's lane has them to show.
fn voice_shown(
    state: &State,
    index: usize,
) -> Option<(&Rhythmed, Arc<jodel_rhythm::waveform::Waveform>)> {
    let r = match state.rhythm.get(state.queue.paths.get(index)?)? {
        crate::core::Rhythm::Ready(r) => r,
        _ => return None,
    };
    let waveform = r.waveform.clone().filter(|w| w.stems.is_some())?;
    Some((r, waveform))
}

/// The lyrics shown of the song at queue index `index`, once found.
fn shown_lyrics(state: &State, index: usize) -> Option<Arc<jodel_lyrics::Lyrics>> {
    match crate::core::karaoke::lyrics_of(state, index)? {
        crate::core::karaoke::SongLyrics::Found { shown, .. } => Some(Arc::clone(shown)),
        _ => None,
    }
}

/// What the voice's lane says while it has nothing to show (none while it
/// shows the voice).
pub fn voice_note(state: &State) -> Option<&'static str> {
    let playing = lanes::index(state, Block::Now);
    if playing.and_then(|i| voice_shown(state, i)).is_some() {
        return None;
    }
    Some(match (&state.playing.track, &state.gpu) {
        (None, _) => "The voice and its words show here while a song plays.",
        (_, Gpu::Absent(_)) => "No GPU for the stems: the voice cannot be shown.",
        _ => "The voice and its words show here once the song's stems are in.",
    })
}
/// Cells a second the voice's lane shows without lyrics to fit.
const VOICE_PER: f64 = 6.0;

/// How tall the words on the tab's voice lane are, in cells: large enough
/// to read as they go by, small enough that a song sung fast does not make
/// them race.
pub const VOICE_TEXT: u16 = 2;

/// The span the voice's lane of the song at queue index `index` shows and
/// where it starts: at the zoom that leaves out no word of the song's
/// lyrics, each where it is sung ([`crate::core::lanes::lyrics_per_second`]),
/// with each character `scale` cells wide, the playhead a third of the way
/// in.
pub fn voice_window(state: &State, index: usize, width: u16, heard: f64, scale: u16) -> (f64, f64) {
    use crate::core::lanes::{fitted_words, lyrics_per_second};
    let per = shown_lyrics(state, index)
        .and_then(|l| lyrics_per_second(&fitted_words(&l), WordLines::KARAOKE.rows))
        .unwrap_or(VOICE_PER);
    let span = f64::from(width.max(1)) / (per * f64::from(scale.max(1)));
    let start = (heard - VOICE_LEAD * span).max(0.0);
    (start, start + span)
}
/// The share of the voice lane before the playhead.
pub const VOICE_LEAD: f64 = 1.0 / 3.0;

/// The voice's lane of the song playing, `width` letters wide and `rows`
/// letters' lines high, its words on it as they are sung, `heard` seconds
/// into it; none while it has no stems to show (the tab says why,
/// [`voice_note`]).
pub fn voice_plot(state: &State, width: u16, rows: u16, heard: f64) -> Option<WavePlot> {
    voice_plot_of(
        state,
        lanes::index(state, Block::Now)?,
        (width, rows),
        heard,
    )
}

/// The voice's lane of the song at queue index `index` (the song playing,
/// or the one Karaoke mode is about: Edit Mode's strip), `width` letters
/// wide and `rows` letters' lines high: its waveform, its melody and its
/// words (as shown) round `heard` seconds into it, the playhead there
/// while it is the track played; none while it has no stems to show.
pub fn voice_plot_of(
    state: &State,
    index: usize,
    (width, rows): (u16, u16),
    heard: f64,
) -> Option<WavePlot> {
    use crate::core::lanes::Lane;
    use crate::view::lanes::lane_color;
    use jodel_playback::Stem;
    let (r, waveform) = voice_shown(state, index)?;
    // Larger words where the lane is tall enough for both their lines.
    let lines = WordLines::KARAOKE;
    let scale = VOICE_TEXT.min(rows / lines.rows as u16).max(1);
    let (start, end) = voice_window(state, index, width, heard, scale);
    // The whole track's bars: the lane may be scrolled between frames.
    let a = &r.analysis;
    let downbeats = a
        .downbeats
        .iter()
        .filter_map(|&d| a.beats.get(d).copied())
        .collect();
    Some(WavePlot {
        waveform,
        lane: Lane::Stem(Stem::Vocals),
        start,
        end,
        color: lane_color(Lane::Stem(Stem::Vocals)),
        downbeats,
        unclear: Vec::new(),
        selection: None,
        shown: None,
        playhead: (lanes::index(state, Block::Now) == Some(index)).then_some(heard),
        cursor: None,
        cue: None,
        transition: None,
        gain: Vec::new(),
        edit: None,
        lyrics: shown_lyrics(state, index),
        text_scale: scale,
        lines,
        follow: Some(VOICE_LEAD),
        deep: true,
        key: a.key,
    })
}

/// The notes' colour: those sung ([`NOTE`]) and those to come.
///
/// [`NOTE`]: crate::view::lanes::NOTE
pub const NOTE_AHEAD: [u8; 3] = [78, 120, 146];
/// A note where the singer hit it: gold.
pub const HIT: [u8; 3] = [255, 190, 60];
/// The singer's own pitch: coral.
pub const SINGER: [u8; 3] = [240, 110, 80];
