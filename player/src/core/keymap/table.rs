//! The table ([`KEYMAP`]): every key binding, a row each, in help order.
//! A row is where it applies, its keys (any of them), what they do, and
//! the help's words for it; a row without words is not in the help (the
//! bar jumps: the first of each nine says it for all of them,
//! [`Binding::said`]).

use super::Context::*;
use super::{Binding, Context, Key, KeyCode as K, Op};
use crate::core::header::Ask;
use crate::core::lyric_edit::Part;
use crate::jingle::cursor::Press;

const fn b(context: Context, keys: &'static [Key], op: Op, help: &'static str) -> Binding {
    Binding {
        context,
        keys,
        op,
        help,
        help_keys: None,
        held: false,
    }
}

/// A key other than a character, with alt.
const fn alt(code: K) -> Key {
    Key {
        code,
        ctrl: false,
        alt: true,
        shift: false,
    }
}

/// A key other than a character, with control.
const fn ctrl(code: K) -> Key {
    Key {
        code,
        ctrl: true,
        alt: false,
        shift: false,
    }
}

const UP: Key = Key::plain(K::Up);
const DOWN: Key = Key::plain(K::Down);
const LEFT: Key = Key::plain(K::Left);
const RIGHT: Key = Key::plain(K::Right);
const PGUP: Key = Key::plain(K::PageUp);
const PGDN: Key = Key::plain(K::PageDown);
const HOME: Key = Key::plain(K::Home);
const END: Key = Key::plain(K::End);
const ENTER: Key = Key::plain(K::Enter);
const ESC: Key = Key::plain(K::Esc);
const TAB: Key = Key::plain(K::Tab);
const BACKSPACE: Key = Key::plain(K::Backspace);
const DELETE: Key = Key::plain(K::Delete);
const SHIFT_UP: Key = Key::shift(K::Up);
const SHIFT_DOWN: Key = Key::shift(K::Down);
const SHIFT_LEFT: Key = Key::shift(K::Left);
const SHIFT_RIGHT: Key = Key::shift(K::Right);
const SHIFT_ENTER: Key = Key::shift(K::Enter);
const ALT_UP: Key = alt(K::Up);
const ALT_DOWN: Key = alt(K::Down);
const ALT_LEFT: Key = alt(K::Left);
const ALT_RIGHT: Key = alt(K::Right);
const ALT_ENTER: Key = alt(K::Enter);
const CTRL_LEFT: Key = ctrl(K::Left);
const CTRL_RIGHT: Key = ctrl(K::Right);

const fn ch(c: char) -> Key {
    Key::ch(c)
}

/// Every key binding, in help order.
#[rustfmt::skip]
pub const KEYMAP: &[Binding] = &[
    // Anywhere (playing, the volume, the stems and quitting: in the lyrics
    // editor too).
    b(Playback, &[ch(' ')], Op::PlayPause, "play / pause"),
    b(Global, &[LEFT], Op::SeekBack, "seek back 5 s"),
    b(Global, &[RIGHT], Op::SeekForward, "seek forward 5 s"),
    b(Playback, &[ch('N'), SHIFT_RIGHT], Op::Skip, "skip to the next track"),
    b(Playback, &[ch('P'), SHIFT_LEFT], Op::Previous, "previous track"),
    b(Global, &[ch('X')], Op::SkipMix, "what N does: cut, or mix in (by the Transition tab's preset, or the one set in the settings)"),
    b(Playback, &[ch('S')], Op::Stop, "stop"),
    b(Global, &[TAB], Op::ToggleSide, "browser / queue / transition / karaoke / mixer / synth / sequencer / themes / shader"),
    b(Global, &[ch('F')], Op::NowPlaying, "now playing, full screen"),
    b(Global, &[ch('T')], Op::GoTrack, "go to the playing track"),
    b(Global, &[ch('B')], Op::GoAlbum, "go to its album folder"),
    b(Global, &[ch('R')], Op::GoArtist, "go to its artist folder"),
    b(Global, &[ch('M')], Op::ToggleBpm, "tempo and beat pulse on / off"),
    b(Playback, &[Key::alt('1')], Op::ToggleDrums, "stems: drums on / off (any off: the stems are heard, not the file)"),
    b(Playback, &[Key::alt('2')], Op::ToggleBass, "stems: bass on / off"),
    b(Playback, &[Key::alt('3')], Op::ToggleVocals, "stems: vocals on / off"),
    b(Playback, &[Key::alt('4')], Op::ToggleOther, "stems: other on / off"),
    b(Playback, &[Key::alt('0')], Op::AllStems, "stems: all on, the file as it is"),
    b(Playback, &[ALT_UP], Op::VolumeUp, "device volume a step up (macOS: the system's keys do not reach it while played)"),
    b(Playback, &[ALT_DOWN], Op::VolumeDown, "device volume a step down"),
    b(Global, &[ch(',')], Op::Settings, "settings"),
    b(Global, &[ch('/')], Op::Filter, "filter this folder"),
    b(Global, &[ch(':')], Op::Palette, "command palette"),
    b(Global, &[ch('?')], Op::Help, "this help"),
    b(Playback, &[ch('Q'), Key::ctrl('c')], Op::Quit, "quit"),
    b(Global, &[Key::ctrl('s')], Op::QueueSave, "save the queue as a playlist (among the saved queues)"),
    b(Global, &[Key::ctrl('l')], Op::QueueOpenSaved, "the saved queues, in the browser (enter queues one, alt+enter plays it instead)"),
    // The list (the browser and the queue).
    b(List, &[UP], Op::Up, "up"),
    b(List, &[DOWN], Op::Down, "down"),
    b(List, &[PGUP], Op::PageUp, "page up"),
    b(List, &[PGDN], Op::PageDown, "page down"),
    b(List, &[HOME], Op::Top, "first row"),
    b(List, &[END, ch('G')], Op::Bottom, "last row"),
    b(List, &[ENTER], Op::Open, "open folder; queue file or playlist (queue: play the track)"),
    b(List, &[SHIFT_ENTER], Op::QueuePlay, "queue file or playlist and play it, the queue kept (a folder: queue all of it)"),
    b(List, &[ALT_ENTER], Op::OpenReplace, "play file with its whole folder, or folder or playlist, in place of the queue"),
    b(Queue, &[DELETE, BACKSPACE], Op::QueueRemove, "remove the track (the one playing: the next plays)"),
    b(Queue, &[ch('K'), SHIFT_UP], Op::QueueMoveUp, "move the track up (or drag it with the mouse)"),
    b(Queue, &[ch('J'), SHIFT_DOWN], Op::QueueMoveDown, "move the track down"),
    b(List, &[BACKSPACE], Op::Parent, "parent folder"),
    b(List, &[ESC], Op::Back, "clear the filter or search, else parent folder"),
    b(List, &[Key::ctrl('v')], Op::Paste, "filter by the clipboard's text (a path goes there with enter)"),
    // Typing a filter.
    b(Filter, &[ENTER], Op::Accept, "go to the path typed, if it exists; else search all subfolders for it"),
    b(Filter, &[TAB], Op::ToggleSide, "browser / queue (the filter stays)"),
    b(Filter, &[UP], Op::Up, "up"),
    b(Filter, &[DOWN], Op::Down, "down"),
    b(Filter, &[BACKSPACE], Op::Erase, "delete a character"),
    b(Filter, &[Key::ctrl('v')], Op::Paste, "paste"),
    b(Filter, &[ESC], Op::Back, "clear the filter"),
    // The palette.
    b(Palette, &[ENTER], Op::Accept, "run the selected command"),
    b(Palette, &[UP], Op::Up, "up"),
    b(Palette, &[DOWN], Op::Down, "down"),
    b(Palette, &[BACKSPACE], Op::Erase, "delete a character"),
    b(Palette, &[Key::ctrl('v')], Op::Paste, "paste"),
    b(Palette, &[ESC], Op::Back, "close"),
    // The Transition tab.
    b(Transition, &[UP], Op::Up, "the playing track"),
    b(Transition, &[DOWN], Op::Down, "the next track"),
    b(Transition, &[LEFT], Op::TransitionBarBack, "cursor a bar back"),
    b(Transition, &[RIGHT], Op::TransitionBarForward, "cursor a bar on"),
    b(Transition, &[ALT_LEFT], Op::TransitionBeatBack, "cursor a beat back"),
    b(Transition, &[ALT_RIGHT], Op::TransitionBeatForward, "cursor a beat on"),
    b(Transition, &[SHIFT_LEFT], Op::TransitionSelectBack, "select bars back"),
    b(Transition, &[SHIFT_RIGHT], Op::TransitionSelectForward, "select bars on"),
    b(Transition, &[PGUP], Op::PageUp, "eight bars back"),
    b(Transition, &[PGDN], Op::PageDown, "eight bars on"),
    b(Transition, &[ch('+'), ch('=')], Op::TransitionZoomIn, "zoom in (fewer bars)"),
    b(Transition, &[ch('-')], Op::TransitionZoomOut, "zoom out (more bars, then whole tracks)"),
    b(Transition, &[ch('z')], Op::FitLyrics, "zoom the track selected to fit its lyrics"),
    b(Transition, &[ch('.')], Op::Follow, "follow the playhead again"),
    b(Transition, &[ch('L')], Op::TransitionLyrics, "the lyrics on the vocals lane on/off"),
    // The bar jumps: 5 the bar heard, 6 the next, 4 the one before, when
    // the bar heard ends; with shift at once.
    b(Transition, &[ch('1')], Op::JumpBarAtEnd(-4), "when the bar heard ends, jump to a bar's start: 5 the bar heard (it plays again), 6 the next, 4 the one before …").said("1 … 9"),
    b(Transition, &[ch('2')], Op::JumpBarAtEnd(-3), ""),
    b(Transition, &[ch('3')], Op::JumpBarAtEnd(-2), ""),
    b(Transition, &[ch('4')], Op::JumpBarAtEnd(-1), ""),
    b(Transition, &[ch('5')], Op::JumpBarAtEnd(0), ""),
    b(Transition, &[ch('6')], Op::JumpBarAtEnd(1), ""),
    b(Transition, &[ch('7')], Op::JumpBarAtEnd(2), ""),
    b(Transition, &[ch('8')], Op::JumpBarAtEnd(3), ""),
    b(Transition, &[ch('9')], Op::JumpBarAtEnd(4), ""),
    b(Transition, &[Key::shifted('1')], Op::JumpBar(-4), "the same at once (5: the bar heard starts again)").said("shift+1 … 9"),
    b(Transition, &[Key::shifted('2')], Op::JumpBar(-3), ""),
    b(Transition, &[Key::shifted('3')], Op::JumpBar(-2), ""),
    b(Transition, &[Key::shifted('4')], Op::JumpBar(-1), ""),
    b(Transition, &[Key::shifted('5')], Op::JumpBar(0), ""),
    b(Transition, &[Key::shifted('6')], Op::JumpBar(1), ""),
    b(Transition, &[Key::shifted('7')], Op::JumpBar(2), ""),
    b(Transition, &[Key::shifted('8')], Op::JumpBar(3), ""),
    b(Transition, &[Key::shifted('9')], Op::JumpBar(4), ""),
    b(Transition, &[ENTER], Op::Accept, "transition cue on this track: the selected bars, else 8 from the cursor"),
    b(Transition, &[ch('[')], Op::GridEarlier, "grid: bars start a beat earlier"),
    b(Transition, &[ch(']')], Op::GridLater, "grid: bars start a beat later"),
    b(Transition, &[ch('{')], Op::GridNudgeBack, "grid: every beat 5 ms earlier"),
    b(Transition, &[ch('}')], Op::GridNudgeForward, "grid: every beat 5 ms later"),
    b(Transition, &[ch('<')], Op::GridHalf, "grid: half tempo"),
    b(Transition, &[ch('>')], Op::GridDouble, "grid: double tempo"),
    b(Transition, &[ch('D')], Op::GridOne, "grid: a bar starts on the cursor's beat (bars of four)"),
    b(Transition, &[ch('U')], Op::GridReset, "grid: undo the fixes, back to the analysis"),
    b(Transition, &[ch('g')], Op::TransitionGo, "transition: arm it at the two cues, or call it off"),
    b(Transition, &[ch('p')], Op::TransitionPreset, "transition: next preset (fade, drums first, bass swap, vocals last)"),
    b(Transition, &[ch('m')], Op::TransitionTempo, "transition: varispeed / time-stretch"),
    b(Transition, &[ch('r')], Op::TransitionPairing, "transition: beats paired by the tempi, 1:1, 2:1 (the next at half tempo), 1:2 (at double)"),
    b(Transition, &[ch('e')], Op::TransitionEdit, "transition: edit the fades"),
    b(Transition, &[ESC], Op::Back, "clear the selection, else call off a transition armed, else hide it"),
    // Editing the fades.
    b(Fades, &[UP], Op::Up, "lane above"),
    b(Fades, &[DOWN], Op::Down, "lane below"),
    b(Fades, &[LEFT], Op::EditBack, "bar before"),
    b(Fades, &[RIGHT], Op::EditForward, "bar after"),
    b(Fades, &[ch('+'), ch('=')], Op::EditRaise, "a quarter louder at this bar"),
    b(Fades, &[ch('-')], Op::EditLower, "a quarter quieter at this bar"),
    b(Fades, &[ch('0')], Op::EditOff, "off at this bar"),
    b(Fades, &[ch('1')], Op::EditFull, "full at this bar"),
    b(Fades, &[ch('c')], Op::EditCut, "this bar cuts to its gain, or fades to it"),
    b(Fades, &[ESC, ch('e')], Op::Back, "stop editing"),
    // The Karaoke tab.
    b(Karaoke, &[ENTER], Op::KaraokeEnter, "enter Karaoke mode (fullscreen; esc there comes back)"),
    b(Karaoke, &[SHIFT_ENTER], Op::KaraokeEnterHere, "enter it where the song is: no rewind, no count-in (also shift+click)"),
    b(Karaoke, &[ch('i')], Op::MicNext, "the next microphone (input device)"),
    b(Karaoke, &[ch('r')], Op::KaraokeRecordEcho, "record 30 s of the microphone, the music and the voice cleaned (to tune the echo canceller)"),
    b(Karaoke, &[ch('g')], Op::KaraokeGame, "the game on or off: the singing scored, or just sung"),
    b(Karaoke, &[ch('p')], Op::KaraokeNotes, "show or hide the song's notes under the line"),
    b(Karaoke, &[UP], Op::Up, "the row above (voice, delay, key)"),
    b(Karaoke, &[DOWN], Op::Down, "the row below"),
    b(Karaoke, &[ch('s')], Op::KaraokeSync, "sync: clicks to answer with “ta” (or a clap), to measure how late your voice comes (a microphone open)"),
    b(Karaoke, &[LEFT], Op::SliderDown, "the row's value a step down: the voice 1 dB (at −45 dB or below: off), the delay 10 ms (its nudge), the key a semitone (↑ ↓ pick the row)"),
    b(Karaoke, &[RIGHT], Op::SliderUp, "the row's value a step up"),
    b(Karaoke, &[SHIFT_LEFT], Op::SliderFineDown, "the voice 1 % of its travel down"),
    b(Karaoke, &[SHIFT_RIGHT], Op::SliderFineUp, "the voice 1 % of its travel up"),
    b(Karaoke, &[ch('-')], Op::KeyDown, "the key a semitone down (the tempo kept; not the drums)"),
    b(Karaoke, &[ch('+'), ch('=')], Op::KeyUp, "the key a semitone up"),
    b(Karaoke, &[ch('0')], Op::KeyReset, "the song's own key (the Delay row at hand: not nudged)"),
    b(Karaoke, &[ch('e')], Op::LyricsEditor, "edit the song's lyrics: its words over the voice, moved, longer or shorter, their text, not sung, the voice's level over them"),
    // Syncing.
    b(Sync, &[ENTER], Op::SyncKeep, "keep the delay measured, for this output and microphone"),
    b(Sync, &[ch('r')], Op::SyncAgain, "again"),
    b(Sync, &[ESC], Op::Back, "cancel"),
    // Karaoke mode.
    b(KaraokeMode, &[ENTER], Op::KaraokeNext, "Next: the song after a count-in, a second a number (space too)"),
    b(KaraokeMode, &[ESC], Op::Back, "leave Karaoke mode, back to the tab (the stems as before)"),
    b(KaraokeMode, &[ch('i')], Op::MicNext, "the next microphone"),
    b(KaraokeMode, &[ch('r')], Op::KaraokeRecordEcho, "record 30 s for tuning the echo canceller"),
    b(KaraokeMode, &[ch('p')], Op::KaraokeDemo, "hold: the demo sings the song perfectly, AUTO showing (its score no best, its singing not kept)").held(),
    b(KaraokeMode, &[LEFT], Op::SliderDown, "the voice 1 dB down (at −45 dB or below: off)"),
    b(KaraokeMode, &[RIGHT], Op::SliderUp, "the voice 1 dB up"),
    b(KaraokeMode, &[SHIFT_LEFT], Op::SliderFineDown, "the voice 1 % of its travel down"),
    b(KaraokeMode, &[SHIFT_RIGHT], Op::SliderFineUp, "the voice 1 % of its travel up"),
    // The Mixer tab.
    b(Desk, &[LEFT], Op::DeskPrevStrip, "the strip to the left (player, preview, microphone, master)"),
    b(Desk, &[RIGHT], Op::DeskNextStrip, "the strip to the right"),
    b(Desk, &[UP], Op::Up, "the fader 1 dB up (the master: the player's volume, up to 0 dB)"),
    b(Desk, &[DOWN], Op::Down, "the fader 1 dB down (at −45 dB or below: off)"),
    b(Desk, &[PGUP], Op::PageUp, "the fader 6 dB up"),
    b(Desk, &[PGDN], Op::PageDown, "the fader 6 dB down"),
    b(Desk, &[HOME], Op::Top, "the fader to 0 dB: nothing added"),
    b(Desk, &[END], Op::Bottom, "the fader off (−∞)"),
    b(Desk, &[ch('m')], Op::DeskMute, "mute the strip, or not"),
    b(Desk, &[ch('s')], Op::DeskSolo, "solo the strip, or not (while one is soloed, the others are silent)"),
    b(Desk, &[ch('e')], Op::DeskEcho, "the microphone's echo canceller on or off"),
    b(Desk, &[ch('i')], Op::MicNext, "the next microphone (input device)"),
    b(Desk, &[ch('-')], Op::KeyDown, "the song a semitone down (on the PLAYER strip)"),
    b(Desk, &[ch('+'), ch('=')], Op::KeyUp, "the key a semitone up"),
    b(Desk, &[ch('0')], Op::KeyReset, "the song's own key"),
    // The lyrics editor.
    b(LyricsEditor, &[LEFT], Op::LyricsPrevious, "the word before (or click a word)"),
    b(LyricsEditor, &[RIGHT], Op::LyricsNext, "the next word"),
    b(LyricsEditor, &[UP], Op::Up, "the line above"),
    b(LyricsEditor, &[DOWN], Op::Down, "the line below"),
    b(LyricsEditor, &[SHIFT_LEFT], Op::LyricsNudge(Part::Start, -1), "its start 20 ms earlier (or drag its left edge): set by hand, the words round it fitted to it"),
    b(LyricsEditor, &[SHIFT_RIGHT], Op::LyricsNudge(Part::Start, 1), "its start 20 ms later"),
    b(LyricsEditor, &[ALT_LEFT], Op::LyricsNudge(Part::End, -1), "its end 20 ms earlier (or drag its right edge)"),
    b(LyricsEditor, &[ALT_RIGHT], Op::LyricsNudge(Part::End, 1), "its end 20 ms later"),
    b(LyricsEditor, &[CTRL_LEFT], Op::LyricsNudge(Part::Middle, -1), "the whole word 20 ms earlier (or drag its middle)"),
    b(LyricsEditor, &[CTRL_RIGHT], Op::LyricsNudge(Part::Middle, 1), "the whole word 20 ms later"),
    b(LyricsEditor, &[ch(' ')], Op::LyricsPlay, "play the song from just before the word, the view following (again: pause)"),
    b(LyricsEditor, &[ch('z')], Op::FitLyrics, "zoom the song to fit its lyrics, round the word (or the playhead followed)"),
    b(LyricsEditor, &[ch('.')], Op::Follow, "follow the playhead again (moving the view by hand stops it)"),
    b(LyricsEditor, &[ch('n')], Op::LyricsNotSung, "not to be sung (a backing vocal: no bubble, the voice up over it in Karaoke mode), or to be sung again"),
    b(LyricsEditor, &[ch('+'), ch('=')], Op::LyricsLevel(1), "the voice 3 dB louder over the word in Karaoke mode"),
    b(LyricsEditor, &[ch('-')], Op::LyricsLevel(-1), "the voice 3 dB quieter over the word"),
    b(LyricsEditor, &[ch('0')], Op::LyricsLevelReset, "the voice over the word as the Voice slider has it"),
    b(LyricsEditor, &[ENTER], Op::LyricsWrite, "write the word (or double-click it): two words put one in after it, none takes it out"),
    b(LyricsEditor, &[SHIFT_ENTER], Op::LyricsWriteLine, "write its whole line"),
    b(LyricsEditor, &[DELETE], Op::LyricsDelete, "take the word out"),
    b(LyricsEditor, &[Key::ctrl('z')], Op::LyricsUndo, "undo a change"),
    b(LyricsEditor, &[Key::ctrl('y')], Op::LyricsRedo, "redo it"),
    b(LyricsEditor, &[ESC], Op::Back, "close the editor (every change is kept as it is made)"),
    // Writing in the lyrics editor.
    b(LyricsText, &[ENTER], Op::Accept, "keep the text"),
    b(LyricsText, &[ESC], Op::Back, "leave it as it was"),
    // The Synth tab.
    b(Synth, &[UP], Op::Up, "the instrument above (it is loaded into the editor)"),
    b(Synth, &[DOWN], Op::Down, "the instrument below"),
    b(Synth, &[PGUP], Op::PageUp, "ten instruments up"),
    b(Synth, &[PGDN], Op::PageDown, "ten instruments down"),
    b(Synth, &[HOME], Op::Top, "the first instrument"),
    b(Synth, &[END], Op::Bottom, "the last instrument"),
    b(Synth, &[ENTER], Op::Open, "play the instrument once (middle C)"),
    b(Synth, &[ESC], Op::Back, "clear the search (/ searches the instruments by name)"),
    b(Synth, &[LEFT], Op::SynthAtom(-1), "a layered instrument's layer before (each is edited on its own)"),
    b(Synth, &[RIGHT], Op::SynthAtom(1), "its next layer"),
    b(Synth, &[ch('a')], Op::SynthNote(0), "the keyboard, held as long as the key: a s d f g h j k l ; ' the white keys, w e t y u o p the black ones").said("a … '").held(),
    b(Synth, &[ch('w')], Op::SynthNote(1), "").held(),
    b(Synth, &[ch('s')], Op::SynthNote(2), "").held(),
    b(Synth, &[ch('e')], Op::SynthNote(3), "").held(),
    b(Synth, &[ch('d')], Op::SynthNote(4), "").held(),
    b(Synth, &[ch('f')], Op::SynthNote(5), "").held(),
    b(Synth, &[ch('t')], Op::SynthNote(6), "").held(),
    b(Synth, &[ch('g')], Op::SynthNote(7), "").held(),
    b(Synth, &[ch('y')], Op::SynthNote(8), "").held(),
    b(Synth, &[ch('h')], Op::SynthNote(9), "").held(),
    b(Synth, &[ch('u')], Op::SynthNote(10), "").held(),
    b(Synth, &[ch('j')], Op::SynthNote(11), "").held(),
    b(Synth, &[ch('k')], Op::SynthNote(12), "").held(),
    b(Synth, &[ch('o')], Op::SynthNote(13), "").held(),
    b(Synth, &[ch('l')], Op::SynthNote(14), "").held(),
    b(Synth, &[ch('p')], Op::SynthNote(15), "").held(),
    b(Synth, &[ch(';')], Op::SynthNote(16), "").held(),
    b(Synth, &[ch('\'')], Op::SynthNote(17), "").held(),
    b(Synth, &[ch('z')], Op::SynthOctave(-1), "the keys an octave down"),
    b(Synth, &[ch('x')], Op::SynthOctave(1), "the keys an octave up"),
    b(Synth, &[ch('C')], Op::SynthNew, "a new instrument on the engine shown, at its defaults (its name asked)"),
    b(Synth, &[ch('K')], Op::SynthSave, "save the instrument's edits (a built-in one's as your edit over it)"),
    b(Synth, &[ch('A')], Op::SynthSaveAs, "save the instrument as a new one of your own (its name asked)"),
    b(Synth, &[ch('E')], Op::SynthRename, "rename your own instrument (its new name asked)"),
    b(Synth, &[ch('U'), Key::ctrl('z')], Op::SynthUndo, "undo the instrument's edits not saved yet"),
    b(Synth, &[DELETE, BACKSPACE], Op::SynthDelete, "delete your own instrument, or set an edited built-in one back as built (asked first)"),
    b(SynthSearch, &[ENTER], Op::Accept, "keep the search, stop typing"),
    b(SynthSearch, &[BACKSPACE], Op::Erase, "delete a character"),
    b(SynthSearch, &[ESC], Op::Back, "clear the search"),
    b(SynthName, &[ENTER], Op::Accept, "do it: the name as written (if the library takes it), or the removal"),
    b(SynthName, &[BACKSPACE], Op::Erase, "delete a character"),
    b(SynthName, &[ESC], Op::Back, "leave it, nothing done"),
    // The Sequencer tab (the list's keys; the tab's own on the grid too).
    b(Sequencer, &[UP], Op::Up, "the jingle above (it is loaded into the sequencer)"),
    b(Sequencer, &[DOWN], Op::Down, "the jingle below"),
    b(Sequencer, &[PGUP], Op::PageUp, "ten jingles up"),
    b(Sequencer, &[PGDN], Op::PageDown, "ten jingles down"),
    b(Sequencer, &[HOME], Op::Top, "the first jingle"),
    b(Sequencer, &[END], Op::Bottom, "the last jingle"),
    b(Sequencer, &[ENTER], Op::Open, "the keys to the grid"),
    b(Sequencer, &[ESC], Op::Back, "clear the search (/ searches the jingles by name)"),
    b(Sequencer, &[ch('h')], Op::SeqPlay, "play the jingle as edited (the tracks muted or soloed left out)"),
    b(Sequencer, &[ch('H')], Op::SeqPlayTrack, "play the track chosen alone"),
    b(Sequencer, &[ch('m')], Op::SeqMute, "mute the track chosen in the previews, or not"),
    b(Sequencer, &[ch('s')], Op::SeqSolo, "solo the track chosen in the previews, or not"),
    b(Sequencer, &[ch('[')], Op::SeqTranspose(-1), "the previews' transpose a step down (the tracks that follow one)"),
    b(Sequencer, &[ch(']')], Op::SeqTranspose(1), "the previews' transpose a step up"),
    b(Sequencer, &[ch('C')], Op::SeqLibrary(Ask::New), "a new jingle, one track of notes (its name asked)"),
    b(Sequencer, &[ch('K')], Op::SeqLibrary(Ask::Save), "save the jingle's edits (a built-in one's as your edit over it)"),
    b(Sequencer, &[ch('A')], Op::SeqLibrary(Ask::SaveAs), "save the jingle as a new one of your own (its name asked)"),
    b(Sequencer, &[ch('E')], Op::SeqLibrary(Ask::Rename), "rename your own jingle (its new name asked)"),
    b(Sequencer, &[ch('U'), Key::ctrl('z')], Op::SeqLibrary(Ask::Undo), "undo the jingle's edits not saved yet"),
    b(Sequencer, &[DELETE, BACKSPACE], Op::SeqLibrary(Ask::Delete), "delete your own jingle, or set an edited built-in one back as built (asked first)"),
    b(SequencerSearch, &[ENTER], Op::Accept, "keep the search, stop typing"),
    b(SequencerSearch, &[BACKSPACE], Op::Erase, "delete a character"),
    b(SequencerSearch, &[ESC], Op::Back, "clear the search"),
    b(SequencerName, &[ENTER], Op::Accept, "do it: the name as written (if the library takes it), or the removal"),
    b(SequencerName, &[BACKSPACE], Op::Erase, "delete a character"),
    b(SequencerName, &[ESC], Op::Back, "leave it, nothing done"),
    // The Sequencer tab's grid, while it has the keys.
    b(SeqGrid, &[LEFT], Op::Seq(Press::Left), "the cursor a step back"),
    b(SeqGrid, &[RIGHT], Op::Seq(Press::Right), "the cursor a step on"),
    b(SeqGrid, &[UP], Op::Seq(Press::Up), "the track above (the roll: the row above, off its top the track above)"),
    b(SeqGrid, &[DOWN], Op::Seq(Press::Down), "the track below (the roll: the row below, off its bottom the track below)"),
    b(SeqGrid, &[ENTER], Op::Seq(Press::Enter), "a note added there (heard), or taken away (a track's row: at the track's pitch)"),
    b(SeqGrid, &[SHIFT_UP], Op::Seq(Press::Raise), "the note there a degree up (heard)"),
    b(SeqGrid, &[SHIFT_DOWN], Op::Seq(Press::Lower), "the note there a degree down (heard)"),
    b(SeqGrid, &[ch('+'), ch('='), SHIFT_RIGHT], Op::Seq(Press::Longer), "the note there a step longer (one played as its patch holds it: held a step)"),
    b(SeqGrid, &[ch('-'), SHIFT_LEFT], Op::Seq(Press::Shorter), "the note there a step shorter (held a step: as its patch holds it)"),
    b(SeqGrid, &[ALT_LEFT], Op::Seq(Press::Earlier), "the note there a step earlier (or drag its body)"),
    b(SeqGrid, &[ALT_RIGHT], Op::Seq(Press::Later), "the note there a step later"),
    b(SeqGrid, &[DELETE, BACKSPACE], Op::Seq(Press::Delete), "the note there taken away (a track's row: every note at the step; a click only chooses)"),
    b(SeqGrid, &[ch('r')], Op::SeqSwitch, "the cursor's track unfolded into its roll, or folded"),
    b(SeqGrid, &[ch('p')], Op::SeqPlayFrom, "play the jingle from the cursor on"),
    b(SeqGrid, &[ESC], Op::Back, "the track unfolded folded, else the keys back to the list"),
    // The Sequencer tab, writing a track's name.
    b(SeqTrackName, &[ENTER], Op::Accept, "keep the name"),
    b(SeqTrackName, &[BACKSPACE], Op::Erase, "delete a character"),
    b(SeqTrackName, &[ESC], Op::Back, "leave it as it was"),
    // The Themes tab.
    b(Themes, &[UP], Op::Up, "the row above"),
    b(Themes, &[DOWN], Op::Down, "the row below"),
    b(Themes, &[PGUP], Op::PageUp, "a few rows up"),
    b(Themes, &[PGDN], Op::PageDown, "a few rows down"),
    b(Themes, &[HOME], Op::Top, "the first row"),
    b(Themes, &[END], Op::Bottom, "the last row"),
    b(Themes, &[ch('[')], Op::ThemeStep(-1), "the theme before"),
    b(Themes, &[ch(']')], Op::ThemeStep(1), "the theme after"),
    b(Themes, &[ch('m')], Op::ThemesSection, "the events or the swaps"),
    b(ThemeEvents, &[ENTER], Op::Open, "choose the jingle the event plays (a list of them, searched as you type)"),
    b(ThemeEvents, &[ch('h')], Op::ThemesHear, "hear the event's jingle as this theme plays it (its swaps applied)"),
    b(ThemeEvents, &[DELETE, BACKSPACE], Op::ThemesReset, "set the event back: your line taken away, the one beneath it again"),
    b(ThemeSwaps, &[ENTER], Op::Open, "choose what the instrument is swapped for (on the last row: a new swap)"),
    b(ThemeSwaps, &[ch('h')], Op::ThemesHear, "hear the instrument, then what it is swapped for"),
    b(ThemeSwaps, &[DELETE, BACKSPACE], Op::ThemesReset, "set the swap back: your line taken away (none beneath it: the swap gone)"),
    b(ThemePick, &[UP], Op::Up, "up"),
    b(ThemePick, &[DOWN], Op::Down, "down"),
    b(ThemePick, &[PGUP], Op::PageUp, "a few up"),
    b(ThemePick, &[PGDN], Op::PageDown, "a few down"),
    b(ThemePick, &[HOME], Op::Top, "the first"),
    b(ThemePick, &[END], Op::Bottom, "the last"),
    b(ThemePick, &[ENTER], Op::Open, "choose this one"),
    b(ThemePick, &[BACKSPACE], Op::Erase, "delete a character of the search"),
    b(ThemePick, &[ESC], Op::Back, "clear the search, or close the list"),
    // The Shader tab.
    b(Shader, &[UP], Op::Up, "the preset above, drawn at once"),
    b(Shader, &[DOWN], Op::Down, "the preset below"),
    b(Shader, &[PGUP], Op::PageUp, "the family before"),
    b(Shader, &[PGDN], Op::PageDown, "the next family"),
    b(Shader, &[HOME], Op::Top, "the first preset"),
    b(Shader, &[END], Op::Bottom, "the last preset"),
    b(Shader, &[ENTER], Op::Open, "the selected preset again, as it is made (the stack's edits gone)"),
    b(Shader, &[ch('/')], Op::Filter, "search the presets (their names, families and tags)"),
    b(Shader, &[ch('[')], Op::ShaderLayer(-1), "the stack's pass before"),
    b(Shader, &[ch(']')], Op::ShaderLayer(1), "the stack's next pass"),
    b(Shader, &[ch(',')], Op::ShaderMove(-1), "move the pass earlier in the stack"),
    b(Shader, &[ch('.')], Op::ShaderMove(1), "move it later"),
    b(Shader, &[BACKSPACE], Op::ShaderRemove, "take the pass out of the stack"),
    b(Shader, &[ch('K')], Op::ShaderKeep, "keep the stack as a preset of your own (in the data folder)"),
    b(Shader, &[DELETE], Op::ShaderAsBuilt, "the preset as built (one of your own deleted: the built-in one again)"),
    b(Shader, &[ESC], Op::Back, "clear the search"),
    b(ShaderSearch, &[ENTER], Op::Accept, "keep the search, stop typing"),
    b(ShaderSearch, &[BACKSPACE], Op::Erase, "delete a character"),
    b(ShaderSearch, &[ESC], Op::Back, "clear the search"),
    // Now playing.
    b(NowPlaying, &[ESC], Op::Back, "back"),
    // The settings, a list to choose one from (the settings' devices and
    // themes) and the data folder list.
    b(Settings, &[UP], Op::Up, "up"),
    b(Settings, &[DOWN], Op::Down, "down"),
    b(Settings, &[LEFT], Op::ValueDown, "previous value"),
    b(Settings, &[RIGHT], Op::ValueUp, "next value"),
    b(Settings, &[ENTER], Op::Open, "change, or open the row's list"),
    b(Settings, &[ESC, ch(',')], Op::Back, "back"),
    b(ChoiceList, &[UP], Op::Up, "up"),
    b(ChoiceList, &[DOWN], Op::Down, "down"),
    b(ChoiceList, &[ENTER], Op::Open, "choose this one"),
    b(ChoiceList, &[ESC], Op::Back, "close the list"),
    b(FolderList, &[UP], Op::Up, "up"),
    b(FolderList, &[DOWN], Op::Down, "down"),
    b(FolderList, &[ENTER, RIGHT], Op::Open, "open the folder, or move the data folder into the one shown"),
    b(FolderList, &[BACKSPACE, LEFT], Op::Parent, "up a folder"),
    b(FolderList, &[ESC], Op::Back, "close the list"),
    // The help.
    b(Help, &[UP], Op::Up, "scroll up"),
    b(Help, &[DOWN], Op::Down, "scroll down"),
    b(Help, &[PGUP], Op::PageUp, "page up"),
    b(Help, &[PGDN], Op::PageDown, "page down"),
    b(Help, &[ch('/')], Op::Filter, "search this help (keys and text)"),
    b(Help, &[ESC, ch('?')], Op::Back, "clear the search, else back"),
    // Typing a search of the help.
    b(HelpSearch, &[ENTER], Op::Accept, "keep the search, stop typing"),
    b(HelpSearch, &[UP], Op::Up, "scroll up"),
    b(HelpSearch, &[DOWN], Op::Down, "scroll down"),
    b(HelpSearch, &[PGUP], Op::PageUp, "page up"),
    b(HelpSearch, &[PGDN], Op::PageDown, "page down"),
    b(HelpSearch, &[BACKSPACE], Op::Erase, "delete a character"),
    b(HelpSearch, &[Key::ctrl('v')], Op::Paste, "paste"),
    b(HelpSearch, &[ESC], Op::Back, "clear the search"),
];
