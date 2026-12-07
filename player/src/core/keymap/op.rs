//! The operations ([`Op`]): what keys, buttons and palette entries do,
//! how the palette names them, and where each is done and what it is
//! ([`Op::home`], [`Op::kind`]).

use jodel_playback::Stem;

use super::Context;
use crate::core::header::Ask;
use crate::core::lyric_edit::Part;

/// A named operation: what keys, buttons and palette entries do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    /// Play or pause (plays the selected file when nothing is playing).
    PlayPause,
    /// Seek back [`crate::core::SEEK_STEP`] seconds.
    SeekBack,
    /// Seek forward [`crate::core::SEEK_STEP`] seconds.
    SeekForward,
    /// Skip to the next track.
    Skip,
    /// The previous track.
    Previous,
    /// Stop playback.
    Stop,
    /// Switch the list pane: browser, queue, transition, karaoke, mixer,
    /// synth, sequencer, themes, shader, story.
    ToggleSide,
    /// Switch the list pane the other way round: the tab before this one.
    PreviousSide,
    /// Open or close Now playing.
    NowPlaying,
    /// Open the settings.
    Settings,
    /// Open the help.
    Help,
    /// Open the command palette.
    Palette,
    /// Filter the current folder.
    Filter,
    /// Quit.
    Quit,
    /// Close what is open, clear the filter, or leave a screen.
    Back,
    /// Move up.
    Up,
    /// Move down.
    Down,
    /// Move up a page.
    PageUp,
    /// Move down a page.
    PageDown,
    /// The first row.
    Top,
    /// The last row.
    Bottom,
    /// Open a folder, play a file, change a setting.
    Open,
    /// The folder above.
    Parent,
    /// Queue the selected file and play it (the queue kept).
    QueuePlay,
    /// Play the selected file with its folder in place of the queue.
    OpenReplace,
    /// Queue: take the selected track out.
    QueueRemove,
    /// Queue: move the selected track up one.
    QueueMoveUp,
    /// Queue: move the selected track down one.
    QueueMoveDown,
    /// Save the queue as a playlist.
    QueueSave,
    /// Show the saved queues in the browser.
    QueueOpenSaved,
    /// Undo the last change on the tab shown ([`crate::core::history`]).
    Undo,
    /// Redo the last change undone on the tab shown.
    Redo,
    /// Accept the filter or run the palette's selection.
    Accept,
    /// A prompt's other answer, where it has one (Save asked first: the
    /// instrument saved alone, its copies or original left as they are).
    AcceptOther,
    /// Delete the last typed character.
    Erase,
    /// Paste the clipboard's text into the filter or the palette (on the
    /// list, into a new filter).
    Paste,
    /// The previous value of a setting.
    ValueDown,
    /// The next value of a setting.
    ValueUp,
    /// Show the playing track in the browser, selected.
    GoTrack,
    /// Show the playing track's folder (its album) in the browser.
    GoAlbum,
    /// Show the folder above the album (its artist) with the album
    /// selected.
    GoArtist,
    /// Show or hide the tempo and the beat pulse.
    ToggleBpm,
    /// The drums on or off.
    ToggleDrums,
    /// The bass on or off.
    ToggleBass,
    /// The vocals on or off.
    ToggleVocals,
    /// Everything else on or off.
    ToggleOther,
    /// Every stem on: the file as it is.
    AllStems,
    /// The output device's volume a step up.
    VolumeUp,
    /// The output device's volume a step down.
    VolumeDown,
    /// Transition: the cursor a bar back.
    TransitionBarBack,
    /// Transition: the cursor a bar on.
    TransitionBarForward,
    /// Transition: the cursor a beat back.
    TransitionBeatBack,
    /// Transition: the cursor a beat on.
    TransitionBeatForward,
    /// Transition: select a bar more, back.
    TransitionSelectBack,
    /// Transition: select a bar more, on.
    TransitionSelectForward,
    /// Transition: fewer bars shown.
    TransitionZoomIn,
    /// Transition: more bars shown.
    TransitionZoomOut,
    /// The widest zoom that leaves out no word of the lyrics: the
    /// Transition tab's track selected, the lyrics editor's song.
    FitLyrics,
    /// The view follows the playhead again: the Transition tab's, the
    /// lyrics editor's.
    Follow,
    /// Transition: the lyrics on the vocals lane, on or off.
    TransitionLyrics,
    /// Grid: every bar starts a beat earlier.
    GridEarlier,
    /// Grid: every bar starts a beat later.
    GridLater,
    /// Grid: every beat a little earlier.
    GridNudgeBack,
    /// Grid: every beat a little later.
    GridNudgeForward,
    /// Grid: half the tempo.
    GridHalf,
    /// Grid: double the tempo.
    GridDouble,
    /// Grid: the beat under the cursor starts a bar (bars of four).
    GridOne,
    /// Grid: back to the beats the analysis found.
    GridReset,
    /// Transition: arm it at the two cues, or call it off.
    TransitionGo,
    /// Transition: the next preset.
    TransitionPreset,
    /// The next track key: cut, or mix in by the next preset.
    SkipMix,
    /// Transition: varispeed or time-stretch.
    TransitionTempo,
    /// Transition: how the beats pair (by the tempi, 1:1, 2:1, 1:2).
    TransitionPairing,
    /// Transition: edit the fades (or stop editing).
    TransitionEdit,
    /// Editing: the bar before.
    EditBack,
    /// Editing: the bar after.
    EditForward,
    /// Editing: a step louder at this bar.
    EditRaise,
    /// Editing: a step quieter at this bar.
    EditLower,
    /// Editing: off at this bar.
    EditOff,
    /// Editing: full at this bar.
    EditFull,
    /// Editing: this bar cuts (or fades) to its gain.
    EditCut,
    /// Transition: the playing track jumps to the start of the bar this many
    /// bars from the one heard (0: its own start), at once.
    JumpBar(i8),
    /// Transition: the same when the bar heard ends.
    JumpBarAtEnd(i8),
    /// Karaoke: into Karaoke mode (fullscreen).
    KaraokeEnter,
    /// Karaoke: into Karaoke mode where the song is: no rewind, no
    /// count-in (shift+enter, shift+click; for trying things out).
    KaraokeEnterHere,
    /// Karaoke mode: Next, the song held after a count-in.
    KaraokeNext,
    /// Karaoke mode: the demo sings while the key is held
    /// ([`crate::core::singing::Demo`]).
    KaraokeDemo,
    /// Karaoke mode, research mode only ([`crate::research`]): the scenes
    /// drawn from the next source in turn
    /// ([`crate::core::karaoke::Backdrop`]).
    BackdropSource,
    /// Karaoke: the slider a step down.
    SliderDown,
    /// Karaoke: the slider a step up.
    SliderUp,
    /// Karaoke: the slider a percent down.
    SliderFineDown,
    /// Karaoke: the slider a percent up.
    SliderFineUp,
    /// The next microphone.
    MicNext,
    /// Karaoke: record 30 s of what the echo canceller works with.
    KaraokeRecordEcho,
    /// Karaoke: the game (scoring) on or off.
    KaraokeGame,
    /// Karaoke: the song's notes shown or hidden.
    KaraokeNotes,
    /// Karaoke: each song's singing kept, or not.
    KaraokeKeep,
    /// Karaoke: sync, measuring how late the voice comes.
    KaraokeSync,
    /// Syncing: keep the delay measured.
    SyncKeep,
    /// Syncing: again.
    SyncAgain,
    /// Mixer: the strip to the left.
    DeskPrevStrip,
    /// Mixer: the strip to the right.
    DeskNextStrip,
    /// Mixer: the strip selected muted, or not.
    DeskMute,
    /// Mixer: the strip selected soloed, or not.
    DeskSolo,
    /// The microphone's echo canceller on or off.
    DeskEcho,
    /// The song a semitone lower, its tempo kept ([`crate::core::key`]).
    KeyDown,
    /// The song a semitone higher.
    KeyUp,
    /// The song in its own key again.
    KeyReset,
    /// The lyrics editor, on the song karaoke is about.
    LyricsEditor,
    /// Lyrics editor: the word before.
    LyricsPrevious,
    /// Lyrics editor: the next word.
    LyricsNext,
    /// Lyrics editor: the word's start, all of it or its end this many
    /// steps later (negative: earlier).
    LyricsNudge(Part, i8),
    /// Lyrics editor: the song played from the word, or paused.
    LyricsPlay,
    /// Lyrics editor: the word not to be sung, or to be sung again.
    LyricsNotSung,
    /// Lyrics editor: the voice this many steps louder over the word
    /// (negative: quieter).
    LyricsLevel(i8),
    /// Lyrics editor: the voice over the word as the Voice slider has it.
    LyricsLevelReset,
    /// Lyrics editor: write the word's text.
    LyricsWrite,
    /// Lyrics editor: write its line's text.
    LyricsWriteLine,
    /// Lyrics editor: take the word out.
    LyricsDelete,
    /// Synth: the selected instrument's layer so many on (back, when
    /// negative).
    SynthAtom(i8),
    /// Synth: the keyboard's key so many semitones over its lowest C,
    /// pressed (held while the key is).
    SynthNote(i8),
    /// Synth: the computer's keys an octave down or up.
    SynthOctave(i8),
    /// Synth: a new instrument (its name asked).
    SynthNew,
    /// Synth: save the instrument's edits.
    SynthSave,
    /// Synth: save the instrument as a new one (its name asked).
    SynthSaveAs,
    /// Synth: rename the user's own instrument (its name asked).
    SynthRename,
    /// Synth: delete the user's own instrument, or set a built-in one back
    /// as built (asked first).
    SynthDelete,
    /// Synth: drop the instrument's edits not saved yet.
    SynthDiscard,
    /// Synth: a layer added (the list to choose it from opened).
    SynthAddLayer,
    /// Synth: the layer shown swapped for another (the list opened).
    SynthReplaceLayer,
    /// Synth: the layer shown taken out.
    SynthRemoveLayer,
    /// Sequencer: a key of its grid's cursor.
    Seq(crate::jingle::cursor::Press),
    /// Sequencer: the jingle played.
    SeqPlay,
    /// Sequencer: the track chosen played alone.
    SeqPlayTrack,
    /// Sequencer: the jingle played from the grid's cursor on.
    SeqPlayFrom,
    /// Sequencer: the track chosen muted, or not.
    SeqMute,
    /// Sequencer: the track chosen soloed, or not.
    SeqSolo,
    /// Sequencer: the previews' transpose so many scale steps up (down,
    /// when negative).
    SeqTranspose(i8),
    /// Sequencer: a header's action on the jingle (Delete: delete the
    /// user's own, or set a built-in one back as built).
    SeqLibrary(Ask),
    /// Sequencer: the cursor's track unfolded into its roll, or folded.
    SeqSwitch,
    /// Themes: the theme so many on selected (back, when negative).
    ThemeStep(i8),
    /// Themes: the other table (the events, the swaps).
    ThemesSection,
    /// Themes: the row heard (an event's jingle; a swap's instrument, then
    /// what it is swapped for).
    ThemesHear,
    /// Themes: the row's user's line taken away, the one beneath it again.
    ThemesReset,
    /// Shader: the stack's pass so many on selected (back, when
    /// negative).
    ShaderLayer(i8),
    /// Shader: the selected pass moved so many places on.
    ShaderMove(i8),
    /// Shader: the selected pass taken out.
    ShaderRemove,
    /// Shader: the look's edits kept under its id.
    ShaderKeep,
    /// Shader: the look's edits not kept dropped.
    ShaderDiscard,
    /// Shader: a preset set back as built, or one of the user's own looks
    /// deleted (asked first).
    ShaderDelete,
    /// Story: the view so many tabs on (back, when negative).
    StoryView(i8),
    /// Story: the viewer's camera back at the picture's own.
    StoryReset,
    /// Story: the viewer's camera at the sway's fullest, to the left (-1)
    /// or right (1).
    StorySway(i8),
    /// Story: the Gaussians' holes shown in magenta, or not.
    StoryHoles,
    /// Story: Flash3D's Gaussians as kept, or as the backdrop draws them.
    StoryRaw,
}

impl Op {
    /// The operation's name in the palette.
    pub fn name(self) -> &'static str {
        match self {
            Op::PlayPause => "Play / pause",
            Op::SeekBack => "Seek back",
            Op::SeekForward => "Seek forward",
            Op::Skip => "Next track",
            Op::Previous => "Previous track",
            Op::Stop => "Stop",
            Op::ToggleSide => {
                "Browser / queue / transition / karaoke / mixer / synth / sequencer / themes / shader / story"
            }
            Op::PreviousSide => "Previous tab",
            Op::NowPlaying => "Now playing",
            Op::Settings => "Settings",
            Op::Help => "Help",
            Op::Palette => "Command palette",
            Op::Filter => "Filter this folder",
            Op::Quit => "Quit",
            Op::Back => "Back",
            Op::Up => "Up",
            Op::Down => "Down",
            Op::PageUp => "Page up",
            Op::PageDown => "Page down",
            Op::Top => "First row",
            Op::Bottom => "Last row",
            Op::Open => "Open / play",
            Op::Parent => "Parent folder",
            Op::QueuePlay => "Queue and play",
            Op::OpenReplace => "Play with its folder, in place of the queue",
            Op::QueueRemove => "Queue: remove the track",
            Op::QueueMoveUp => "Queue: move the track up",
            Op::QueueMoveDown => "Queue: move the track down",
            Op::QueueSave => "Queue: save as a playlist",
            Op::QueueOpenSaved => "Queue: the saved queues",
            Op::Undo => "Undo the last change on this tab",
            Op::Redo => "Redo the last change undone on this tab",
            Op::Accept => "Accept",
            Op::AcceptOther => "The prompt's other answer",
            Op::Erase => "Delete a character",
            Op::Paste => "Paste",
            Op::ValueDown => "Previous value",
            Op::ValueUp => "Next value",
            Op::GoTrack => "Go to playing track",
            Op::GoAlbum => "Go to album",
            Op::GoArtist => "Go to artist",
            Op::ToggleBpm => "Tempo and beat pulse on / off",
            Op::ToggleDrums => "Stems: drums on / off",
            Op::ToggleBass => "Stems: bass on / off",
            Op::ToggleVocals => "Stems: vocals on / off",
            Op::ToggleOther => "Stems: other on / off",
            Op::AllStems => "Stems: all on (the file as it is)",
            Op::VolumeUp => "Volume: up",
            Op::VolumeDown => "Volume: down",
            Op::TransitionBarBack => "Transition: a bar back",
            Op::TransitionBarForward => "Transition: a bar on",
            Op::TransitionBeatBack => "Transition: a beat back",
            Op::TransitionBeatForward => "Transition: a beat on",
            Op::TransitionSelectBack => "Transition: select back",
            Op::TransitionSelectForward => "Transition: select on",
            Op::TransitionZoomIn => "Transition: zoom in",
            Op::TransitionZoomOut => "Transition: zoom out",
            Op::FitLyrics => "View: zoom to fit the lyrics",
            Op::Follow => "View: follow the playhead",
            Op::TransitionLyrics => "Transition: lyrics on the vocals lane on/off",
            Op::GridEarlier => "Grid: bars a beat earlier",
            Op::GridLater => "Grid: bars a beat later",
            Op::GridNudgeBack => "Grid: nudge 5 ms earlier",
            Op::GridNudgeForward => "Grid: nudge 5 ms later",
            Op::GridHalf => "Grid: half tempo",
            Op::GridDouble => "Grid: double tempo",
            Op::GridOne => "Grid: a bar starts at the cursor",
            Op::GridReset => "Grid: back to the analysis",
            Op::TransitionGo => "Transition: arm at the cues / call off",
            Op::TransitionPreset => "Transition: next preset",
            Op::SkipMix => "Skipping: cut / mix in",
            Op::TransitionTempo => "Transition: varispeed / time-stretch",
            Op::TransitionPairing => "Transition: beats paired by the tempi / 1:1 / 2:1 / 1:2",
            Op::TransitionEdit => "Transition: edit the fades",
            Op::EditBack => "Fades: bar before",
            Op::EditForward => "Fades: bar after",
            Op::EditRaise => "Fades: louder",
            Op::EditLower => "Fades: quieter",
            Op::EditOff => "Fades: off here",
            Op::EditFull => "Fades: full here",
            Op::EditCut => "Fades: cut / fade here",
            Op::JumpBar(_) => "Transition: jump to a bar",
            Op::JumpBarAtEnd(_) => "Transition: jump to a bar at the bar's end",
            Op::KaraokeEnter => "Karaoke mode",
            Op::KaraokeEnterHere => "Karaoke mode where the song is",
            Op::KaraokeNext => "Karaoke: Next, the song held after a count-in",
            Op::KaraokeDemo => "Karaoke: the demo sings (held)",
            Op::BackdropSource => "Karaoke: the scenes from Flash3D, SHARP or the picture (research)",
            Op::SliderDown => "Slider down",
            Op::SliderUp => "Slider up",
            Op::SliderFineDown => "Slider a percent down",
            Op::SliderFineUp => "Slider a percent up",
            Op::MicNext => "Microphone: the next one",
            Op::KaraokeRecordEcho => "Karaoke: record the echo canceller (30 s)",
            Op::KaraokeGame => "Karaoke: the game (scoring) on or off",
            Op::KaraokeNotes => "Karaoke: show or hide the song's notes",
            Op::KaraokeKeep => "Karaoke: keep your singing of each song, or not",
            Op::KaraokeSync => "Karaoke: sync (measure how late your voice comes)",
            Op::SyncKeep => "Sync: keep the delay measured",
            Op::SyncAgain => "Sync: again",
            Op::DeskPrevStrip => "Mixer: the strip to the left",
            Op::DeskNextStrip => "Mixer: the strip to the right",
            Op::DeskMute => "Mixer: mute the strip selected",
            Op::DeskSolo => "Mixer: solo the strip selected",
            Op::DeskEcho => "Microphone: the echo canceller on or off",
            Op::KeyDown => "Key: a semitone down",
            Op::KeyUp => "Key: a semitone up",
            Op::KeyReset => "Key: the song's own",
            Op::LyricsEditor => {
                "Lyrics: edit the song's words (times, text, not sung, the voice's level)"
            }
            Op::LyricsPrevious => "Lyrics: the word before",
            Op::LyricsNext => "Lyrics: the next word",
            Op::LyricsNudge(part, by) => match (part, by < 0) {
                (Part::Start, true) => "Lyrics: its start earlier",
                (Part::Start, false) => "Lyrics: its start later",
                (Part::End, true) => "Lyrics: its end earlier",
                (Part::End, false) => "Lyrics: its end later",
                (Part::Middle, true) => "Lyrics: the word earlier",
                (Part::Middle, false) => "Lyrics: the word later",
            },
            Op::LyricsPlay => "Lyrics: play from the word",
            Op::LyricsNotSung => "Lyrics: not to be sung",
            Op::LyricsLevel(by) if by < 0 => "Lyrics: the voice quieter over the word",
            Op::LyricsLevel(_) => "Lyrics: the voice louder over the word",
            Op::LyricsLevelReset => "Lyrics: the voice over the word as the slider",
            Op::LyricsWrite => "Lyrics: write the word",
            Op::LyricsWriteLine => "Lyrics: write the line",
            Op::LyricsDelete => "Lyrics: take the word out",
            Op::SynthAtom(_) => "Synth: the instrument's next layer",
            Op::SynthNote(_) => "Synth: play a key",
            Op::SynthOctave(_) => "Synth: the keys an octave down or up",
            Op::SynthNew => "Synth: a new instrument",
            Op::SynthSave => "Synth: save the instrument",
            Op::SynthSaveAs => "Synth: save the instrument as",
            Op::SynthRename => "Synth: rename the instrument",
            Op::SynthDelete => "Synth: delete the instrument, or set it back as built",
            Op::SynthDiscard => "Synth: discard the instrument's edits",
            Op::SynthAddLayer => "Synth: add a layer to the instrument",
            Op::SynthReplaceLayer => "Synth: swap the layer shown for another",
            Op::SynthRemoveLayer => "Synth: take the layer shown out",
            Op::Seq(_) => "Sequencer: the cursor",
            Op::SeqPlay => "Sequencer: play the jingle",
            Op::SeqPlayTrack => "Sequencer: play the track alone",
            Op::SeqPlayFrom => "Sequencer: play from the cursor",
            Op::SeqMute => "Sequencer: mute the track",
            Op::SeqSolo => "Sequencer: solo the track",
            Op::SeqTranspose(_) => "Sequencer: the previews' transpose",
            Op::SeqLibrary(ask) => match ask {
                Ask::New => "Sequencer: a new jingle",
                Ask::Save => "Sequencer: save the jingle",
                Ask::SaveAs => "Sequencer: save the jingle as",
                Ask::Rename => "Sequencer: rename the jingle",
                Ask::Discard => "Sequencer: discard the jingle's edits",
                Ask::AsBuilt | Ask::Delete => {
                    "Sequencer: delete the jingle, or set it back as built"
                }
            },
            Op::SeqSwitch => "Sequencer: unfold or fold the track",
            Op::ThemeStep(_) => "Themes: the theme before or after",
            Op::ThemesSection => "Themes: the events or the swaps",
            Op::ThemesHear => "Themes: hear the event's jingle, or the swap",
            Op::ThemesReset => "Themes: set the event or the swap back",
            Op::ShaderLayer(_) => "Shader: the stack's next pass",
            Op::ShaderMove(_) => "Shader: move the pass",
            Op::ShaderRemove => "Shader: take the pass out",
            Op::ShaderKeep => "Shader: keep the look's edits",
            Op::ShaderDiscard => "Shader: discard the look's edits",
            Op::ShaderDelete => "Shader: the preset as built, or your own look deleted",
            Op::StoryView(_) => "Story: the next view",
            Op::StoryReset => "Story: the camera back at the picture's own",
            Op::StorySway(_) => "Story: the camera at the sway's fullest",
            Op::StoryHoles => "Story: show the Gaussians' holes",
            Op::StoryRaw => "Story: Flash3D's Gaussians as kept, or as drawn",
        }
    }

    /// The stem it switches, for the four stem operations.
    pub fn stem(self) -> Option<Stem> {
        match self {
            Op::ToggleDrums => Some(Stem::Drums),
            Op::ToggleBass => Some(Stem::Bass),
            Op::ToggleVocals => Some(Stem::Vocals),
            Op::ToggleOther => Some(Stem::Other),
            _ => None,
        }
    }

    /// The operation that switches `stem`.
    pub fn for_stem(stem: Stem) -> Op {
        match stem {
            Stem::Drums => Op::ToggleDrums,
            Stem::Bass => Op::ToggleBass,
            Stem::Vocals => Op::ToggleVocals,
            Stem::Other => Op::ToggleOther,
        }
    }

    /// Where the operation is done ([`Op::home`]) and what it is
    /// ([`Op::kind`]): the one table of both, every operation named.
    fn meta(self) -> (Context, Kind) {
        use Context::*;
        use Kind::*;
        match self {
            Op::Up | Op::Down | Op::PageUp | Op::PageDown | Op::Top | Op::Bottom => (Global, Move),
            Op::ValueDown | Op::ValueUp => (Global, Move),
            Op::Accept | Op::Erase | Op::Paste | Op::Back | Op::Palette | Op::Open => (Global, Key),
            Op::AcceptOther => (SynthName, Key),
            Op::JumpBar(_) | Op::JumpBarAtEnd(_) => (Global, Key),
            Op::PlayPause
            | Op::SeekBack
            | Op::SeekForward
            | Op::Skip
            | Op::Previous
            | Op::Stop
            | Op::SkipMix
            | Op::ToggleSide
            | Op::PreviousSide
            | Op::NowPlaying
            | Op::Settings
            | Op::Help
            | Op::Filter
            | Op::Quit
            | Op::Parent
            | Op::QueuePlay
            | Op::OpenReplace
            | Op::QueueRemove
            | Op::QueueMoveUp
            | Op::QueueMoveDown
            | Op::QueueSave
            | Op::QueueOpenSaved
            | Op::Undo
            | Op::Redo
            | Op::GoTrack
            | Op::GoAlbum
            | Op::GoArtist
            | Op::ToggleBpm
            | Op::ToggleDrums
            | Op::ToggleBass
            | Op::ToggleVocals
            | Op::ToggleOther
            | Op::AllStems
            | Op::VolumeUp
            | Op::VolumeDown
            | Op::KaraokeEnter
            | Op::KaraokeEnterHere
            | Op::KaraokeSync
            | Op::LyricsEditor
            | Op::MicNext
            | Op::DeskEcho
            | Op::KeyDown
            | Op::KeyUp
            | Op::KeyReset => (Global, Command),
            Op::TransitionBarBack
            | Op::TransitionBarForward
            | Op::TransitionBeatBack
            | Op::TransitionBeatForward
            | Op::TransitionSelectBack
            | Op::TransitionSelectForward => (Transition, Move),
            Op::TransitionZoomIn
            | Op::TransitionZoomOut
            | Op::FitLyrics
            | Op::Follow
            | Op::TransitionLyrics
            | Op::GridEarlier
            | Op::GridLater
            | Op::GridNudgeBack
            | Op::GridNudgeForward
            | Op::GridHalf
            | Op::GridDouble
            | Op::GridOne
            | Op::GridReset
            | Op::TransitionGo
            | Op::TransitionPreset
            | Op::TransitionTempo
            | Op::TransitionPairing
            | Op::TransitionEdit => (Transition, Command),
            Op::EditBack | Op::EditForward => (Fades, Move),
            Op::EditRaise | Op::EditLower | Op::EditOff | Op::EditFull | Op::EditCut => {
                (Fades, Key)
            }
            Op::SliderDown | Op::SliderUp | Op::SliderFineDown | Op::SliderFineUp => {
                (Karaoke, Move)
            }
            Op::KaraokeRecordEcho | Op::KaraokeGame | Op::KaraokeNotes | Op::KaraokeKeep => {
                (Karaoke, Command)
            }
            Op::KaraokeNext => (KaraokeMode, Command),
            Op::KaraokeDemo | Op::BackdropSource => (KaraokeMode, Key),
            Op::SyncKeep | Op::SyncAgain => (Sync, Key),
            Op::DeskPrevStrip | Op::DeskNextStrip => (Desk, Move),
            Op::DeskMute | Op::DeskSolo => (Desk, Command),
            Op::LyricsPrevious | Op::LyricsNext | Op::LyricsNudge(..) => (LyricsEditor, Move),
            Op::LyricsPlay
            | Op::LyricsNotSung
            | Op::LyricsLevel(_)
            | Op::LyricsLevelReset
            | Op::LyricsWrite
            | Op::LyricsWriteLine
            | Op::LyricsDelete => (LyricsEditor, Key),
            Op::SynthAtom(_) | Op::SynthOctave(_) => (Synth, Move),
            Op::SynthNote(_) => (Synth, Key),
            Op::SynthNew
            | Op::SynthSave
            | Op::SynthSaveAs
            | Op::SynthRename
            | Op::SynthDelete
            | Op::SynthDiscard
            | Op::SynthAddLayer
            | Op::SynthReplaceLayer
            | Op::SynthRemoveLayer => (Synth, Command),
            Op::Seq(_) | Op::SeqSwitch => (SeqGrid, Move),
            Op::SeqTranspose(_) => (Sequencer, Move),
            Op::SeqPlay | Op::SeqPlayTrack | Op::SeqPlayFrom | Op::SeqMute | Op::SeqSolo => {
                (Sequencer, Key)
            }
            Op::SeqLibrary(_) => (Sequencer, Command),
            Op::ThemeStep(_) => (Themes, Move),
            Op::ThemesSection => (Themes, Command),
            Op::ThemesHear => (Themes, Key),
            Op::ThemesReset => (Themes, Command),
            Op::ShaderLayer(_) | Op::ShaderMove(_) => (Shader, Move),
            Op::ShaderRemove | Op::ShaderKeep | Op::ShaderDiscard | Op::ShaderDelete => {
                (Shader, Command)
            }
            Op::StoryView(_) => (Story, Move),
            Op::StoryReset | Op::StorySway(_) | Op::StoryHoles | Op::StoryRaw => (Story, Key),
        }
    }

    /// The tab or screen whose own operation it is: done only where that
    /// shows, and from anywhere else answered with where it is done.
    /// [`Context::Global`]: done anywhere, or by whatever shows (the moves,
    /// `enter`, `esc`). The lyrics editor, which takes every key first,
    /// shares the Transition tab's view keys ([`Op::FitLyrics`],
    /// [`Op::Follow`]).
    pub fn home(self) -> Context {
        self.meta().0
    }

    /// What it is: a move, a key of the place it is pressed in, or a
    /// command.
    pub fn kind(self) -> Kind {
        self.meta().1
    }

    /// Whether the palette lists it: the commands.
    pub fn in_palette(self) -> bool {
        self.kind() == Kind::Command
    }
}

/// What an operation is ([`Op::kind`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A cursor, a selection or a value a step on or back: a preview
    /// follows it.
    Move,
    /// A key of the place it is pressed in, done to what is there: `enter`,
    /// `esc` and the typing keys, a key held, a bar counted from the one
    /// heard, a fade's point, the lyrics editor's word, the sync's answer.
    Key,
    /// A command, the palette's.
    Command,
}
