//! Renders the player's screens to files, with a fixture track playing
//! through the null output (no device) and a generated cover: `gui-*.png`
//! as the window draws them ([`Gui::view`], with iced's headless renderer:
//! the widgets iced draws and what the GPU draws itself, Karaoke mode's
//! stage among it), and for each a `gui-*.txt` with the outline of its
//! models (none for Karaoke mode); Karaoke mode's Edit Mode on a made-up
//! song whose voice is made from its words (`gui-karaoke-edit*`). Each screen at 1280 × 800 at scale
//! 1, and as `gui-*-hidpi` at 1512 × 982 at scale 2.
//! The settings with the theme list open (`gui-settings-themes`); the
//! Synth tab with a layer added to the brass and the list of layers open
//! (`gui-synth-layers`), searched (`gui-synth-search`) and asking a name for Save as
//! (`gui-synth-save-as`); the Sequencer tab on a jingle (`gui-sequencer`),
//! a track unfolded into its roll (`gui-sequencer-roll`, a track muted,
//! one soloed; `gui-sequencer-unfolded` mid-list), a moment into one
//! folding and the next unfolding (`gui-sequencer-between`), a drum's
//! (`gui-sequencer-drum`), with no song's key (`gui-sequencer-nosong`), a
//! track off the grid unfolded into its settings
//! (`gui-sequencer-settings`), a track timed by seconds unfolded into its
//! seconds' roll (`gui-sequencer-seconds`) and asking a name for Save as
//! (`gui-sequencer-save-as`); the Themes tab with an event's jingle list
//! searched (`gui-themes-picker`), its swaps (`gui-themes-swaps`), lines of
//! the user's set back, deleted and broken (`gui-themes-mine`,
//! `gui-themes-mine-swaps`) and a swap being added
//! (`gui-themes-swaps-add`).
//! The main screen also with tags and a device name too long for any
//! column (`gui-main-long`), with tags in Japanese (`gui-main-cjk`),
//! narrow (`gui-main-narrow`, `gui-main-narrow-long`), and last without
//! a cover (`gui-main-noart`, the Japanese tags), the Shader tab too
//! (`gui-shader-noart`).
//! The queue with a song being got ready, its preparation in the right
//! column at each step: the stems being separated (`gui-prep-stems`), the
//! key found (`gui-prep-key`), the beat found (`gui-prep-beat`), the words
//! timed (`gui-prep-words`), its moods being heard (`gui-prep-moods`),
//! its story planned, its words typed over the
//! cover (`gui-prep-plan`), its scenes drawn over the cover's tiles
//! (`gui-prep-story`), and its latest scene's Gaussians as they are made
//! (`gui-prep-splats`); made-up results, as the workers would tell them.
//! The Story tab on a made-up song's moods, no story made
//! (`gui-story-moods`). The Story tab on a real song (`gui-story*`, only where
//! `JODEL_STORY_SONG` names its folder in a data folder: [`story_shots`]).
//! The setup screen comes first, on a made-up web: under way
//! (`gui-setup`) and stopped by a failure (`gui-setup-failed`), each with
//! its outline as the text. The fonts are the player's own, as built in.
//!
//! ```text
//! cargo run --release -p jodeldiplom --example shots -- OUT_DIR [--real-devices] [--only NAME]
//! ```
//!
//! `--real-devices` lists this machine's output devices in the settings
//! shot (nothing is opened or played); otherwise a made-up list is shown.
//! `--only NAME`: only the shots whose names start with `NAME`.
//! `--smallest`: every screen also in the window's smallest size, 480 ×
//! 300, at scale 1 and 2 (`gui-*-smallest`, `gui-*-smallest-hidpi`).
//! `--theme NAME`: every screen in that karaoke theme (its menus' dress:
//! [`jodeldiplom::theme::Theme::ui`]), Classic otherwise.

#[path = "../tests/common/mod.rs"]
mod common;
mod headless;
mod prep;
#[path = "../tests/common/setup.rs"]
mod setup_web;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use iced::{window, Size};
use jodel_output::SimClock;
use jodeldiplom::app::{AppOptions, Output};
use jodeldiplom::core::keymap::Op;
use jodeldiplom::core::themes_tab::Section;
use jodeldiplom::core::{Action, DeviceChoice, Effect, Screen, Side, State};
use jodeldiplom::gui::window::{Gui, Message};
use jodeldiplom::theme::Theme;

use headless::Headless;

// The fonts build.rs found: `EMBEDDED_FONTS`.
include!(concat!(env!("OUT_DIR"), "/fonts.rs"));

/// The window's smallest size, in logical pixels (`--smallest`).
const SMALLEST: Size = Size::new(480.0, 300.0);

/// The sizes every screen is shot at: a name's suffix, the window's size
/// in logical pixels, its scale.
const SIZES: [(&str, Size, f32); 2] = [
    ("", Size::new(1280.0, 800.0), 1.0),
    ("-hidpi", Size::new(1512.0, 982.0), 2.0),
];

fn fake_devices() -> Result<Vec<DeviceChoice>, String> {
    Ok(vec![
        DeviceChoice {
            id: Some("usb-dac".into()),
            name: "Speakers (USB Audio DAC) (default)".into(),
            summary: "44.1 48 88.2 96 176.4 192 352.8 384 kHz · S32/S24in32 · 2 ch".into(),
        },
        DeviceChoice {
            id: Some("hdmi".into()),
            name: "Monitor (HDMI)".into(),
            summary: "48 96 192 kHz · S24_3/S16 · 2/8 ch".into(),
        },
    ])
}

/// The window the shots are taken in, and where they go.
struct Shots {
    gui: Gui,
    headless: Headless,
    id: window::Id,
    out: PathBuf,
}

impl Shots {
    /// `state` in a window of `size` (logical pixels) at `scale`, as
    /// `gui-{name}.png` and `.txt`: told the window's size and scale as a
    /// window would, ticked once (the frame drawn whole), then the view
    /// drawn, what the keys are on kept in view (as after a key), and
    /// drawn again once what eases in has settled, and rendered.
    fn shot(&mut self, name: &str, state: &State, size: Size, scale: f32) {
        self.show(state, size, scale);
        // What eases (the tabs' pill, a row's selection, the palette
        // coming in) settled, as a person sees it a moment later.
        self.headless.settled(&self.gui, size);
        self.save(name, size, scale);
    }

    /// `before` settled in a window of `size` at `scale`, then `after`
    /// shown and drawn `at` into what eases between them (a row folding,
    /// another unfolding), as `gui-{name}.png` and `.txt`.
    fn shot_between(
        &mut self,
        name: &str,
        (before, after): (&State, &State),
        at: Duration,
        (size, scale): (Size, f32),
    ) {
        self.show(before, size, scale);
        self.headless.settled(&self.gui, size);
        self.show(after, size, scale);
        self.headless.after(&self.gui, size, at);
        self.save(name, size, scale);
    }

    /// `state` shown in a window of `size` at `scale`: told the window's
    /// size and scale as a window would, ticked once (the frame drawn
    /// whole), the view drawn and what the keys are on kept in view.
    fn show(&mut self, state: &State, size: Size, scale: f32) {
        let event = |e| Message::Event(iced::Event::Window(e), self.id);
        self.gui.show(state.clone());
        let _ = self.gui.update(event(window::Event::Resized(size)));
        let _ = self.gui.update(event(window::Event::Rescaled(scale)));
        let _ = self.gui.update(Message::Frame(Instant::now()));
        self.headless.frame(&self.gui, size);
        self.headless.keep_in_view(&self.gui, size);
    }

    /// The last frame drawn rendered as `gui-{name}.png`, the outline of
    /// what shows as `gui-{name}.txt`.
    fn save(&mut self, name: &str, size: Size, scale: f32) {
        let path = self.out.join(format!("gui-{name}.png"));
        write_png(&path, &self.headless.screenshot(scale));
        durable::write_atomic(
            &self.out.join(format!("gui-{name}.txt")),
            self.text(size).as_bytes(),
        )
        .expect("write the text");
        println!(
            "{} ({} × {} at {scale})",
            path.display(),
            size.width,
            size.height
        );
    }

    /// The outline of what shows in a window of `size`: its screen's
    /// models (none for Karaoke mode, a picture).
    fn text(&self, size: Size) -> String {
        use jodeldiplom::view::{help, now, settings};
        match self.gui.state() {
            Some(s) if s.screen == Screen::NowPlaying => {
                now::NowPlaying::of(s, s.heard()).to_string()
            }
            Some(s) if s.screen == Screen::Settings => settings::Settings::of(s).to_string(),
            Some(s) if s.screen == Screen::Help => help::Page::of(s).to_string(),
            Some(s) if s.screen == Screen::Main => main_outline(s, size),
            _ => String::new(),
        }
    }

    /// `state` shown, its frames drawn until the Story tab's pictures are
    /// loaded (iced loads them on a thread of its own) and its viewer has
    /// its Gaussians on the GPU (read on their thread, then sent over a
    /// share a frame; 30 s at the most), then saved as `shot` saves.
    fn shot_story(&mut self, name: &str, state: &State, size: Size, scale: f32) {
        self.show(state, size, scale);
        let mut after = 0;
        for i in 0..1500 {
            std::thread::sleep(Duration::from_millis(20));
            let _ = self.gui.update(Message::Frame(Instant::now()));
            self.headless.frame(&self.gui, size);
            // What the GPU is sent goes over as a frame is rendered.
            if i % 10 == 9 {
                let _ = self.headless.screenshot(scale);
            }
            let r = self.gui.state().map(|s| s.story_tab.readout.clone());
            let viewer = self
                .gui
                .state()
                .is_some_and(jodeldiplom::core::story_tab::viewer_shows);
            let done = |r: jodeldiplom::core::story_tab::Readout| {
                !viewer || r.count.is_some() || r.note == Some("none made for this scene")
            };
            if r.is_some_and(done) {
                after += 1;
                if after > 90 {
                    break;
                }
            }
        }
        // A picture past iced's size for sending at once goes over on its
        // thread once a frame is rendered: rendered once, then again.
        let _ = self.headless.screenshot(scale);
        std::thread::sleep(Duration::from_millis(300));
        self.headless.frame(&self.gui, size);
        self.headless.settled(&self.gui, size);
        self.save(name, size, scale);
    }

    /// `state` in a window of `cells` of the old cells, at a scale of 1.
    fn cells_shot(&mut self, name: &str, state: &State, cells: (u16, u16)) {
        self.shot(name, state, common::window(cells.0, cells.1), 1.0);
    }
}

/// The main screen's models in a window of `size`: the list pane (its
/// tabs, the browser's or the queue's rows), the right column's text (or
/// the summary under the list), the side's tab, the command palette, the
/// bottom bar.
fn main_outline(state: &State, size: Size) -> String {
    use jodeldiplom::view::{bottom, command_palette, info, karaoke, list, transition};
    let m = jodeldiplom::gui::metrics::main(size, state.side);
    let mut out = list::Pane::of(state, m.pane.width).to_string();
    match state.side {
        Side::Transition => out.push_str(&transition::Tab::of(state, state.heard()).to_string()),
        Side::Karaoke => out.push_str(&karaoke::Tab::of(state).to_string()),
        Side::Synth => out.push_str(&jodeldiplom::view::synth::SynthView::of(state).to_string()),
        Side::Sequencer => {
            let m = jodeldiplom::view::sequencer::SequencerView::of(state);
            out.push_str(&m.to_string());
        }
        Side::Themes => out.push_str(&jodeldiplom::view::themes::ThemesView::of(state).to_string()),
        Side::Shader => out.push_str(&jodeldiplom::gui::shader::outline(state)),
        Side::Story => out.push_str(&jodeldiplom::gui::story::outline(state)),
        Side::Browser | Side::Queue | Side::Mixer => {}
    }
    // The right column: a song's preparation while it shows, its cover
    // alone once it is ready, else the track's text.
    match (&m.right, jodeldiplom::view::prep::PrepView::of(state)) {
        (Some(_), Some(prep)) => out.push_str(&prep.to_string()),
        (Some(_), None) if jodeldiplom::view::prep::cover_alone(state).is_some() => {
            out.push_str("[cover alone]\n");
        }
        (Some(_), None) => out.push_str(&info::Info::of(state).to_string()),
        (None, _) => {}
    }
    if m.summary.is_some() {
        out.push_str(&info::Info::of(state).summary());
    }
    if let Some(palette) = command_palette::Palette::of(state, 8) {
        out.push_str(&palette.to_string());
    }
    out.push_str(
        &bottom::Bar::of(
            state,
            size.width,
            jodeldiplom::gui::metrics::compact(size.height),
        )
        .to_string(),
    );
    out
}

/// `image` into the PNG file `path`.
fn write_png(path: &Path, image: &image::RgbaImage) {
    let mut png = durable::AtomicFile::create(path).expect("write the PNG");
    image
        .write_to(&mut png, image::ImageFormat::Png)
        .expect("a PNG");
    png.commit().expect("write the PNG");
}

/// The setup screen under way (a download stalled part-way, its speed
/// known), stopped (offline), and as every start shows it first (the
/// files looked for, the player's own start to come), as `gui-setup*.png`
/// with the screen's outline as `gui-setup*.txt`, in `theme`.
fn setup_shots(
    headless: &mut Headless,
    out: &Path,
    scratch: &Path,
    theme: &'static jodeldiplom::theme::Theme,
) {
    use jodeldiplom::view::setup::Screen;
    use setup_web::{start, when, Web};
    let id = window::Id::unique();
    let stalls = Web::Stalls {
        share: 0.43,
        after: Duration::from_secs(4),
    };
    let mut screens = Vec::new();
    for (name, web) in [("setup", stalls), ("setup-failed", Web::Offline)] {
        let (setup, _made) = start(web, &scratch.join(name));
        when(&setup, |s| s.rate.is_some() || s.failure.is_some());
        screens.push((name, Gui::headless_setup(setup, theme)));
    }
    // The start: the files still looked for while it is taken (the
    // manifest waits until these shots are done).
    let (_found, finding) = std::sync::mpsc::channel::<()>();
    let mut options = AppOptions::new(scratch.to_path_buf());
    options.output = Output::Null(SimClock::Realtime);
    options.config.karaoke_theme = theme;
    let manifest = move || {
        let _ = finding.recv();
        Vec::new()
    };
    let work = Arc::new(jodeldiplom::setup::Real);
    screens.push((
        "setup-start",
        Gui::headless_starting(options, manifest, work),
    ));
    for (name, mut gui) in screens {
        let status = gui.setup_status().expect("the setup screen");
        for (suffix, size, scale) in SIZES {
            let event = |e| Message::Event(iced::Event::Window(e), id);
            let _ = gui.update(event(window::Event::Resized(size)));
            let _ = gui.update(event(window::Event::Rescaled(scale)));
            headless.frame(&gui, size);
            let path = out.join(format!("gui-{name}{suffix}.png"));
            write_png(&path, &headless.screenshot(scale));
            durable::write_atomic(
                &out.join(format!("gui-{name}{suffix}.txt")),
                Screen::of(&status).to_string().as_bytes(),
            )
            .expect("write the text");
            println!(
                "{} ({} × {} at {scale})",
                path.display(),
                size.width,
                size.height
            );
        }
    }
}

/// A microphone open for the shots: a USB headset.
fn shot_mic() -> jodeldiplom::core::karaoke::MicShown {
    jodeldiplom::core::karaoke::MicShown {
        id: Some("usb".into()),
        name: Some("Headset Microphone (USB Audio)".into()),
        error: None,
        silent: false,
    }
}

/// The microphones' list open on `side`, listed: the headset in use among
/// three.
fn shot_mics(side: Side) -> jodeldiplom::core::mics::MicList {
    use jodeldiplom::core::mics::{MicChoice, MicList};
    let mics = [
        ("array", "Microphone Array (Realtek Audio)"),
        ("usb", "Headset Microphone (USB Audio)"),
        ("cable", "CABLE Output (Virtual Cable)"),
    ];
    MicList {
        on: side,
        mics: Some(
            mics.iter()
                .map(|&(id, name)| MicChoice {
                    id: id.into(),
                    name: name.into(),
                })
                .collect(),
        ),
        cursor: 0,
    }
}

/// The playing track's words timed over the Transition tab's span: a line sung
/// from a quarter of the way in, its words a little apart.
fn sung_words(state: &mut State) {
    use jodel_lyrics::{Lyrics, Source};
    use jodeldiplom::core::lanes::Block;
    use jodeldiplom::core::transition::viewport;
    let Some(index) = state.playing.track.as_ref().map(|t| t.index) else {
        return;
    };
    let path = state.queue.paths[index].clone();
    let text = "Mister rock and roll, take me home tonight";
    let (start, end) = viewport::window(state, Block::Now, state.playing.position);
    let mut timed = Lyrics::parse_text(text, Source::Lrclib);
    let words = &mut timed.lines[0].words;
    let n = words.len() as f64;
    for (k, w) in words.iter_mut().enumerate() {
        let at = start + (end - start) * (0.3 + 0.6 * k as f64 / n);
        w.start = Some(at);
        w.end = Some(at + (end - start) * 0.6 / n * if k == 0 { 0.9 } else { 0.5 });
    }
    timed.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc:shots", 1));
    timed.timing.detail = jodel_lyrics::Detail::Words;
    state.karaoke.lyrics.insert(
        path,
        jodeldiplom::core::karaoke::SongLyrics::Found {
            lyrics: std::sync::Arc::new(Lyrics::parse_text(text, Source::Lrclib)),
            shown: std::sync::Arc::new(timed),
            found: None,
        },
    );
}

/// `state` with the playing track's title, artist and album as given,
/// and its device where one is given.
fn retagged(state: &State, [title, artist, album]: [&str; 3], device: Option<&str>) -> State {
    let mut state = state.clone();
    if let Some(track) = state.playing.track.as_mut() {
        let mut info = (*track.info).clone();
        info.tags.title = Some(title.into());
        info.tags.artist = Some(artist.into());
        info.tags.album = Some(album.into());
        track.info = Arc::new(info);
        if let Some(device) = device {
            track.device = device.into();
        }
    }
    state
}

/// Tags too long for any column, and a device name as long as they come.
const LONG: [&str; 3] = [
    "Everything You Always Wanted to Hear (Extended Twelve-Inch Remix, Remastered 2026)",
    "The Very Long Named Orchestra and Choir of Somewhere Far Away",
    "Collected Recordings, Volume Seventeen: The Late Night Sessions",
];
const LONG_DEVICE: &str = "Digital Output (High Definition Audio Device 2)";

/// Tags in Japanese.
const CJK: [&str; 3] = [
    "春の海辺で聴いた歌",
    "山田花子と星の楽団",
    "夏の終わりのメロディー 第二集",
];

/// The Transition tab's generated tracks (`common::transition_state`) in
/// `theme`, as every other shot is.
fn generated(theme: &'static Theme) -> State {
    let mut state = common::transition_state(120, 36);
    state.config.karaoke_theme = theme;
    state
}

/// A made-up song for Karaoke mode's Edit Mode on the Transition tab's
/// tracks: two lines sung from 62 s on the playing track, its voice's stem
/// and its melody made from them (each word's attack, its held note with a
/// little vibrato, its release, a tune up and down a scale), and the words
/// as the aligner timed them a little off the voice in places, the second
/// line's first two a backing vocal; Karaoke mode on it, the song paused in
/// the first line, Edit Mode on (slid in).
fn edit_song(theme: &'static Theme) -> (State, Vec<jodeldiplom::core::Effect>) {
    use jodel_lyrics::{Lyrics, Source};
    use jodel_rhythm::waveform::FPS;
    use jodeldiplom::core::{Rhythm, Rhythmed};
    let mut state = generated(theme);
    state.side = Side::Karaoke;
    let index = state.playing.track.as_ref().map_or(1, |t| t.index);
    let path = state.queue.paths[index].clone();
    let lines: [&[(&str, f64)]; 2] = [
        &[
            ("Mister", 0.55),
            ("rock", 0.35),
            ("and", 0.2),
            ("roll,", 0.7),
            ("take", 0.3),
            ("me", 0.25),
            ("home", 0.45),
            ("tonight", 0.95),
        ],
        &[
            ("(oh", 0.3),
            ("yeah)", 0.5),
            ("the", 0.2),
            ("lights", 0.45),
            ("are", 0.25),
            ("low", 0.6),
            ("along", 0.4),
            ("the", 0.2),
            ("river", 1.0),
        ],
    ];
    // Where each word is sung.
    let mut sung = Vec::new();
    let mut t = 62.0;
    for line in lines {
        for &(_, length) in line {
            sung.push((t, t + length));
            t += length + 0.09;
        }
        t += 1.1;
    }
    let text: String = lines
        .iter()
        .map(|l| l.iter().map(|w| w.0).collect::<Vec<_>>().join(" ") + "\n")
        .collect();
    let mut timed = Lyrics::parse_text(&text, Source::Lrclib);
    // The aligner a little off in places: "roll," early, "lights" short.
    let off = |k: usize| match k {
        3 => (-0.12, -0.18),
        11 => (0.0, -0.2),
        _ => (0.0, 0.0),
    };
    for (k, w) in timed
        .lines
        .iter_mut()
        .flat_map(|l| &mut l.words)
        .enumerate()
    {
        let (a, b) = sung[k];
        let (da, db) = off(k);
        (w.start, w.end, w.confidence) = (Some(a + da), Some(b + db), 0.8);
        w.raw = Some((a, b));
    }
    timed.timing.origin = jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc:shots", 1));
    timed.timing.detail = jodel_lyrics::Detail::Words;
    // The voice's stem and its melody from what is sung.
    let Some(Rhythm::Ready(r)) = state.rhythm.get(&path).cloned() else {
        panic!("the playing track is analysed");
    };
    let mut waveform = common::waveform(245.0, 128.0, 0.4, 1e9);
    let level = |t: f64| -> f64 {
        sung.iter()
            .map(|&(a, b)| {
                if t < a - 0.01 || t > b + 0.08 {
                    return 0.0;
                }
                let attack = ((t - a) / 0.03).clamp(0.0, 1.0);
                let release = (1.0 - (t - b) / 0.08).clamp(0.0, 1.0);
                let held =
                    0.82 + 0.1 * ((t - a) * 34.0).sin() - 0.25 * ((t - a) / (b - a)).min(1.0);
                attack * release * held.max(0.3)
            })
            .fold(0.0, f64::max)
    };
    if let Some(stems) = waveform.stems.as_mut() {
        let vocals = &mut stems[3];
        for (i, (peak, rms)) in vocals.peak.iter_mut().zip(&mut vocals.rms).enumerate() {
            let breath = 0.03 + 0.02 * ((i as f64) * 0.37).sin().abs();
            let v = level(i as f64 / FPS).max(breath);
            *peak = (v * 235.0) as u8;
            *rms = (v * 170.0) as u8;
        }
    }
    if let Some(melody) = waveform.melody.as_mut() {
        let tune = [0, 2, 4, 5, 7, 5, 4, 2, 0, 4, 7, 9, 7, 4, 2, 0, 2];
        for (i, (cents, sure)) in melody.cents.iter_mut().zip(&mut melody.sure).enumerate() {
            let t = i as f64 / FPS;
            let k = sung.iter().position(|&(a, b)| t >= a && t < b);
            (*cents, *sure) = match k {
                Some(k) => ((6000 + 100 * tune[k % tune.len()]) as u16, 255),
                None => (0, 0),
            };
        }
    }
    state.rhythm.insert(
        path.clone(),
        Rhythm::Ready(Arc::new(Rhythmed::new(
            (*r.analysis).clone(),
            Some(waveform),
        ))),
    );
    state.karaoke.lyrics.insert(
        path,
        jodeldiplom::core::karaoke::SongLyrics::Found {
            lyrics: Arc::new(Lyrics::parse_text(&text, Source::Lrclib)),
            shown: Arc::new(timed),
            found: None,
        },
    );
    state.screen = Screen::Karaoke;
    state.karaoke.lyrics_wanted = jodeldiplom::core::karaoke::lyrics_wanted(&state);
    state.playing.state = jodel_playback::PlayState::Paused;
    state.playing.position = 63.1;
    state.drawn_heard = Some(63.1);
    let effects = jodeldiplom::core::update(&mut state, Action::Op(Op::KaraokeEdit));
    let slid = state.now_ms + jodeldiplom::core::karaoke::edit::SLIDE_MS;
    jodeldiplom::core::update(&mut state, Action::Tick(slid));
    (state, effects)
}

/// The song's notes made from its lyrics as shown and its melody, as the
/// microphone's thread makes them each frame: the stage lays its words out
/// from them.
fn sung_notes(state: &mut State) {
    use jodeldiplom::core::karaoke::{lyrics_of, song_index, SongLyrics};
    let index = song_index(state).expect("a song");
    let path = state.queue.paths[index].clone();
    let Some(SongLyrics::Found { shown, .. }) = lyrics_of(state, index) else {
        return;
    };
    let shown = Arc::clone(shown);
    let waveform = match state.rhythm.get(&path) {
        Some(jodeldiplom::core::Rhythm::Ready(r)) => r.waveform.clone(),
        _ => None,
    };
    if let Some(waveform) = waveform {
        state.karaoke.singing.prepare(&path, &shown, &waveform);
    }
}

/// Edit Mode's shots: "home" moved a little later and "roll," sliding up a
/// fourth, "roll," selected (`karaoke-edit`); "tonight" being written
/// (`karaoke-edit-word`); the second line being written
/// (`karaoke-edit-line`); leaving with the edits not saved
/// (`karaoke-edit-ask`).
fn edit_shots(theme: &'static Theme) -> Vec<(&'static str, State)> {
    use jodeldiplom::core::karaoke::edit::EditAct;
    use jodeldiplom::core::lyric_edit::Part;
    let act = |s: &mut State, what: EditAct| {
        jodeldiplom::core::update(s, Action::KaraokeEdit(what));
    };
    // `up`: a share of the lane from its middle to its top, as the pointer
    // gives it.
    let drag = |s: &mut State, (line, word): (usize, usize), part, (secs, up): (f64, f64)| {
        act(s, EditAct::Hold { line, word, part });
        let across = secs != 0.0;
        act(s, EditAct::Drag { secs, up, across });
        act(s, EditAct::Drop);
        sung_notes(s);
    };
    let (mut base, effects) = edit_song(theme);
    sung_notes(&mut base);
    // Two takes of the same words, one deliberately late by over a second.
    let mut inspector = base.clone();
    for effect in effects {
        if let jodeldiplom::core::Effect::LyricVersions(path, id) = effect {
            let original = jodeldiplom::core::karaoke::edit::edit_mode(&inspector)
                .unwrap()
                .editor
                .lyrics
                .clone();
            let mut late = original.clone();
            late.timing.origin =
                jodel_lyrics::Origin::Aligner(jodel_lyrics::Maker::new("ctc:shots", 2));
            for w in late.lines.iter_mut().flat_map(|l| &mut l.words) {
                w.start = w.start.map(|t| t + 1.1);
                w.end = w.end.map(|t| t + 1.1);
            }
            use jodeldiplom::core::karaoke::edit::labels::{Label, LabelKind};
            let label = |kind, start, end| Label { kind, start, end };
            let read = jodeldiplom::core::karaoke::edit::takes::Read {
                path,
                id,
                takes: Ok(vec![Arc::new(original), Arc::new(late)]),
                // Overlapping labels: the pill box stacks them in three rows.
                labels: Some(vec![
                    label(LabelKind::BackingVocals, 61.6, 64.9),
                    label(LabelKind::Breath, 62.55, 62.8),
                    label(LabelKind::Vocalise, 63.4, 64.3),
                    label(LabelKind::ShoutOrLaugh, 64.0, 64.6),
                    label(LabelKind::Unclear, 65.2, 66.0),
                ]),
            };
            jodeldiplom::core::update(&mut inspector, Action::EditRead(Box::new(read)));
        }
    }
    act(&mut inspector, EditAct::Audit);
    use jodeldiplom::core::karaoke::edit::inspect::{Act, Evidence};
    let requests = jodeldiplom::core::update(
        &mut inspector,
        Action::KaraokeEdit(EditAct::Inspect(Act::Toggle)),
    );
    for request in requests {
        if let jodeldiplom::core::Effect::InspectVoice(path, id) = request {
            let mut voice = vec![0.; 76 * 16000];
            for (k, (_, w)) in jodeldiplom::core::karaoke::edit::edit_mode(&inspector)
                .unwrap()
                .editor
                .lyrics
                .words()
                .enumerate()
            {
                let Some((a, b)) = w.raw.or(w.start.zip(w.end)) else {
                    continue;
                };
                for (i, sample) in voice
                    .iter_mut()
                    .enumerate()
                    .take((b * 16000.) as usize)
                    .skip((a * 16000.) as usize)
                {
                    let t = i as f64 / 16000. - a;
                    let phase = std::f64::consts::TAU * t * (160. + (k % 4) as f64 * 22.);
                    let signal: f64 = (1..=12).map(|h| (phase * h as f64).sin() / h as f64).sum();
                    *sample =
                        (0.15 * signal + 0.07 * (phase * 23.).sin() * (-t * 28.).exp()) as f32;
                }
            }
            let empty = jodel_lyrics::ctc::Emissions {
                tokens: 0,
                logp: vec![],
                frame_seconds: 0.02,
            };
            let heard = |start, end, text: &str| jodel_lyrics::asr::Part {
                start,
                end,
                text: text.into(),
            };
            let windows = [
                heard(60., 63., "Mister rock"),
                heard(
                    61.5,
                    64.5,
                    "Mister rock and roll, take me home tonight, let me hear you sing",
                ),
                heard(
                    63.,
                    66.,
                    "And roll, take me home tonight, take me home tonight",
                ),
                heard(64.5, 67.5, "Take me home tonight"),
                heard(66., 69., "Tonight"),
            ];
            let parts = [heard(45.,70.,"Mister rock and roll, take me home tonight. The scene goes quiet and the band comes back for one more song. The lights are low, the crowd sings along.")];

            let capture = jodeldiplom::work::lyrics::evidence::Capture {
                voice,
                pitch: Default::default(),
                transcript: jodel_lyrics::asr::Transcript {
                    parts: parts.to_vec(),
                    ..Default::default()
                },
                glimpses: windows.to_vec(),
                emissions: empty,
            };
            let tracks = jodeldiplom::work::lyrics::tracks::VocalTracks::of(&capture, true);
            let ev = Evidence::of(tracks);
            jodeldiplom::core::update(
                &mut inspector,
                Action::InspectRead(path, id, Ok(Arc::new(ev))),
            );
        }
    }
    // A kind picked from the labels' palette, and a label selected.
    {
        use jodeldiplom::core::karaoke::edit::labels::{LabelAct, LabelKind};
        act(
            &mut inspector,
            EditAct::Label(LabelAct::Kind(LabelKind::Spoken)),
        );
        // The Vocalise label (third by start), by its body.
        let on = Some((2, Part::Middle));
        act(
            &mut inspector,
            EditAct::Label(LabelAct::Press { time: 63.8, on }),
        );
        act(&mut inspector, EditAct::Drop);
    }
    sung_notes(&mut inspector);
    let mut tracks = inspector.clone();
    act(
        &mut tracks,
        EditAct::Inspect(jodeldiplom::core::karaoke::edit::inspect::Act::Tracks),
    );
    drag(&mut base, (0, 6), Part::Middle, (0.08, 0.0));
    drag(&mut base, (0, 3), Part::End, (0.0, 0.6));
    let double = |s: &mut State, what: &dyn Fn(&mut State)| {
        what(s);
        what(s);
        sung_notes(s);
    };
    let mut word = base.clone();
    double(&mut word, &|s| {
        act(
            s,
            EditAct::Hold {
                line: 0,
                word: 7,
                part: Part::Middle,
            },
        );
        act(s, EditAct::Drop);
    });
    act(&mut word, EditAct::Draft("tonite".into()));
    let mut line = base.clone();
    double(&mut line, &|s| act(s, EditAct::PressLine(1)));
    act(
        &mut line,
        EditAct::Draft("(oh yeah) the lights are low along the river bend".into()),
    );
    let mut ask = base.clone();
    jodeldiplom::core::update(&mut ask, Action::Op(Op::KaraokeEdit));
    vec![
        ("karaoke-edit", base),
        ("karaoke-edit-inspector", inspector),
        ("karaoke-edit-inspector-tracks", tracks),
        ("karaoke-edit-word", word),
        ("karaoke-edit-line", line),
        ("karaoke-edit-ask", ask),
    ]
}
fn main() {
    let mut args = std::env::args().skip(1);
    let out = PathBuf::from(args.next().expect("give an output folder"));
    let rest: Vec<String> = args.collect();
    let real = rest.iter().any(|a| a == "--real-devices");
    let only = rest
        .iter()
        .position(|a| a == "--only")
        .map(|i| rest.get(i + 1).cloned().expect("--only NAME"));
    let wanted = |name: &str| only.as_ref().is_none_or(|o| name.starts_with(o.as_str()));
    let smallest = rest.iter().any(|a| a == "--smallest");
    let theme = rest.iter().position(|a| a == "--theme").map(|i| {
        let name = rest.get(i + 1).expect("--theme NAME");
        jodeldiplom::theme::Theme::named(name).expect("a theme's name")
    });
    let theme = theme.unwrap_or_default();
    std::fs::create_dir_all(&out).unwrap();
    jodeldiplom::gui::fonts::use_fonts(EMBEDDED_FONTS);
    let mut headless = Headless::new().expect("a GPU");
    println!("drawn by {}", headless.name());
    let scratch = jodel_testkit::TempDir::new("shots-setup");
    if wanted("setup") {
        setup_shots(&mut headless, &out, &scratch, theme);
    }

    let tree = common::music_tree("shots");
    let mut options = AppOptions::new(tree.album.clone());
    options.output = Output::Null(SimClock::Realtime);
    options.saved = options.config.clone();
    options.devices = if real {
        Arc::new(jodeldiplom::desk_wiring::list_devices)
    } else {
        Arc::new(fake_devices)
    };
    // The app runs under the shots: no microphone of this machine opened
    // on the Karaoke and Mixer tabs.
    options.mic = Arc::new(|_| Err("no microphone".into()));
    options.mics = Arc::new(|| Ok(Vec::new()));
    let mut app = common::fitted_app(options, 120, 36);
    let ok = common::wait_for(&mut app, Duration::from_secs(10), |app| {
        !app.state.browser.loading && app.state.pending.is_empty() && !app.state.details.is_empty()
    });
    assert!(ok, "the folder was not listed");
    app.run(Effect::ListDevices);
    common::wait_for(&mut app, Duration::from_secs(20), |app| {
        app.state.settings.devices.is_some()
    });

    // Play "02 Ramp 48" (the third row, after the parent row and the
    // first file): the whole folder is queued and playing starts there.
    app.dispatch(Action::SelectRow(2));
    app.dispatch(Action::Op(Op::OpenReplace));
    let playing = common::wait_for(&mut app, Duration::from_secs(10), |app| {
        app.state.playing.track.is_some()
            && app.state.playing.position >= 0.05
            && app.art().is_some()
    });
    assert!(playing, "the track did not start");
    let mut state = app.state.clone();
    state.message = None;
    state.config.karaoke_theme = theme;
    let screens: Vec<(&str, State)> = {
        let mut queue = state.clone();
        queue.side = Side::Queue;
        if let Some(song) = queue.queue.paths.get(1) {
            queue.facts.entry(song.clone()).or_default().audited = true;
        }
        let mut now = state.clone();
        now.screen = Screen::NowPlaying;
        let mut settings = state.clone();
        settings.screen = Screen::Settings;
        settings.settings.open = Some(jodeldiplom::core::SettingsList::Devices { cursor: 0 });
        // The rows alone, the stems' row selected, stems on a GPU.
        let mut settings_rows = state.clone();
        settings_rows.screen = Screen::Settings;
        settings_rows.settings.row = 6;
        settings_rows.gpu = jodeldiplom::core::Gpu::Present("a GPU".into());
        settings_rows.config.stems = true;
        // The data folder's list open on a folder of four.
        let mut settings_folders = state.clone();
        settings_folders.screen = Screen::Settings;
        settings_folders.settings.row = 10;
        let home = PathBuf::from(if cfg!(windows) {
            r"D:\Music"
        } else {
            "/home/me"
        });
        settings_folders.settings.open = Some(jodeldiplom::core::SettingsList::Folders(
            jodeldiplom::core::FolderPick {
                dir: Some(home.clone()),
                folders: Some(
                    ["Albums", "Downloads", "Karaoke", "Players"]
                        .iter()
                        .map(|n| home.join(n))
                        .collect(),
                ),
                cursor: 3,
            },
        ));
        // The theme list open on the karaoke theme's row, Halloween
        // selected in it.
        let mut settings_themes = state.clone();
        settings_themes.screen = Screen::Settings;
        settings_themes.settings.row = (jodeldiplom::core::SettingsRow::all().iter())
            .position(|r| *r == jodeldiplom::core::SettingsRow::Theme)
            .unwrap_or(0);
        settings_themes.settings.open = Some(jodeldiplom::core::SettingsList::Themes { cursor: 1 });
        let mut help = state.clone();
        help.screen = Screen::Help;
        let mut help_search = help.clone();
        jodeldiplom::core::update(&mut help_search, Action::Op(Op::Filter));
        for c in "volume".chars() {
            jodeldiplom::core::update(&mut help_search, Action::Type(c));
        }
        let mut filter = state.clone();
        jodeldiplom::core::update(&mut filter, Action::Op(Op::Filter));
        for c in "carr".chars() {
            jodeldiplom::core::update(&mut filter, Action::Type(c));
        }
        let mut palette = state.clone();
        jodeldiplom::core::update(&mut palette, Action::Op(Op::Palette));
        for c in "se".chars() {
            jodeldiplom::core::update(&mut palette, Action::Type(c));
        }
        vec![
            ("main", state.clone()),
            ("main-long", retagged(&state, LONG, Some(LONG_DEVICE))),
            ("main-cjk", retagged(&state, CJK, None)),
            ("queue", queue),
            ("prep-stems", prep::preparing(&state, "stems")),
            ("prep-key", prep::preparing(&state, "key")),
            ("prep-beat", prep::preparing(&state, "beat")),
            ("prep-words", prep::preparing(&state, "words")),
            ("prep-moods", prep::preparing(&state, "moods")),
            ("prep-plan", prep::preparing(&state, "plan")),
            ("prep-story", prep::preparing(&state, "story")),
            ("prep-splats", prep::preparing(&state, "splats")),
            ("story-moods", prep::moods_tab(&state)),
            ("nowplaying", now),
            ("settings", settings),
            ("settings-rows", settings_rows),
            ("settings-folders", settings_folders),
            ("settings-themes", settings_themes),
            ("help", help),
            ("help-search", help_search),
            ("filter", filter),
            ("palette", palette),
            // The Transition tab, on generated tracks with stems and waveforms,
            // the playing one's words timed.
            ("transition", {
                let mut m = generated(theme);
                sung_words(&mut m);
                m
            }),
            ("transition-palette", {
                // The command palette over the Transition tab's lanes.
                let mut m = generated(theme);
                sung_words(&mut m);
                jodeldiplom::core::update(&mut m, Action::Op(Op::Palette));
                for c in "tra".chars() {
                    jodeldiplom::core::update(&mut m, Action::Type(c));
                }
                m
            }),
            ("transition-set-up", {
                // A transition set up from the bar heard, drums first.
                let mut m = generated(theme);
                m.drawn_heard = Some(m.playing.position);
                jodeldiplom::core::update(&mut m, Action::Op(Op::TransitionPreset));
                jodeldiplom::core::update(&mut m, Action::Op(Op::TransitionZoomOut));
                m
            }),
            ("transition-held", {
                // The playing track's view held (its cursor moved on, bars
                // selected), the playhead going across it.
                let mut m = generated(theme);
                sung_words(&mut m);
                for o in [Op::TransitionBarForward, Op::TransitionBarForward] {
                    jodeldiplom::core::update(&mut m, Action::Op(o));
                }
                for _ in 0..3 {
                    jodeldiplom::core::update(&mut m, Action::Op(Op::TransitionSelectForward));
                }
                m
            }),
            ("transition-edit", {
                // Both cues set, drums first, the next track's bass fade
                // being edited.
                let mut m = generated(theme);
                for o in [
                    Op::Accept,
                    Op::Down,
                    Op::Accept,
                    Op::Up,
                    Op::TransitionPreset,
                    Op::TransitionEdit,
                ] {
                    jodeldiplom::core::update(&mut m, Action::Op(o));
                }
                m
            }),
            ("mixer", {
                // The Mixer tab: the player at 96 kHz, a preview crossfading
                // over it (so the master sums: not bit-perfect), the
                // microphone's strip selected and hearing.
                let mut d = state.clone();
                d.side = Side::Mixer;
                d.desk.selected = jodeldiplom::core::desk::Channel::Mic;
                common::fill_desk(&mut d, 96_000);
                d
            }),
            ("synth", {
                // The Synth tab on the brass, a layered sound: its layers,
                // the second shown.
                use jodeldiplom::core::synth_tab::SynthAction;
                let mut s = state.clone();
                s.side = Side::Synth;
                for a in [SynthAction::Pick("Brass".into()), SynthAction::Layer(1)] {
                    jodeldiplom::core::update(&mut s, Action::Synth(a));
                }
                s
            }),
            ("synth-layers", {
                // The brass with a layer added from the library after its
                // first (unsaved), then the list open to add another,
                // searched for "ch".
                use jodeldiplom::core::synth_tab::{LayerChoice, SynthAction};
                let mut s = state.clone();
                s.side = Side::Synth;
                jodeldiplom::core::update(&mut s, Action::Synth(SynthAction::Pick("Brass".into())));
                jodeldiplom::core::update(&mut s, Action::Op(Op::SynthAddLayer));
                let bell = LayerChoice::Instrument("Bell".into());
                jodeldiplom::core::update(&mut s, Action::Synth(SynthAction::LayerChoose(bell)));
                jodeldiplom::core::update(&mut s, Action::Op(Op::SynthAddLayer));
                for c in "ch".chars() {
                    jodeldiplom::core::update(&mut s, Action::Type(c));
                }
                s
            }),
            ("synth-search", {
                // The sounds searched for "pop", the search still typed.
                let mut s = state.clone();
                s.side = Side::Synth;
                jodeldiplom::core::update(&mut s, Action::Op(Op::Filter));
                for c in "pop".chars() {
                    jodeldiplom::core::update(&mut s, Action::Type(c));
                }
                s
            }),
            ("synth-save-as", {
                // Save as asked for the chime, a name the library refuses
                // written: why said, the answer faded.
                use jodeldiplom::core::synth_tab::SynthAction;
                let mut s = state.clone();
                s.side = Side::Synth;
                jodeldiplom::core::update(&mut s, Action::Synth(SynthAction::Pick("Chime".into())));
                jodeldiplom::core::update(&mut s, Action::Op(Op::SynthSaveAs));
                for _ in 0.."Chime copy".len() {
                    jodeldiplom::core::update(&mut s, Action::Op(Op::Erase));
                }
                for c in "pop".chars() {
                    jodeldiplom::core::update(&mut s, Action::Type(c));
                }
                s
            }),
            ("themes", {
                // The Themes tab on Winter's events, a word's pop at ×4
                // selected (in view), the defaults.
                use jodeldiplom::core::themes_tab::{Row, ThemesAction};
                let mut s = state.clone();
                s.side = Side::Themes;
                for a in [
                    ThemesAction::Theme("winter".into()),
                    ThemesAction::Select(Row::Event("word-x4".into())),
                ] {
                    jodeldiplom::core::update(&mut s, Action::Themes(a));
                }
                s
            }),
            ("themes-picker", {
                // Halloween's zap's jingle list open over the events,
                // searched for the rungs.
                use jodeldiplom::core::themes_tab::{Pick, ThemesAction};
                let mut s = state.clone();
                s.side = Side::Themes;
                for a in [
                    ThemesAction::Theme("halloween".into()),
                    ThemesAction::Pick(Pick::Jingle("zap".into())),
                ] {
                    jodeldiplom::core::update(&mut s, Action::Themes(a));
                }
                for c in "rung".chars() {
                    jodeldiplom::core::update(&mut s, Action::Type(c));
                }
                s
            }),
            ("sequencer", {
                // The top rung's stinger open, no track chosen, heard a
                // step up in Winter.
                use jodeldiplom::core::sequencer::preview::Listen;
                use jodeldiplom::core::sequencer::SeqAction;
                sequencer_on(
                    &state,
                    "stinger-x32",
                    &[
                        SeqAction::Listen(Listen::Transpose(1)),
                        SeqAction::Listen(Listen::Theme(1)),
                    ],
                )
            }),
            ("sequencer-nosong", {
                // No song's key known: the previews in C major, said in
                // the head; the tick's pip chosen, its roll spelled so.
                use jodeldiplom::core::sequencer::grid::GridAction;
                use jodeldiplom::core::sequencer::SeqAction;
                let mut quiet = state.clone();
                quiet.rhythm.clear();
                let pip = SeqAction::Grid(GridAction::Track(Some(1)));
                sequencer_on(&quiet, "tick", &[pip])
            }),
            ("sequencer-unfolded", {
                // The stinger's third track unfolded mid-list, rows above
                // it and below it, the keys still the list's (shot before
                // the rows are scrolled further down).
                use jodeldiplom::core::sequencer::grid::GridAction;
                use jodeldiplom::core::sequencer::SeqAction;
                let third = SeqAction::Grid(GridAction::Track(Some(2)));
                sequencer_on(&state, "stinger-x32", &[third])
            }),
            ("sequencer-roll", {
                // Its arpeggio unfolded: its roll and the sounds it plays,
                // the keys the grid's, the cursor on a note with a chip;
                // the octave muted, the arpeggio soloed.
                use jodeldiplom::core::sequencer::grid::GridAction;
                use jodeldiplom::core::sequencer::preview::Listen;
                use jodeldiplom::core::sequencer::SeqAction;
                use jodeldiplom::jingle::cursor::Focus;
                use jodeldiplom::jingle::edit::Row;
                let focus = Focus {
                    track: 5,
                    at: 720,
                    row: Row::Degree(8),
                };
                sequencer_on(
                    &state,
                    "stinger-x32",
                    &[
                        SeqAction::Listen(Listen::Mute(3)),
                        SeqAction::Listen(Listen::Solo(5)),
                        SeqAction::Grid(GridAction::Track(Some(5))),
                        SeqAction::Grid(GridAction::Press { focus, edit: None }),
                    ],
                )
            }),
            ("sequencer-cursor", {
                // The keys the grid's, its cursor on an empty cell: a
                // patch sunk into the felt and sewn round in the accent,
                // in the roll unfolded.
                use jodeldiplom::core::sequencer::grid::GridAction;
                use jodeldiplom::core::sequencer::SeqAction;
                use jodeldiplom::jingle::cursor::Focus;
                use jodeldiplom::jingle::edit::Row;
                let focus = Focus {
                    track: 5,
                    at: 960,
                    row: Row::Degree(4),
                };
                sequencer_on(
                    &state,
                    "stinger-x32",
                    &[
                        SeqAction::Grid(GridAction::Track(Some(5))),
                        SeqAction::Grid(GridAction::Press { focus, edit: None }),
                    ],
                )
            }),
            ("sequencer-cursor-steps", {
                // The same on a folded row: the first track's empty step
                // sewn round, its row's height.
                use jodeldiplom::core::sequencer::grid::GridAction;
                use jodeldiplom::core::sequencer::SeqAction;
                use jodeldiplom::jingle::cursor::Focus;
                use jodeldiplom::jingle::edit::Row;
                let focus = Focus {
                    track: 0,
                    at: 1440,
                    row: Row::Degree(1),
                };
                sequencer_on(
                    &state,
                    "stinger-x32",
                    &[SeqAction::Grid(GridAction::Press { focus, edit: None })],
                )
            }),
            ("sequencer-drum", {
                // The register's Thud unfolded (a drum: one row, its notes
                // the grid's height), a note added there and chosen (its
                // glow inside the grid), the jingle edited; the rows
                // scrolled to keep it in view.
                use jodeldiplom::core::sequencer::grid::GridAction;
                use jodeldiplom::core::sequencer::SeqAction;
                use jodeldiplom::jingle::cursor::Focus;
                use jodeldiplom::jingle::edit::{Edit, Reach, Row, TrackOp};
                let focus = Focus {
                    track: 9,
                    at: 480,
                    row: Row::Drum,
                };
                let add = TrackOp::Toggle {
                    at: 480,
                    width: 120,
                    row: Row::Drum,
                    reach: Reach::Cell,
                };
                sequencer_on(
                    &state,
                    "stinger-x32",
                    &[
                        SeqAction::Grid(GridAction::Track(Some(9))),
                        SeqAction::Grid(GridAction::Press {
                            focus,
                            edit: Some(Edit::track(9, add)),
                        }),
                    ],
                )
            }),
            ("sequencer-settings", {
                // The payout's shower unfolded: off the grid, its settings
                // in its row, the rows below it.
                use jodeldiplom::core::sequencer::grid::GridAction;
                use jodeldiplom::core::sequencer::SeqAction;
                let shower = SeqAction::Grid(GridAction::Track(Some(2)));
                sequencer_on(&state, "payout", &[shower])
            }),
            ("sequencer-seconds", {
                // The reels' pips (a track timed by seconds) unfolded: its
                // roll on its own seconds, the cursor on a pip, its foot
                // and its settings under it.
                use jodeldiplom::core::sequencer::grid::GridAction;
                use jodeldiplom::core::sequencer::SeqAction;
                use jodeldiplom::jingle::cursor::Focus;
                use jodeldiplom::jingle::edit::Row;
                let focus = Focus {
                    track: 1,
                    at: 130,
                    row: Row::Degree(9),
                };
                sequencer_on(
                    &state,
                    "lost-x32",
                    &[
                        SeqAction::Grid(GridAction::Track(Some(1))),
                        SeqAction::Grid(GridAction::Press { focus, edit: None }),
                    ],
                )
            }),
            ("sequencer-save-as", {
                // The tick asked to be saved as a jingle of its own.
                use jodeldiplom::core::header::Ask;
                use jodeldiplom::core::sequencer::SeqAction;
                sequencer_on(&state, "tick", &[SeqAction::Ask(Ask::SaveAs)])
            }),
            ("themes-swaps", {
                // Winter's swaps, its chime selected (its own swap).
                use jodeldiplom::core::themes_tab::{Row, Section, ThemesAction};
                let mut s = state.clone();
                s.side = Side::Themes;
                for a in [
                    ThemesAction::Theme("winter".into()),
                    ThemesAction::Section(Section::Swaps),
                    ThemesAction::Select(Row::Swap("Chime".into())),
                ] {
                    jodeldiplom::core::update(&mut s, Action::Themes(a));
                }
                s
            }),
            ("themes-mine", {
                // Winter with lines of the user's: a word's pop mapped (Set
                // back), the next one to a jingle there is none of (broken:
                // the default plays), selected.
                themes_mine(&state, Section::Events, "word-x2")
            }),
            ("themes-mine-swaps", {
                // Its swaps: the chime's built-in swap overridden (Set back),
                // a swap of the user's own over none (Delete), selected.
                themes_mine(&state, Section::Swaps, "Air")
            }),
            ("themes-swaps-add", {
                // A swap being added to Winter: the instruments the game
                // plays that it does not swap, listed over its swaps.
                use jodeldiplom::core::themes_tab::{Pick, ThemesAction};
                let mut s = state.clone();
                s.side = Side::Themes;
                for a in [
                    ThemesAction::Theme("winter".into()),
                    ThemesAction::Pick(Pick::From),
                ] {
                    jodeldiplom::core::update(&mut s, Action::Themes(a));
                }
                s
            }),
            ("shader", {
                // The Shader tab on the night drive, its halation selected.
                let mut s = state.clone();
                s.side = Side::Shader;
                s.shader.selected = Some("35mm-night-drive".into());
                s.shader.layer = 2;
                s
            }),
            ("synth-edited", {
                // A word's pop edited (a longer decay, more reverb) and not
                // saved yet, a chord held on the keyboard.
                use jodeldiplom::core::synth_tab::SynthAction;
                let mut s = state.clone();
                s.side = Side::Synth;
                jodeldiplom::core::update(&mut s, Action::Synth(SynthAction::Pick("Pop".into())));
                let pop = s.instruments.get("Pop").unwrap().plain_patch().unwrap();
                let knob = |key: &str| pop.find(key).unwrap().k;
                for a in [
                    SynthAction::Slide {
                        knob: knob("envelope decay"),
                        share: 0.4,
                    },
                    SynthAction::Slide {
                        knob: knob("sends reverb"),
                        share: 0.5,
                    },
                    SynthAction::SlideEnd,
                ] {
                    jodeldiplom::core::update(&mut s, Action::Synth(a));
                }
                for k in [0, 4, 7] {
                    jodeldiplom::core::update(&mut s, Action::Op(Op::SynthNote(k)));
                }
                s
            }),
            ("karaoke-tab", {
                let mut k = state.clone();
                k.side = Side::Karaoke;
                k.config.karaoke_voice = 44;
                k
            }),
            ("karaoke-mic", {
                // The microphone open, its name the value that opens the
                // microphones' list.
                let mut k = state.clone();
                k.side = Side::Karaoke;
                k.karaoke.mic = shot_mic();
                k
            }),
            ("karaoke-mic-list", {
                // The microphones' list open under it, the one in use
                // chosen.
                let mut k = state.clone();
                k.side = Side::Karaoke;
                k.karaoke.mic = shot_mic();
                k.karaoke.mic_list = Some(shot_mics(Side::Karaoke));
                k
            }),
            ("mixer-mic-list", {
                // The microphones' list open over the desk, under the MIC
                // strip's name.
                let mut d = state.clone();
                d.side = Side::Mixer;
                d.desk.selected = jodeldiplom::core::desk::Channel::Mic;
                common::fill_desk(&mut d, 96_000);
                d.karaoke.mic = shot_mic();
                d.karaoke.mic_list = Some(shot_mics(Side::Mixer));
                d
            }),
            ("karaoke-lane", {
                // The tab on a generated song with its stems in: the
                // voice's lane, its words timed, going by.
                let mut k = generated(theme);
                k.side = Side::Karaoke;
                sung_words(&mut k);
                k
            }),
            ("karaoke-game-off", {
                // The same with the game and the notes off, the singing
                // kept, the Delay row at hand.
                let mut k = generated(theme);
                k.side = Side::Karaoke;
                sung_words(&mut k);
                k.config.karaoke_game = false;
                k.config.karaoke_notes = false;
                k.config.karaoke_keep = true;
                k.karaoke.focus = jodeldiplom::core::sliders::Slider::Delay;
                k
            }),
            ("karaoke-sync", {
                // A sync under way: five clicks played, four answered.
                use jodeldiplom::core::sync::Session;
                let mut k = state.clone();
                k.side = Side::Karaoke;
                k.karaoke.mic.name = Some("USB Headset".into());
                let mut s = Session::new(("out".into(), "usb-headset".into()));
                s.played = 5;
                for (i, a) in s.answers.iter_mut().take(5).enumerate() {
                    *a = (i != 2).then_some(0.15);
                }
                k.karaoke.sync = Some(s);
                k
            }),
            ("karaoke-sync-done", {
                // A sync measured: the delay and the keys.
                use jodeldiplom::core::sync::{outcome, Session, CLICKS};
                let mut k = state.clone();
                k.side = Side::Karaoke;
                k.karaoke.mic.name = Some("USB Headset".into());
                let mut s = Session::new(("out".into(), "usb-headset".into()));
                s.played = CLICKS;
                s.answers = vec![Some(0.152); CLICKS];
                s.answers[6] = None;
                s.outcome = Some(outcome(&s.answers));
                k.karaoke.sync = Some(s);
                k
            }),
            ("karaoke", {
                // The mode, the song paused: Next shows.
                let mut k = state.clone();
                k.side = Side::Karaoke;
                k.screen = Screen::Karaoke;
                k.playing.state = jodel_playback::PlayState::Paused;
                k
            }),
            ("karaoke-entered", {
                // Into the mode from the tab, nothing playing: Next shows.
                let mut k = state.clone();
                k.side = Side::Karaoke;
                k.playing.state = jodel_playback::PlayState::Stopped;
                jodeldiplom::core::update(&mut k, Action::Op(Op::KaraokeEnter));
                k
            }),
            ("karaoke-count", {
                // Half-way through "2" of a count-in (heard at 0 s).
                let mut k = state.clone();
                k.side = Side::Karaoke;
                k.screen = Screen::Karaoke;
                k.karaoke.countdown =
                    k.playing
                        .track
                        .as_ref()
                        .map(|t| jodeldiplom::core::karaoke::Countdown {
                            index: t.index,
                            beat: 0.5,
                            on: 0.75,
                            title: 0.0,
                            started: false,
                        });
                k
            }),
            ("karaoke-loading", {
                // The song playing with the game on where stories are
                // made, its story not ready: the loading screen.
                let mut k = state.clone();
                k.side = Side::Karaoke;
                k.screen = Screen::Karaoke;
                k.preparing.push(jodeldiplom::core::Job::Story);
                k
            }),
            ("karaoke-controls", {
                // The song playing, the pointer come to the bottom: the
                // controls' bar faded in over the stage.
                let mut k = state.clone();
                k.side = Side::Karaoke;
                k.screen = Screen::Karaoke;
                k.config.karaoke_voice = 44;
                jodeldiplom::core::update(&mut k, Action::PointerMoved { from_bottom: 0.0 });
                let shown = k.now_ms + jodeldiplom::core::karaoke::controls::FADE_MS;
                jodeldiplom::core::update(&mut k, Action::Tick(shown));
                k
            }),
        ]
        .into_iter()
        .chain(edit_shots(theme))
        .collect()
    };
    let mut shots = Shots {
        gui: Gui::headless(app),
        headless,
        id: window::Id::unique(),
        out,
    };
    // Which renderer draws is known to the lanes and the stage once a frame
    // was drawn:
    // the first shot paints what the GPU does not draw.
    shots.headless.frame(&shots.gui, Size::new(1280.0, 800.0));
    // What the player still had to tell (its queue, its track) taken in
    // now, not over the first shot's state.
    let _ = shots.gui.update(Message::Frame(Instant::now()));
    for (name, s) in screens.iter().filter(|(name, _)| wanted(name)) {
        for (suffix, size, scale) in SIZES {
            shots.shot(&format!("{name}{suffix}"), s, size, scale);
        }
        if smallest {
            for (suffix, scale) in [("-smallest", 1.0), ("-smallest-hidpi", 2.0)] {
                shots.shot(&format!("{name}{suffix}"), s, SMALLEST, scale);
            }
        }
    }
    if wanted("main-narrow") {
        shots.cells_shot("main-narrow", &screens[0].1, (64, 22));
        let long = retagged(&screens[0].1, LONG, Some(LONG_DEVICE));
        shots.cells_shot("main-narrow-long", &long, (64, 22));
    }
    // The Transition tab in a narrow window, set up, at both scales.
    if let Some((_, tab)) = screens
        .iter()
        .find(|(name, _)| *name == "transition-set-up")
    {
        if wanted("transition-narrow") {
            let size = Size::new(800.0, 560.0);
            shots.shot("transition-narrow", tab, size, 1.0);
            shots.shot("transition-narrow-hidpi", tab, size, 2.0);
        }
    }
    // The Karaoke tab in a window half as wide, its lyrics ready.
    if let Some((_, lane)) = screens.iter().find(|(name, _)| *name == "karaoke-lane") {
        if wanted("karaoke-narrow") {
            shots.shot("karaoke-narrow", lane, Size::new(640.0, 800.0), 1.0);
            shots.shot("karaoke-narrow-hidpi", lane, Size::new(756.0, 982.0), 2.0);
        }
    }
    // The Mixer tab in the narrowest usual window, 80 columns, and in a
    // window 800 wide.
    if let Some((_, mixer)) = screens.iter().find(|(name, _)| *name == "mixer") {
        if wanted("mixer-80") {
            shots.cells_shot("mixer-80", mixer, (80, 24));
        }
        if wanted("mixer-800") {
            shots.shot("mixer-800", mixer, Size::new(800.0, 600.0), 1.0);
        }
    }
    // The Sequencer's third track unfolded giving way to the fourth: a
    // moment in, the one folding and the other unfolding.
    if let Some((_, open)) = screens
        .iter()
        .find(|(name, _)| *name == "sequencer-unfolded")
    {
        if wanted("sequencer-between") {
            use jodeldiplom::core::sequencer::grid::GridAction;
            use jodeldiplom::core::sequencer::SeqAction;
            let mut next = open.clone();
            let fourth = SeqAction::Grid(GridAction::Track(Some(3)));
            jodeldiplom::core::update(&mut next, Action::Sequencer(fourth));
            for (suffix, size, scale) in SIZES {
                shots.shot_between(
                    &format!("sequencer-between{suffix}"),
                    (open, &next),
                    Duration::from_millis(90),
                    (size, scale),
                );
            }
        }
    }
    if wanted("story") {
        story_shots(&mut shots, &state, &wanted);
    }
    // Last, as the cover stays gone: the main screen without art, the
    // CJK tags.
    if wanted("main-noart") {
        shots.gui.set_art(None);
        let cjk = retagged(&screens[0].1, CJK, None);
        for (suffix, size, scale) in SIZES {
            shots.shot(&format!("main-noart{suffix}"), &cjk, size, scale);
        }
    }
    // The Shader tab without a story or a cover: the built-in picture.
    if let Some((_, shader)) = screens.iter().find(|(name, _)| *name == "shader") {
        if wanted("shader-noart") {
            shots.gui.set_art(None);
            shots.shot("shader-noart", shader, SIZES[0].1, SIZES[0].2);
        }
    }
    // The player stops with the window's state.
    drop(shots);
}

/// The Story tab on the real song whose folder in a data folder
/// `JODEL_STORY_SONG` names (only read; none named: no shots), as the queue's
/// song: the picture of its third scene (`gui-story`), its depth
/// (`gui-story-depth`); SHARP's Gaussians at the game's widest turn right
/// (`gui-story-sharp-widest`), turned, tipped and moved in by hand
/// (`gui-story-sharp-orbit`), there with the holes shown
/// (`gui-story-sharp-holes`); each maker's at the picture's camera, the
/// whole picture (`gui-story-sharp`, `gui-story-infinisplat`) and moved in
/// by 0.3 (`gui-story-sharp-in`, ...); and in a window of 1920 × 1080, the
/// picture (`gui-story-wide`) and SHARP's (`gui-story-wide-sharp`).
fn story_shots(shots: &mut Shots, state: &State, wanted: &dyn Fn(&str) -> bool) {
    use jodeldiplom::core::story_tab::{Orbit, View, WIDEST};
    use jodeldiplom::work::scenes::splats::Maker;
    let Some(folder) = std::env::var_os("JODEL_STORY_SONG").map(PathBuf::from) else {
        return;
    };
    let story = jodeldiplom::work::story::inspect::inspect(&folder).expect("the story read");
    let mut s = state.clone();
    s.side = Side::Story;
    let song = jodeldiplom::core::story_tab::song(&s)
        .expect("a song queued")
        .to_path_buf();
    s.story_tab.asked = Some((song.clone(), jodeldiplom::core::story_tab::Along::default()));
    s.story_tab.read = Some((song, Ok(Arc::new(story))));
    s.story_tab.scene = 2;
    let at = |view: View, camera: Orbit, holes: bool| {
        let mut s = s.clone();
        s.story_tab.view = view;
        s.story_tab.camera = camera;
        s.story_tab.holes = holes;
        s
    };
    let (size, scale) = (SIZES[0].1, SIZES[0].2);
    let rest = Orbit::default();
    let widest = Orbit {
        yaw: WIDEST,
        ..rest
    };
    let orbit = Orbit {
        yaw: 12.0,
        pitch: 6.0,
        pan: [0.03, 0.0],
        dolly: 0.25,
    };
    for (name, shown) in [
        ("story", at(View::Picture, rest, false)),
        ("story-depth", at(View::Depth, rest, false)),
    ] {
        if wanted(name) {
            shots.shot_story(name, &shown, size, scale);
        }
    }
    let sharp = View::Gaussians(Maker::Sharp);
    for (name, shown) in [
        ("story-sharp-widest", at(sharp, widest, false)),
        ("story-sharp-orbit", at(sharp, orbit, false)),
        ("story-sharp-holes", at(sharp, orbit, true)),
    ] {
        if wanted(name) {
            shots.shot_story(name, &shown, size, scale);
        }
    }
    // Each maker's Gaussians at rest (the whole picture) and moved in.
    let moved_in = Orbit { dolly: 0.3, ..rest };
    for maker in Maker::ALL {
        let short = format!("{maker:?}").to_lowercase();
        for (name, camera) in [
            (format!("story-{short}"), rest),
            (format!("story-{short}-in"), moved_in),
        ] {
            if wanted(&name) {
                shots.shot_story(
                    &name,
                    &at(View::Gaussians(maker), camera, false),
                    size,
                    scale,
                );
            }
        }
    }
    // A wide window: the words across their panel, the views whole.
    let wide = Size::new(1920.0, 1080.0);
    for (name, view) in [("story-wide", View::Picture), ("story-wide-sharp", sharp)] {
        if wanted(name) {
            shots.shot_story(name, &at(view, rest, false), wide, 1.0);
        }
    }
}

/// The Sequencer tab on the jingle `name`, then `then` done.
fn sequencer_on(
    state: &State,
    name: &str,
    then: &[jodeldiplom::core::sequencer::SeqAction],
) -> State {
    use jodeldiplom::core::sequencer::SeqAction;
    let mut s = state.clone();
    s.side = Side::Sequencer;
    let pick = SeqAction::Jingle(name.to_owned());
    for a in std::iter::once(&pick).chain(then) {
        jodeldiplom::core::update(&mut s, Action::Sequencer(a.clone()));
    }
    s
}

/// The Themes tab on Winter, `section` shown, its row `key` selected, over
/// a data folder of its own whose user's lines map a word's pop (and the
/// next one to a jingle there is none of), override the chime's swap and
/// swap the air for the bell: read as the player reads it.
fn themes_mine(state: &State, section: Section, key: &str) -> State {
    use jodeldiplom::core::themes_tab::{Row, ThemesAction};
    use jodeldiplom::store::dirs::Data;
    use jodeldiplom::store::library::Reloaded;
    use jodeldiplom::themes::{events, swaps};
    let scratch = jodel_testkit::TempDir::new("shots-themes-mine");
    let data = Data::in_parent(&scratch);
    let themes = data.themes();
    let lines = [
        events::set(&themes, "winter", "word", Some("rung-x32")),
        events::set(&themes, "winter", "word-x2", Some("no-such-jingle")),
        swaps::set(&themes, "winter", "Chime", Some("Bell")),
        swaps::set(&themes, "winter", "Air", Some("Bell")),
    ];
    for line in lines {
        line.expect("a user's line written");
    }
    let mut s = state.clone();
    s.side = Side::Themes;
    let read = Box::new(Reloaded::read(&data));
    jodeldiplom::core::update(&mut s, Action::LibraryChanged(read));
    let select = match section {
        Section::Events => ThemesAction::Select(Row::Event(key.to_owned())),
        Section::Swaps => ThemesAction::Select(Row::Swap(key.to_owned())),
    };
    for a in [
        ThemesAction::Theme("winter".into()),
        ThemesAction::Section(section),
        select,
    ] {
        jodeldiplom::core::update(&mut s, Action::Themes(a));
    }
    s
}
