# The window

How the player's window is built: an iced application around the pure
core, its screens made of iced's widgets in the native look
([look.md](look.md)), and Karaoke mode drawn by a GPU stage of our own.
The window began as a terminal's cells rasterised into pixels; the screens
moved to iced one at a time, and the cells are gone.

## iced, pinned

The window is iced's development version, pinned to one commit
(`98bd48f`, iced 0.15.0-dev) because it is on the same `wgpu` (30) as
`jodel-gpu`: the player has one GPU stack, the window's frames and the
networks on one device and one queue. An upgrade of iced is an upgrade of
`wgpu` for every compute kernel too, so it is done on purpose, in a window
of its own. `iced_test` is taken from the same commit, for the headless
tests and examples.

Its features: the `wgpu` renderer without `wgpu`'s own backends (ours pick
them: Vulkan on Windows and Linux, Metal on the Mac, the backends the
models run on too), `canvas`, images without codecs (ours decode),
`advanced` for our own widgets; no CPU renderer: the player needs a GPU
with at least 8 GB of video memory (the menus' felt and clay, the lanes,
Karaoke mode and the preparation models run there) and says so and does
not start without one (`gui::check_gpu`). `iced_wgpu` is taken at the
same commit too, to hand iced's GPU renderer the menus' plates.

## The pieces

| Module | What it is |
|---|---|
| `gui::window` | the application: `Gui` (its state), `Message`, `update`, `view`, `subscription`; the phases (setup, running, leaving) |
| `gui::screens` | what shows, screen by screen, as iced elements |
| `gui::look`, `gui::widgets` | the look's tokens and the shared widgets every screen is built from |
| `gui::keys`, `gui::pointer` | the keyboard as the core's keys; what a press holds (a grab) and the wheel |
| `gui::pacer`, `gui::paint`, `gui::wake` | when the frames come and what each draws; the player's threads waking the window |
| `gui::mixer` | the Mixer tab: the strips laid out in points, the faders and meters as canvases |
| `gui::lanes` | the Transition and Karaoke tabs' lanes, painted in tiles and scrolled on the GPU |
| `gui::stage`, `gui::stage::gpu`, `gui::stage::shapes`, `gui::fx`, `gui::backdrop`, `gui::bloom`, `gui::particles`, `gui::present` | Karaoke mode on the GPU |
| `gui::cover` | macOS: Karaoke mode covering the screen ("On macOS", below) |

## Messages

The core is the logic; the window turns what happens into its actions.

- **Keys** go through `gui::keys::pressed` into the core's `Key`, and
  `core::keymap::action` says what they do in the state now. The clock
  goes in first (`Action::Tick`): what a key means can depend on the time.
- **Widgets** send the core's actions themselves (`Message::Act`), or a
  command and its shifted form (`Message::OpShifted`: Enter Karaoke Mode,
  shift for where the song is).
- **A press that holds the pointer** is a grab (`Message::Grab`,
  `gui::pointer::Grab`): the seek bar, a queue row, a Transition block's
  lanes or its view, a slider. While it is held the window listens to
  every move, anywhere, and the grab turns each into the core's actions
  (a share across a track, a point in a lane); the release lands it.
  Every button's release comes to the window, whichever widget it was
  over, so nothing stays held.
- **The wheel** goes through one accumulator (`gui::pointer::Wheel`), so a
  touchpad's pixels add up to whole steps: three rows a step for the
  lists, a step a notch for a slider or a zoom (`Message::Steps`), a fader
  on the Mixer tab (`Message::DeskWheel`).
- **The player's threads** (the engine, the workers, setup) call
  `Wake::notify`; the window takes one `Message::Wake` a burst and pumps
  the app.
- **The window's own events:** opened, resized, rescaled, closing, and
  unfocused (Ctrl or the demo key let go of in another window is never
  heard, so it is let go of here).

## The core keeps no geometry

The core knows nothing of points or cells. The window measures and
reports the facts of its size that change what a key does, as a
`core::Fit` (`Action::Fit`, sent when it changes): how many rows a page
of the list or the help is, how wide the Mixer's desk is (which strips
show, so the arrow keys go round the same ones), how many letters fit a
Transition lane (the fit-lyrics zoom; a letter is as wide as the main
font's M, `gui::lanes::Metrics::at`), how near the bottom the pointer
brings Karaoke mode's controls up, whether a spectrum shows. The rules
read the numbers.

## When the frames come

One decision a tick (`gui::paint::Paint::plan`): how often the ticks come
and what is drawn now.

- **At the display's refresh** while input comes or a press holds the
  pointer (always: short bursts), and while something moves smoothly by
  itself (a lane following the playhead, a pan gliding, Karaoke mode);
  that last, while background GPU work runs (`jodel_gpu::pace::working`),
  only in the game (Karaoke mode, the Transition tab while music plays, a
  lane following the playhead). The tick comes from inside each redraw
  (`gui::pacer`: a widget round everything that sends it before the redraw
  is drawn and asks for the next), so the frame shown is the one ticked
  for it. iced's own frame subscription hands the redraw on after it,
  which on a 60 Hz display missed every other refresh. Two ticks are at
  least 4 ms apart: redraws that do not wait for the display (a window
  going in or out of fullscreen) came thousands a second.
- **At most the cap of what shows** (`gui::paint::cap`, one table): the
  Shader tab at 60 a second, and what moves by itself outside the game at
  30 while background GPU work runs. Only the game needs every refresh;
  the GPU time the rest would take goes to the work.
- **30 a second** while only the spectrum and the clock move.
- **Four a second at rest** (`REST`), whatever else: the engine's and the
  workers' news taken in, what is due done.
- **Nothing** while the window is covered: when the refresh's ticks stop
  coming, the window draws nothing until they come again.

Background GPU work keeps one piece's worth on the GPU at most while
something moves, and gives way more (smaller pieces, then rests) while
the ticks miss refreshes, the window starved of the GPU
(`jodel_gpu::pace::tick`). In Karaoke mode it does not run at all: the
mode takes the card (`work::stages`).

## What shows

`gui::screens::view` builds the window's content from the state on every
message:

- **The setup screen** from the first frame of every start, while setup
  chooses the graphics card, finds (or gets) the player's files and starts
  the player in the background (`cli::start_setup`); the player shows once
  it has started. The graphics card is chosen once the window has opened:
  set up at the same time, the window's own waited for it.
- **Whole screens** in iced's widgets: Now Playing, Settings and Help (the
  last two over the bottom bar), with the command palette over them.
- **The main screen:** the list pane with its tabs (Browser, Queue,
  Transition, Karaoke, Mixer, Synth, Sequencer, Themes, Shader, Story),
  the right column (the cover, the track's links, the signal path) or the
  summary under the list, the bottom bar (transport, seek bar, spectrum),
  the Karaoke tab's sync panel, and the command palette over all of it. They
  sit in one `stack!` in a fixed order, each slot an element or nothing,
  so each widget keeps its place in iced's tree (the tabs' pill slides
  from one tab to the next).
- **Karaoke mode:** the whole window, drawn by the GPU (below).

Each screen's content comes from a model in `view/` (what it says: rows,
labels, tones, hints from the keymap), and its view in `gui/screens/`
maps the model to widgets. Models are plain data, tested as text; views
are tested in iced's simulator.

### Text

iced's text for the whole application, in Nunito (`look::font`), the
player's other built-in fonts loaded beside it (Sarasa Fixed J for
Japanese, Chinese and Korean, Noto Emoji). The words along the lanes and
Karaoke mode's text are drawn by our own glyph rasteriser
(`gui::big_text`, ab_glyph) into the lanes' tiles (in Atkinson
Hyperlegible Next) or the stage's atlas (in Karaoke mode's own faces:
Nunito, Fredoka, M PLUS Rounded 1c).

### Pictures

- **Covers:** iced images, each art scaled once to the pixels it shows at
  and cached by its id (`gui::widgets::cover`), corners rounded, a shade
  under text over them.
- **The spectrum:** a canvas from the model's plot (`gui::widgets::spectrum`).
- **Lanes:** each lane is painted in tiles once (`gui::lanes::tiles`), and
  a shader widget scrolls the tiles on the GPU (`gui::lanes::gpu`: one
  pipeline for every lane, a texture array a lane, only the new tiles
  sent each frame).

## Karaoke mode on the GPU

Karaoke mode is one surface drawn in iced's render pass, in
this order (`gui::present::Painter::PARTS`):

1. **ground:** the backdrop (`gui::backdrop`): the song's cover blurred,
   or with the game its story's scenes moving with the music, a
   triangle over the window reading it;
2. **stage:** the stage's shapes (`gui::stage`, `gui::stage::gpu`): the lane,
   the words as strings of dough, the singer's bead, the lyrics, the
   count-in, the score, the meter, the badge, Next, the result's
   diploma;
3. **bursts:** the particles (`gui::particles`);
4. **composite:** the light that blooms (`gui::bloom`), drawn apart at a
   texel a point and added in;
5. **fx:** the effects' screen passes (`gui::fx`), in strips;
6. **top:** the shapes over everything (the slam's big words).

The stage is instances of a few shapes, each a signed distance in the
fragment shader, or text from a glyph atlas. It is drawn by one pipeline
a group of shapes (`gui::stage::gpu::groups`), each compiled with only its
group's code: Apple's GPUs run a shader at the pace of its dearest code
for every pixel, so one shader for all of them made a plain pill as dear
as the diploma's paper. The paper, once it holds still, is baked into a
texture and read back. `PERFORMANCE.md` holds the rules and the budgets.

The controls' bar (the voice slider, the seek bar, the times, the keys)
comes up only with the pointer near the bottom and fades
(`core::karaoke::controls`). The pointer hides when it has been still a
while, as in a video player (`core::karaoke::pointer`). Karaoke mode makes
the window fullscreen; on macOS the window covers the screen itself
("On macOS", below).

## On macOS

What the window does on macOS that it does not do elsewhere, and why. Most
of it was found by trying things on a Mac and measuring, so each point
says what was seen, what was tried and what stayed.

### Karaoke mode covers the screen; it is not a fullscreen Space

**Seen.** In a fullscreen Space, Karaoke mode showed at 30 frames a second
on a 60 Hz display while the windowed tabs reached 60, with the GPU at
2 ms a frame. The words in the bubbles smeared to the eye.

**Tried.** A switch made Karaoke mode a frameless window the size of the
screen instead of a Space, to tell whether the Space was the cause. It
ran at the display's refresh.

**Kept.** `player/src/gui/cover.rs`: entering Karaoke mode the window
covers its screen as fullscreen was before Spaces.

- The title bar goes: the style loses `Titled`, `Resizable` and
  `Miniaturizable`.
- The window takes the screen's whole frame and cannot be moved.
- The menu bar and the Dock hide (the application's presentation
  options).
- Leaving, the style, the frame, the presentation options and the window's
  moving all come back as they were (kept in a thread-local while it
  covers the screen).

It runs as a task on iced's window (`iced::window::run`), on the main
thread, as AppKit needs. On Windows and Linux the window goes fullscreen
through iced (`window::Mode::Fullscreen`).

### The keyboard after the style changes

**Seen.** After entering or leaving Karaoke mode the keys went nowhere: a
window whose style mask changed is no longer the key window.

**Kept.** After each change the window is made key and ordered front
again, and its view made the first responder (`makeKeyAndOrderFront`,
`makeFirstResponder`).

### The frame tick, and the Metal layer that was not the cause

**Seen.** Karaoke mode ran at about 34 uneven frames a second on a 60 Hz
display, the words smeared.

**Tried, in turn:**

1. The Metal layer's drawables. iced configures its surface for the least
   latency; on Metal that looked like a layer of two drawables (one on
   screen, one being drawn), where a frame not through by the refresh
   waits a whole refresh more. Not waiting for the display at all ran at
   60 but tore. The window put three drawables back on every redraw,
   after iced had configured the surface.
2. The window's view, to find its layer under, was asked for once the
   window was known: its opening can come before the window listens, so
   the view had never been found. The trace then said what the layer
   had.
3. A translucent layer (composited, never shown directly by the display),
   behind a switch, to see whether showing frames directly was the cause.

The trace showed the layer had three drawables already. The layer code
went.

**The cause.** The tick: iced's frame subscription hands each redraw on
after it, so the tick for a frame lands after the frame, and on a 60 Hz
display missed every other refresh. Now a widget round everything the
window shows sends the tick from inside each redraw, before it is drawn
(`player/src/gui/pacer.rs`). The fullscreen half of the 30 frames was the
Space (above).

**Seen too.** Redraws that do not wait for the display came thousands a
second while the window went in or out of fullscreen. Two ticks are at
least 4 ms apart.

### The Dock icon

macOS has no window icons, and a bare executable (not in the app bundle,
whose `Info.plist` names the icon file) shows a generic one in the Dock.
The window sets the application's icon image (drawn by
`player/src/icon.rs` in Apple's style) on the main thread once the
window has opened. The app bundle (`player/macos/make-app.sh`) carries
`assets/jodeldiplom.icns`.

### Small things

- **Cmd+V pastes,** as Ctrl+V does elsewhere (`player/src/gui/keys.rs`).
- **The folder to start in:** Finder starts an app in `/`, so a player
  run from its bundle starts in `~/Music` (else the home folder) when no
  folder is given (`cli::default_folder`).
- **The microphone:** without `NSMicrophoneUsageDescription` in
  `Info.plist`, macOS never asks and the microphone gives only exact
  zeros. A microphone that gives nothing but zeros for a while is said on
  the Karaoke tab, with where to allow it.
- **The volume keys:** in shared mode the system's volume keys control the
  output device as usual, and the player also has its own master volume
  (`alt+up`, `alt+down`, a 1 dB step up to 0 dB).
- **The app is not notarised:** after the first attempt to open it, allow
  it under System Settings, Privacy & Security (Open Anyway).

### Beside the window: the GPU and the sound

Learnt on the same Macs, and kept in the code:

- **Apple's GPUs run a shader at the pace of its dearest code, for every
  pixel.** One stage shader for every shape cost about 4 ms a screen
  whatever was drawn (11 ms on the diploma, on an M4 Max, against 0.1 to
  0.3 ms on an RTX 5080). The stage is now a pipeline a group of shapes,
  each compiled with only its own code (`gui/stage/gpu/groups.rs`), with
  the same frames to the byte.
- **Metal writes timestamps only at a pass's start and end,** and Apple's
  GPUs start a pass that needs nothing before it early, beside what is
  still drawing. `frame_cost` marks each step with a pass of its own,
  clearing one pixel, once the GPU has done the step
  (`gui/present/stamps.rs`).
- **A sample on a seam can fall either side.** Apple's GPUs put the meter
  ring's sample on its level line and the sticker's at its middle, the
  other side from the Rust reference; the shader checks hold a point
  turned about another within the sine's rounding, and take no sample at
  the ring's centre, where the angle is undefined
  (`gui/shader_check.rs`).
- **Retina screens:** the light that blooms is drawn at a texel a point
  (half each way on a Retina screen) and the backdrop at the share of the
  window that still gives each of the scene's texels a pixel; at 3024 ×
  1964 a frame costs a third less GPU time.
- **The mixer's thread is real time.** As an ordinary thread it could be
  held up behind a busy window and the sound stuttered. While it does
  audio work it runs under Mach's time-constraint policy, as Core Audio's
  own threads do, which also keeps it on a performance core in Low Power
  Mode (`output/src/backend/priority.rs`).

## Checking a change to the window

- `cargo test -p jodeldiplom`: the core's rules, the models' text, the
  simulator's tests of the screens (`player/tests/suite/screens.rs`), and
  `player/tests/suite/interactions.rs`, which checks every test
  `INTERACTIONS.md` names exists.
- `examples/shots.rs`: the screens as the window draws them, headless,
  with a fixture track playing, each with its model's text. Look at them
  before and after; nothing lost, and the new one at least as clean.
- `examples/look_sheet.rs`: every token and widget on one sheet.
- `examples/view_cost.rs`: what building and laying out the view costs a
  frame (it is built again every tick at the refresh).
- `examples/frame_cost.rs`: Karaoke mode's GPU steps against the budget.
- The real window with `JODELDIPLOM_TRACE=FILE`: a line every 5 s on the
  frames (how many, how many late, the longest gap, how long drawing
  took).
- `--exit-after SECONDS --save-frame FILE.png` saves the window's last
  frame.
