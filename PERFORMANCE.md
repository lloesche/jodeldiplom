# Performance: what the player computes, and when

The aim: everything expensive about a track happens once, when it is got
ready in the queue. After that, playing it, on stems or not, in any tab,
costs about what playing audio costs. The work that cannot be done ahead
is a transition's tempo warp, the key shift and the mixing of a few
streams.

## What is done once, and what is kept cheap

- **Stems kept on disk** (`jodel_playback::stem_file`,
  `player/src/store/stems.rs`): background preparation separates every
  track on the GPU and writes its stems in a compact file (16 bits with a
  scale per block and channel, lossless prediction and Rice coding;
  silence is nearly free), 26–28 MB a minute, read back about 155 times
  faster than they play, at most −90 dBFS from separating again. At
  runtime the engine only reads kept `StemFile`s (live separation does not
  exist; a prepare-before-play gate in `player/src/core/play_gate.rs`
  holds playback until preparation finishes, while browser preview is
  ungated); the lyrics timing reads the voice from it. The folder is kept
  under a size (oldest first).
- **The spectrum only where it shows**, 30 times a second at most, its
  buffers kept.
- **Buffers trimmed in steps** of a quarter of what they keep (a second
  at least), never every block.
- **Frames paced by the frame clock only:** an engine event marks the
  window as needing a frame, it never forces one.
- **The heard position never steps back** within a track unless playback
  moved (a seek, a jump, a new track).
- The lanes (Transition, Karaoke tabs) are painted once in tiles and
  scrolled on the GPU (`gui::lanes`); Karaoke mode is one shader widget
  of its own (`gui::stage_view`); the other screens are iced's widgets,
  laid out by iced.

## The stems as parts of the output
Measured on the development machine (Windows, an RTX 5080), release
builds.

**Resampling the parts.** Four stereo stems, 8 channels, from the
separator's 44.1 kHz to the output's rate with the track's own filter
(224 taps a phase, 160 dB stopband), in the engine's pieces of 4096
frames (`cargo test --release -p jodel-playback --test main --
lane_resampling --nocapture`):

| Output | Frames made a second | Real time | One core |
|---|---|---|---|
| 48 kHz | 3.5 M | 73× | 1.4 % |
| 96 kHz | 4.0 M | 42× | 2.4 % |
| 192 kHz | 3.8 M | 20× | 5.1 % |
| 384 kHz | 3.2 M | 8.4× | 12 % |

Kept as it is: the cost follows the output's rate and the taps, and the
taps follow the narrow band from 20 kHz to 22.05 kHz, not the
attenuation (a filter of 120 dB instead would save under a third). The same
filter as main's is what keeps the resampling from adding anything: stems
that add up to the track (the tests' separator) add up to main within a
few 24-bit steps; an eighth of a core at 384 kHz is not worth losing that.
A real separator's stems add up to the song only roughly (about −30 dB off
it, measured on real songs), and the stems are played as separated.

**Reading the parts along a time map** (a head read along one): the
same 8 channels, read along the map at the separator's 44.1 kHz before the resampling above, whatever the output's rate
(a measurement: `cargo test --release -p jodel-playback --lib
eight_channels -- --ignored --nocapture`): varispeed 1.6 M frames a
second, 37× real time (2.7 % of a core); stretched (a phase vocoder a
channel) 1.0 M, 23× (4.3 %). Main is their sum, so nothing else is read
or resampled while a head follows a map. Without stems only the
other instruments' pair is read along it (the whole mix), a quarter of
that.

**The key shift** (`Command::Key`, in the same pass): the drums' pair
read along the map as above, the other 6 channels stretched by the
pitch ratio (a phase vocoder a channel at speed 1/r) and read r times
faster through the map's reader, at 44.1 kHz (a measurement: `cargo test
--release -p jodel-playback --lib six_channels -- --ignored
--nocapture`): −6 semitones 18× real time (5.6 % of a core), +2 14×
(7.0 %), +6 12× (8.6 %: the stretchers make r times as many frames as
they take). The parts' resampling to the output's rate comes on top,
unchanged, so a shifted head at 192 kHz is at most 8.6 % + 5.1 %, some
14 % of a core (about 21 % at 384 kHz). Without stems only the
whole mix's pair is shifted, a third of the stretch.

**A transition's two heads.** Through a mix two stem runs go at once,
one a head. The next track's (B's) starts about 4 s before the window,
from its first frame, and is read along its map as above; the playing
track's (A's) goes on as its parts are made anyway, read along its glide
only when the plan glides (else resampled as any parts, no warp). So a
mix costs at most two reads along a map and two resamplings of 8
channels: at 192 kHz about 2 × (2.7 % + 5.1 %), some 16 % of a core,
and about 32 % at 384 kHz, for the window and B's settling after it.
Both heads read from kept stems, so neither head touches the GPU during
playback. The desk's own share (two lane inputs, their automation curves
evaluated per frame, the sum and the look-ahead limiter) is small beside
the resampling, and its mixer thread allocates nothing for the curves.

**Memory.** A stem run keeps its stems as 8 × f32 at 44.1 kHz, 1.41 MB a
second: about 4–6 MB with no jump window (2 s behind what it hands on,
trimmed a second at a time, and what it took ahead), 70–79 MB with the
player's jump window (24 s each way). The parts made at the output's rate
(about 1.1–1.5 s of 8 × i32): 1.7–2.3 MB at 48 kHz, 14–18 MB at 384 kHz.
A mixer input's lane ring (half a second of main, the four parts and the
control word): 1.1 MB at 48 kHz, 8.4 MB at 384 kHz. Half a second of main
is kept on every output of lanes, so a key change can start again from
what the output gives back (`engine/jump.rs` `window_frames`).

**The first touch.** Stems asked for while none are made start on the
frame heard; once they are made a little past the write head, the output
gives back what it has not played and the engine writes it again with
them (`engine/lanes/catch_up.rs`). Kept stems are there 11–17 ms after
they are asked for (`playback/tests/suite/lanes_catch_up.rs`).
Every frame the output still gives back once the parts are made is
written again with them, so a change landing after that is heard on its
frame. While a jump's crossfade is held, a route switch or a transition
is under way or a jump waits, nothing is written again.

## Karaoke mode on the GPU

### The stage's pipelines

The stage draws its shapes with a pipeline a group of them
(`gui::stage::gpu::Group`), each pipeline's shader carrying only its own
group's code, as Apple's GPUs run a shader at the pace its dearest code
sets, for every pixel: split so, the stage pass on an M-series Mac went
from 4.0 / 5.7 / 10.9 ms a frame (normal, Diva, the diploma) to 0.28 /
0.34 / 1.85 ms. The effects library (`gui::fx`) adds a group for each
effect's shapes and each lyric treatment, each with only that effect's
code (and the helpers the effects share, `fx_heat` and the rest, once in
it).

- **Made as the window opens:** the groups the tiers' rows use
  (`Group::used`), the baked sheet's and the felt and clay's
  (`Group::Made`); another effect's the first time it draws. Made the
  first time one draws, the slam's pipelines once cost a frame of 112 ms;
  made as the window opens, none. On the RTX 5080 the window's device and
  all its pipelines take about 105–115 ms with the driver's cache warm
  (about 0.6 s for the stage's when the driver first compiles them);
  `frame_cost` prints it.
- **Screen passes** (`fx`) are strips round the edges or the lane, a step
  of the window's pass of their own, nothing where none shows: the edges
  on fire add 0.05–0.09 ms at 3024 × 1964 on the RTX 5080, the marquee
  on fire 0.14–0.23 ms. The music is a uniform the shaders already read,
  so moving with the beat costs next to nothing.
- **One fire:** the edges on fire and the lane's fire draw the same
  helper (`fx_fire`, `fx_fire_light`), its noise taken at most four
  times a pixel.
- **Themes** cost nothing of their own but what they hold: how a theme
  dresses the effects is one small uniform; a theme's shader over the
  backdrop (spotlights, snow, petals, Summer's sun) is drawn in the
  backdrop's own pass, no pass of its own; Halloween's fog is a screen
  pass in four strips. Each measured within the budgets on the RTX 5080.
- **Looks** (`gui::backdrop::song_look`, `docs/looks.md`) draw the whole
  window once a pass, after the backdrop: a stack may cost 8 (a
  whole-window pass reading the picture once costs 1) in at most six
  passes; over it, its dearest pass not kept goes. Their pipelines are
  made as a look first draws. The strength a theme look is drawn at
  (`jodel_looks::guard::strength`) is precomputed in background
  preparation (`player/src/work/look_strengths.rs`, kept in
  `look-strengths.txt`), so Karaoke playback only loads and draws;
  interactive edits on the Shader tab measure on a background thread,
  never the window's.
- **Framed waiting cover** (`gui::backdrop::gpu` `FramedPass`): the
  blurred, shaded backdrop, drop shadow and sharp rounded cover shown
  while waiting are composited on the GPU in one pass from the raw cover
  texture (zero CPU Gaussian blur or resize jank).
- **Story scenes** (`gui::backdrop::scenes`) are one full-screen pass
  into the backdrop's texture at the scene's share of the window, sent
  over ahead of their cut a texture a frame, so no frame sends a whole
  one.
- **The sheet, baked** (`gui::stage::gpu::bake`): the diploma's sheet
  does not change once it has unrolled, so once the same three frames in
  a row it is drawn into a texture of the window's size, in four strips
  one a frame, and read from there (`Shape::Baked`, `Group::Baked`).
  Drawn every frame it cost the M4 Max 2.25 ms; what to do with the
  texture each frame is decided apart from the GPU (`bake::Planner`),
  tested over frame sequences.

### The particles' pipeline

The bursts are one pipeline for every look (`gui::particles::LOOKS`): a
burst's quads are small and few, their step 0.07–0.13 ms a frame at the
Diva peak and with every effect, and a quad's look is the same over its
pixels (one branch taken by the whole quad). A flight
(`fx::flight::Flights`) is drawn by the same pipeline in two places of
the window's one pass, from the one buffer of bursts: its figures behind
the stage in the `flights` step, those in front with the other bursts.

### The frame budgets

On the owner's M4 Max (Metal, 3024 × 1964 at scale 2, 2026-11-28) every
scene was within the budget: the median 2.2 ms a frame normal, 3.1 at
Diva, 3.2 with every effect at once, 2.5 for the diploma. Most of a frame
there is the passes' floor, 0.13–0.25 ms each even where a step draws
almost nothing (Apple's GPUs load and store the target a pass). The
RTX 5080 takes 1.3–3.4 ms at worst over the singing scenes.

A machine's own hitches (another program drawing, the system) show in
every step of a frame at once. So `frame_cost` times the diploma's
reveal twice and takes each step of each frame at the lesser of the two
runs' (`Judge::MinOfTwo`): a hitch at the same moment both times stays,
the machine's own goes.
**What keeps the stage fast (the rules for its GPU code).** Held by
tests that need no GPU (`gui::stage::gpu::groups`, `gui::particles`):

- One pipeline a group: the stage's shader picks what it draws by its
  group's constant alone (`GROUP ==`), never by what a shape carries
  (`each_pipeline_carries_only_its_own_effect_and_picks_by_its_group`).
- An effect's code only in its own pipeline (its shapes', its lyric
  treatment's), the shared helpers only where an effect's code is, and an
  effect's look only read (`looks[FX_<IDENT>]`), never chosen among.
- A screen pass draws only strips (round the edges, round the lane), none
  over another, never the whole screen
  (`the_screen_passes_draw_only_strips`).
- The bursts' fragment shader picks a drawing by the quad's look alone,
  one branch a line of `LOOKS`
  (`the_particles_pick_a_drawing_by_its_look_alone`); a look that costs
  much more than the others gets a pipeline of its own.
- Before a new effect lands, `frame_cost --budget` on the Mac: every
  scene's worst frame under 4 ms of GPU in all at 3024 × 1964 at density 2
  (the plan's target, the Diva peak at × 32 included), no step's worst
  over 2.5 ms; the diploma's worst frame of the two runs' lesser times
  (above). It exits with 1 and names what went over, and prints each
  scene's worst frame, what was on screen then, and how many frames went
  over:

  ```text
  P=$(ls "$HOME/Library/Application Support/Jodeldiplom Data/songs/"*/*/*/scenes/*.png | head -1)
  cargo +1.100.0 run --release -p jodeldiplom --example frame_cost -- "$P" --budget 4 --step-budget 2.5
  ```

  (any story scene's picture from the player's data folder, or any
  picture: the story every scene is over is made of it; its scenes
  are the normal one, the lyrics set in the middle (no lane), a tier's
  each at its rung, every effect at once and the diploma: the RTX 5080
  takes 1.3–3.4 ms at worst over the singing ones, the diploma 1.6–3.1
  ms, each frame the lesser of its two runs).

## Background work beside the window

The GPU has one queue for everything (`jodel_gpu::pace`):

- Background work keeps a piece's worth on the GPU (two submissions of
  half a piece, the next made while the last runs); waiting for each
  before making the next left the GPU idle.
- Only a missed refresh (a tick a whole interval late) with background
  work on the GPU counts; two in a second starve the window. A miss
  behind one submission more than twice its piece is told but not
  counted: no pace splits it.
- Starved, the pieces shrink first (5 ms to 1.5 ms), then the share,
  never under half but in the game (a tenth there); five seconds on, a
  step a second comes back.
- The window caps what moves by itself by what shows (`gui::paint::cap`):
  the game at the refresh always; the Shader tab at 60; everything else
  at 30 while background work runs. Input and a press holding the pointer
  are drawn at the refresh always.
- Karaoke mode takes the card (`work::stages`): no GPU job runs, not even
  for the song sung (what it needs was prepared before), and every model
  not at work is let go. Their single dispatches (up to 51–61 ms on the M4 Max)
  would hold a 120 Hz window up whatever the pace does. Loading them
  again after the mode costs 2–4 s each from the file cache.

## The menus

The menus draw their felt and clay on the GPU (`gui::widgets::plate`): a
primitive a widget, every primitive of a frame gathered into one buffer
of instances, one instanced draw of one pipeline each; the shapes and the
light are maths. They redraw only while something moves.
`examples/plates_cost.rs` on the RTX 5080: a dense main screen 0.178 /
0.183 ms (median / worst) at 3024 × 1964. `examples/view_cost.rs`
(1512 × 982 at scale 2, building and laying out the view, median / worst
ms): Main 0.35 / 0.58, the queue 0.38 / 1.12, the settings 0.10 / 0.28,
the Karaoke tab 0.12 / 0.31, the help 0.13 / 0.32.
