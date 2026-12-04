# Performance: what the player computes, and when

The aim: everything expensive about a track happens once, when it is got
ready in the queue. After that, playing it, on stems or not, in any tab,
costs about what playing audio costs. The work that cannot be done ahead
is a transition's tempo warp and the mixing of a few streams.

## Where the work was (November 2026)

Measured on an M4 Max (a 6 s chunk of stems: 530 ms of GPU) and read from
the code:

| Work | When | Cost | Done once? |
|---|---|---|---|
| Stem separation | analysis, lyrics timing, and again for the parts made beside the file (from every seek, the next track's from its start), both tracks of a transition | ~9 % of the GPU per track playing, in 0.5 s bursts the window waits behind | no: nothing kept |
| Spectrum FFT | every frame, also where no spectrum is shown (Transition, Now Playing, Karaoke) | 0.5–8 ms a frame on the UI thread (131072 points at 384 kHz) | runs hidden |
| Engine output buffer trim | every 4096 output frames | a ~24 s buffer moved each time: GB/s at 384 kHz | no |
| Stems kept for jumps | once a second | ~70 MB moved a second per stems run | no |
| Frames | every engine event (10 a second) forces an extra, unpaced frame | uneven frame times | no |
| Heard position | extrapolated from when an event was handled | the Transition lanes step back when one is late | no |

## The plan

1. **Stems kept on disk** (`jodel_playback::stem_file`): the analysis
   already separates every track; it now also writes the stems, in a
   compact file (16 bits with a scale per block and channel, lossless
   prediction and Rice coding; silence is nearly free), in the cache. The
   engine's stems runs read the file (`StemStore`) and separate only a
   track that has none. The lyrics timing reads the voice from it. A track
   is ready in the queue once its stems file is there too. The folder is
   kept under a size (oldest first); `make clean-cache` empties it.
2. **The spectrum only where it shows**, its buffers kept, at most 30 a
   second.
3. **Buffers trimmed in steps of a second or more**, not every block.
4. **Frames paced by the frame clock only**: an engine event marks the
   window as needing a frame, it does not force one at once while frames
   are paced anyway.
5. **The heard position never steps back** within a track unless playback
   moved (a seek, a jump, a new track).

Kept as they are, cheap enough or needed live: the transition warp and
its gains, the output resampler and dither, the Transition tab's
per-frame transition preview.

## Status

All five steps are in (each with its tests):

1. Stems kept: `jodel_playback::stem_file`, `player/src/store/stems.rs`,
   the analysis writing them (`work::rhythm::listen_keeping`), the engine's runs
   reading them, the lyrics timing reading the voice. Two real songs on an
   RTX 5080 (`cargo run --release -p jodeldiplom --example stems_kept --
   FILE`): 26–28 MB a minute, read back about 155 times faster than they
   play, at most −90 dBFS from separating again live (84–92 dB below each
   stem). Separating them took 4.5–7 s of GPU each; playing them now
   takes none.
2. The spectrum is analysed only where it shows, 30 times a second at
   most, its buffers kept.
3. The output buffer and the stems kept for jumps are trimmed in steps of
   a quarter of what they keep (a second at least) instead of every few
   blocks: at 384 kHz the output buffer moved ~74 MB every 43 ms before.
4. Engine events no longer force a frame while frames are paced.
5. The heard position holds rather than stepping back by less than
   0.25 s while the track plays.

Not done yet, smaller: the Transition tab's transition preview is rebuilt
each frame. (The lanes no longer go through the pixmap: every lane is
painted once in tiles and scrolled from them, below.)

## The lanes as a widget (the iced port's P2, November 2026)

Every lane (the Transition tab's waveforms, overviews and bar numbers, the
Karaoke tab's voice lane) is painted in tiles of 512 columns, each once,
and shown by the window's own widget over the cells the old canvas leaves
blank (`gui::lanes`): on the GPU one pipeline for all of them, a primitive
a lane, each lane's tiles in a texture array of its own (let go of when
the lanes go), the shader the same for every pixel (two columns read,
mixed by the share of one, the playhead and the card's rounded corners
by arithmetic, no branch on what a lane shows); without a GPU each lane an
image made from its kept tiles, on whole columns, made again only when
it moved or a tile in it was painted, the playhead a quad over it. A
frame where only the lanes move (one follows the playhead) draws nothing
of the canvas. Before, only the playing track's block went into the GPU's
layer; the other lanes (the next track's, the overviews, a view held)
were painted into the pixmap and sent over with it.

Measured on the RTX 5080 machine, shared with other agents' builds
(release; `examples/frames.rs` at 3024 × 1890 at scale 2, ms a frame,
widgets + pictures + lanes + the copy of what changed):

| Screen | before, GPU | after, GPU | before, no GPU | after, no GPU |
|---|---|---|---|---|
| Transition, following | 1.31–1.46 (pictures 0.10, layer 0.02, copy 1.04–1.17, 57 % of frames changing the pixmap) | 0.33–0.44 (lanes 0.13–0.16, 1 %) | 4.0–4.5 (pictures 2.1, copy 1.8–2.2) | 2.7–3.1 (lanes 2.5–2.8) |
| Transition, held | 2.05–2.09 | 0.22–0.35 | 2.06–2.38 | 0.24–0.33 |

`examples/view_cost.rs` (1512 × 982 at scale 2, headless wgpu, median /
worst ms): Transition 0.037 / 0.060 before, 0.038 / 0.106 after (13 lane
primitives); the Karaoke tab 0.038 / 0.186 before, 0.037 / 0.312 after;
Main and the Mixer unchanged within the machine's noise. `frame_cost`
(Karaoke mode, which shows no lanes; its pixmap pass lost the layer's
branch), at 3024 × 1964, the two builds run one after the other: the
pixmap step's median 0.12–0.14 ms before, 0.10–0.15 after; the GPU's
total median 1.12–1.75 ms before, 0.96–1.73 after (the diploma's 1.43 and
1.35, its worst 2.31 and 1.73); the one frame over the budget in both, the
normal scene's first frame timed (3.3 ms in its pixmap step), as before.

## Karaoke mode on one surface (the iced port's K2, November 2026)

Karaoke mode is the GPU's alone: its backdrop is the ground (a triangle
over the window reading it, `ground`, where the pixmap pass was), the
stage draws all the rest over it (the lyrics set in the middle without
the lane, the title and notes with it, the count-in, the score's
odometer, as text from its atlas), and of the pixmap only the controls'
bar shows, a strip of rows (a scissor), while it is laid out. The
processor no longer paints the lyrics, the count-in or the score into
the pixmap, nor sends them over: in Karaoke mode the pixmap changes only
where the controls' bar does. Two pipelines in the first step (the
ground, the pixmap's strip), each the same for every pixel; outside
Karaoke mode the pixmap pass is as it was.

`frame_cost` on the RTX 5080 (two runs after, one before, the machine
shared with other agents' builds and tests), median ms of the first step
(`pixmap` before, `ground` after) at 3024 × 1964: 0.10–0.22 before,
0.15–0.28 and 0.14–0.18 after (the other steps 1.2–2.0× slower in the
first run after: the machine's); at 3840 × 2160: 0.16–0.22 before,
0.16–0.28 and 0.15–0.19 after. The new `lyrics` scene (no lane, the
lyrics set in the middle): its stage step 0.12–0.25 ms, the processor's
stage 0.03–0.05 ms a frame; the processor's pixmap step (0.004–0.013 ms
a frame before, the picture painted only where it changed) is gone.
Every run, before and after, had single frames over the budgets in a
few scenes, each in another scene and step (in the run before, the Diva
peak at 11.8 ms, every step slower at once): the machine's, as the
diploma's spike below.

## The Transition tab native (the iced port's S8, November 2026)

The tab's headers, lane labels, footer and the places that take the
pointer are iced's widgets, laid out in points on the window's pixels;
the lanes go where that layout leaves room, and the old canvas draws
nothing of the tab. Measured as P2's, on the same machine, more loaded
this time (Main's view cost went from 0.25 to 0.39 ms between the runs,
nothing of it changed):

| `examples/frames.rs` (ms a frame) | before, GPU | after, GPU | before, no GPU | after, no GPU |
|---|---|---|---|---|
| Transition, following | 0.62 (widgets 0.36, lanes 0.22) | 0.52 (widgets 0.20, lanes 0.31) | 4.96 | 4.01 |
| Transition, held | 0.40 | 0.26 | 0.47 | 0.29 |

The lanes' share now holds the plots built for them (the canvas's
widgets held them before); no frame of the tab changes the pixmap any
more (1 % before). `examples/view_cost.rs`, Transition: 0.043 / 0.091 ms
(median / worst) before, 0.167 / 0.330 after (the tab's widgets, built
every frame), within the 1.0 / 2.0 budget.

## The Karaoke tab native (the iced port's S9, November 2026)

The tab's text, buttons, sliders, switches and the sync's panel are the
window's own widgets (`gui::screens::karaoke::tab`); the canvas draws only its
pictures' places there. `examples/view_cost.rs` (1512 × 982 at scale 2,
headless wgpu, median / worst ms, the RTX 5080 machine shared with other
agents' builds): the Karaoke tab 0.041 / 0.088 before, 0.098 / 0.234
after (some 40 widgets more a frame), within CK-C's 1.0 / 2.0; the other
screens unchanged within the machine's noise.


## Karaoke mode's own widgets (the iced port's K3, November 2026)

Karaoke mode no longer goes through the old canvas: its stage is a
shader widget of its own filling the window (`gui::stage_view`, the
painter of `gui/present.rs`: the ground, then the stage and what goes
over it), and its controls' bar is iced's widgets over it. The pixmap's
strip under the bar is gone with the bar's cells: the first step,
`ground`, is one full-screen pipeline reading the backdrop and nothing
else, and the pixmap pass (`gui/present/pixmap.rs`, outside the mode
only) no longer reads the backdrop under see-through words. Without a
GPU the mode is iced's text over the cover's blur (scaled up once a
cover and window size), no longer painted into the pixmap.

`frame_cost` on the RTX 5080 (the machine shared with other agents'
builds), median ms of the `ground` step at 3024 × 1964: 0.13–0.17 before,
0.09–0.17 after; at 3840 × 2160: 0.14–0.21 before, 0.12–0.16 after; the
GPU's total median 1.39–2.13 before, 0.93–1.84 after. Both runs had
single frames over the budgets in a few scenes, each in another scene
and step (5–14 ms in a second run after, every step slower at once): the
machine's. `view_cost` (1512 × 982 at scale 2, median / worst ms in all):
Karaoke mode 0.001 / 0.008 (one widget), its controls shown 0.021 /
0.151.

## Main laid out by iced (the iced port's S10, November 2026)

The main screen is laid out by iced from the measures in `gui::metrics`,
and the old canvas is no longer drawn (Karaoke mode has had its own
widget since K3): on every screen but Karaoke mode
a frame does only what the window's size does to the keys
(`metrics::fit`, pure arithmetic) and the lanes. `examples/frames.rs`
(3024 × 1890 at scale 2, ms a frame, the RTX 5080 machine shared with
other agents' builds) before: the main screen and Now playing 0.09–0.11
(the canvas's widgets), the Transition tab 0.26 following and 0.13 held
on the GPU, 2.97 and 0.19 without; after: the main screen and Now playing
0.00, the Transition tab 0.18 and 0.05 on the GPU, 2.59 and 0.06 without
(the lanes alone), the Karaoke tab's voice lane 0.18 (1.36 without a
GPU). `examples/view_cost.rs` (1512 × 982 at scale 2, median / worst):
Main 0.229 / 0.670 before, 0.219 / 0.547 after; the queue 0.270 / 0.718
and 0.249 / 0.599; the Mixer 0.156 / 0.396 and 0.155 / 0.387; Transition
0.155 / 0.277 and 0.092 / 0.203; the Karaoke tab 0.103 / 0.428 and
0.093 / 0.333; all within CK-C's 1.0 / 2.0 but single worst frames of
"Main, 50 entries" (3.9 before, 3.2 after: the machine's).

## The old canvas deleted (the iced port's F, November 2026)

The old canvas (the cells, their rasteriser, their widget and its pixmap
pass) is gone with ratatui: nothing drew it any more. A whole frame
measured the lanes' letters by its cells; it measures the main font's M
now (`gui::lanes::Metrics::at`, 0.4 µs). Each measured twice in turn,
before and after, on the RTX 5080 machine shared with other agents'
builds; the second run, the quieter: `examples/view_cost.rs` (1512 × 982
at scale 2, median / worst ms in all) Main 0.239 / 2.386 before, 0.238 /
4.341 after (one frame: the first run's worst was 4.671 before); the
queue 0.272 / 0.805 and 0.278 / 0.708; the Mixer 0.162 / 0.582 and
0.170 / 0.591; Transition 0.096 / 0.262 and 0.100 / 0.262; the Karaoke
tab 0.101 / 0.530 and 0.118 / 0.498; Karaoke mode with its controls
0.021 / 0.043 and 0.020 / 0.160. `examples/frames.rs` (3024 × 1890 at
scale 2, ms a frame) the Transition tab 0.17 before, 0.22 after (0.33
both in the first run), held 0.05 and 0.07, the Karaoke tab 0.15 and
0.18; without a GPU 2.50 and 2.45, 0.07 and 0.06, 1.48 and 1.53: the
same within the machine's noise.

## The stems as parts of the output (November 2026)

Measured on the development machine (Windows, an RTX 5080), release
builds.

**Resampling the parts.** Four stereo stems, 8 channels, from the
separator's 44.1 kHz to the output's rate with the track's own filter
(224 taps a phase, 160 dB stopband), in the engine's pieces of 4096
frames (`cargo test --release -p jodel-playback --test resample --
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

**Reading the parts along a time map** (a head read along one, mixer
step 3): the same 8 channels, read along the map at the separator's
44.1 kHz before the resampling above, whatever the output's rate
(a measurement: `cargo test --release -p jodel-playback --lib
eight_channels -- --ignored --nocapture`): varispeed 1.6 M frames a
second, 37× real time (2.7 % of a core); stretched (a phase vocoder a
channel) 1.0 M, 23× (4.3 %). Main is their sum, so nothing else is read
or resampled while a head follows a map. Without a separator only the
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
14 % of a core (about 21 % at 384 kHz). Without a separator only the
whole mix's pair is shifted, a third of the stretch.

**A transition's two heads.** Through a mix two stem runs go at once,
one a head. The next track's (B's) starts about 4 s before the window,
from its first frame, and is read along its map as above; the playing
track's (A's) goes on as its parts are made anyway, read along its glide
only when the plan glides (else resampled as any parts, no warp). So a
mix costs at most two reads along a map and two resamplings of 8
channels: at 192 kHz about 2 × (2.7 % + 5.1 %), some 16 % of a core,
and about 32 % at 384 kHz, for the window and B's settling after it.
From kept stems neither head touches the GPU; otherwise both are
separated at once, B's first chunk before its window (a 6 s chunk is
about 0.12 s of the RTX 5080). On a device, B's stems not separated in
time give way to its whole mix (a quarter of the read), and the desk
drops B's frames that come late rather than wait; A is never held up.
The desk's own share (two lane inputs, their automation curves
evaluated per frame, the sum and the look-ahead limiter) is small beside
the resampling, and its mixer thread allocates nothing for the curves.

**Memory.** A stem run keeps its stems as 8 × f32 at 44.1 kHz,
1.41 MB a second:

- no jump window: 2 s behind what it hands on (what the output may give
  back, the parts made ahead and a second), trimmed a second at a time,
  and what it took ahead: about 4–6 MB, and up to four pieces queued from
  its thread (4 s kept, 5.6 MB; 19 s separated, 27 MB);
- the player's jump window (24 s each way): 25.5 s behind, trimmed a
  quarter at a time (so up to 32 s), and 24 s ahead: 70–79 MB a run
  (the plan's estimate of 58 MB left out the trim's step and the margin
  behind).

The parts made at the output's rate (8 × i32 a frame, what the output may
give back and half a second ahead, about 1.1–1.5 s): 1.7–2.3 MB at
48 kHz, 7–9 MB at 192 kHz, 14–18 MB at 384 kHz. The lane ring of a
mixer's input (half a second of main, the four parts and the control
word, 11 × 4 bytes a stereo frame): 1.1 MB at 48 kHz, 2.1 MB at 96 kHz,
4.2 MB at 192 kHz, 8.4 MB at 384 kHz. Main kept for the frames written
again (below) without a jump window: half a second more of the track's
output, 1.5–1.9 MB at 384 kHz (a jump window keeps it already). It is
kept on every device's output of lanes, with stems or not and on a time
map too, so a key change can start again from what the output gives back
(`engine/jump.rs` `window_frames`): the same half second of main, at most
1.9 MB at 384 kHz stereo (4 bytes a sample), 0.2 MB at 48 kHz.

**The first touch.** Stems asked for while none are made start on the
frame heard; once they are made a little past the write head, the output
gives back what it has not played and the engine writes it again with
them (`engine/lanes/catch_up.rs`). Kept stems are there 11–17 ms after
they are asked for (the test build, whose engine is optimized:
`playback/tests/lanes_catch_up.rs`); separated ones once the first 6 s
chunk is: 0.2–0.5 s after the touch on the RTX 5080 at 48, 192 and
384 kHz (a 6 s chunk takes about 0.12 s of GPU, the rest is decoding and
transforming that chunk on the processor). What is guaranteed: every
frame the output still gives back once the parts are made is written
again with them, so a change landing after that is heard on its frame
(from the cache, 0.1 s ahead is enough on this machine; a small loaded
one may need a few tens of milliseconds more), one landing before it from
the first frame given back. Before, the touch was heard only after the
ring (0.5 s) and the parts made ahead (0.5 s) more. While a jump's
crossfade is held, a route switch or a transition is under way or a jump
waits, nothing is written again, and the touch lands as before.

**Karaoke mode's stage on the GPU.** The stage draws its shapes with a
pipeline a group of them (`gui::stage::gpu::Group`), each pipeline's
shader carrying only its own group's code, as Apple's GPUs run a shader
at the pace its dearest code sets, for every pixel: split so, the stage
pass on an M-series Mac went from 4.0 / 5.7 / 10.9 ms a frame (normal,
Diva, the diploma) to 0.28 / 0.34 / 1.85 ms. The effects library
(`gui::fx`) adds a group for each effect's shapes and each lyric
treatment, each with only that effect's code (and the helpers the
effects share, `fx_heat` and the rest, once in it). The window makes the
pipelines of the groups the tiers' rows use as it opens (`Group::used`:
15 of the 16, the stage's own 6, the baked sheet's and the felt and
clay's (`Group::Made`: the multiplier's disc and name, the score's and
the count-in's patches, Next; the menus' material worked out three times a pixel
for the normal, kept out of the plain shapes' pipeline) among them, the

shapes of the rainbow, the lane's glow, its flames, the edges on fire,
the bulbs and the word slam, the fog a theme holds, and the treatments
of the rainbow and the lyrics on fire; and the one baking the sheet,
below), another effect's
the first time it draws (only the lyrics frosted, which no row lists);
the light (what blooms) only the groups light can be (the plain shapes,
the lane's glow, its flames and the slammed word): 4. Made the first
time one draws, the slam's pipelines cost a frame of 112 ms (60 ms in
its text's step, 49 in the light's) the first time a word was slammed,
before the rows listed it; made as the window opens, none. The window
opens that much later: `frame_cost` made the device and the window's
pipelines in 1.42 s with the rows wired (two runs) and 1.13 s with only
the first four effects listed (one run, the same session, the same
machine, neither near the 105–115 ms below). On the RTX 5080 (Vulkan,
the driver's cache warm)
the stage's pipelines take about 50 ms (35 ms for the 6 before the
library, 70 ms for all 13), the light's 16 ms, the bursts' 4 ms, the
window's device and all its pipelines about 105–115 ms (110 ms before
the library); the first time the driver compiles the shaders, about
0.6 s for the stage's. `frame_cost` prints the time the device and the
window's pipelines take. Each frame the effects cost the processor a few
slices walked (well under a millisecond); the effects' screen passes are
a step of the window's pass of their own (`fx`), nothing where none
shows: drawn at 3024 × 1964 the edges on fire add 0.04–0.08 ms, the
marquee bulbs 0.05 ms, the lyric treatments and the coins next to
nothing (`examples/fx_frames.rs`). Moving with the beat costs them next
to nothing more: the music is a uniform the shaders already read, and
the fire's strips grow with its flare (the processor works the swell out
from the same music). The word slam is one quad over the lane (9 taps of
the atlas a pixel for its letters and outline, 1 inside a letter), in
the `top` step, and a copy of it in the light, which blooms into its
glow; its dust is a burst; it draws nothing while it shows under 2 %.
The screen's shake is two numbers in the window's uniform the stage and
the bursts share (the backdrop and the controls' bar under the stage never
shake, nor the screen passes that keep still). Every registered effect at full
strength at once over the Diva peak (`frame_cost`'s `all` scene) costs
the RTX 5080 1.8 ms a frame (worst 2.3 ms; the Diva peak alone 1.5 ms,
worst 2.8 ms; the `fx` step 0.21 ms, worst 0.43 ms). With the rows
listing the effects (each tier's scene reaching its rung in its timed
second, so what the rung fires is in it), the medians and worsts at
3024 × 1964 (one run, the machine otherwise idle) were: Good 0.95 /
1.28 ms, Great 1.40 / 2.44, Awesome 1.51 / 2.59, Amazing 1.66 / 2.64,
Diva 1.59 / 3.01, `all` 1.50 / 2.01; no step's worst over 1.3 ms (the
`fx` step's median 0.13 ms at Awesome, 0.18 at Amazing, 0.19 at Diva).
The bursts are one
pipeline for every look (`gui::particles::LOOKS`): a burst's quads are
small and few, their step 0.07–0.13 ms a frame at the Diva peak and with
every effect, and a quad's look is the same over its pixels (one branch
taken by the whole quad).

**One fire.** The edges on fire and the lane's flames (which set the
marquee's bulbs on fire where both show) draw the same fire, a helper
the effects share (`fx_fire`, `fx_fire_light`, with `fx_heat` and the
rest, once in each effect's pipeline): its noise taken at most four
times a pixel, three octaves and a sway, from up to four edges at the
screen's corners (the edges on fire), once along the lane. On the
RTX 5080 (`fx_frames`, 3024 × 1964, the machine shared with another
agent's GPU work, so the medians moved between runs) the edges on fire
add 0.05–0.09 ms to the `fx` step, 0.11–0.17 ms surging on the beat
(their strips grow with the surge), the marquee on fire (the lane's glow
and flames, the bulbs and the edges on fire at once) 0.14–0.23 ms; with
the rows listing them (`frame_cost`, two runs) the `fx` step's median
was 0.18–0.23 ms at Awesome, 0.20–0.28 at Amazing, 0.22–0.34 at Diva
and 0.29–0.30 with every effect, at 3024 × 1964 and 3840 × 2160, its
worst under 1 ms; at 3024 × 1964 no frame went over 4 ms (the build
before, in the same session, had four scenes' worst over it). The
frames over 4 ms at 3840 × 2160 (one to three a scene, Great's among
them, which draws no fire) are single frames in one run and not the
other, in steps that draw no fire as often as in those that do (Great's
bloom 5.6 ms in one run, 0.8 in the other; the light 6.7 and 0.9 with
every effect): the machine's, as the diploma's spike above.

On the owner's M4 Max (Metal, 3024 × 1964 at scale 2, `frame_cost`,
2026-11-28) every scene is within the budget: the median 2.2 ms a frame
normal, 2.3–2.9 at Good to Amazing, 3.1 at Diva, 3.2 with every effect
at once, 2.5 for the diploma; the worst 3.1–3.8 in the tiers' scenes,
3.9 in the diploma's and 4.05 with every effect at once (one frame). Most
of a frame is the passes' floor, 0.13–0.25 ms each even where a step
draws almost nothing (Apple's GPUs load and store the target a pass);
the effects add tenths (the `fx` step 0.18 normal, 0.43 at Diva, 0.55
with every effect).

**Themes.** A theme (`theme.rs`) costs the GPU nothing of its own but
what it holds, its shader over the backdrop and its grade. How it
dresses the effects is one small uniform the shaders read anyway
(`theme`: the fire's colours, the bulbs' and what a bulb is; the
pumpkins and the green fire are the same pipelines, the ghosts, the
disco balls and the candy the same bursts); the backdrop's grade is a
few operations a pixel in the backdrop's own shader, nothing at all in
the classic theme (its amount 0). A theme's shader over the backdrop
(`gui::backdrop::theme_shader`, Classic's spotlights) is drawn in the
backdrop's own pass, after the ground or the scene: no pass of its own,
its pixels the backdrop's (half the window's each way over the plain
ground, as many as a scene's picture needs over a story); with it the
backdrop is drawn every frame the song moves, the plain ground's
stretch too. A flight (`fx::flight::Flights`) is drawn by the particles'
pipeline in two places of the window's one pass, from the one buffer of
bursts: its figures behind the stage in the `flights` step (between the
ground and the stage; nothing drawn where no flight shows), those in
front with the other bursts in the `bursts` step, each record a mask of
the figures it shows (a shift and a test a quad in the vertex shader);
its glitter, eight small sparkles at most, into the light that blooms.
Its figures' light is added onto the frame tone mapped as the bloom's
is (`onto_frame`, an `exp` a pixel), the angels and ghosts with a glow
of their own in place of the bloom (their quads 2.0–2.2 times their
size each way for it). Classic's disco balls are two bursts of it:
their bodies (three balls, their mirrors and seams, three wires and the
spots they cast: 32 quads) and their light (each ball's glints and nine
thin rays, a long quad each, turned: 30 quads), drawn bodies first. On
the RTX 5080 (`fx_frames`, 3024 × 1964) a disco flight adds
0.01–0.04 ms to the `flights` step, over a dark and a bright scene.
`frame_cost` draws each step as a pass of its own, so its `flights`
step is a pass's floor, 0.10–0.15 ms with nothing in it (the normal
scene; in the window it is a draw in the one pass, nothing drawn). Three
runs of main's build and three after, one after the other in turn over
the dark scene (3024 × 1964, the machine shared with other agents'
builds), medians in ms: the Diva scene's frame 2.03 / 3.17 / 2.38
against 2.23 / 2.58 / 2.62, its `flights` step 0.15–0.17, its `bursts`
step 0.14–0.22 against 0.14–0.18, every other step within the runs'
spread; the `all` scene 2.48–3.15 against 2.19–3.16. What a flight adds
in the timings is the `flights` pass's floor, its drawing within the
machine's noise. No step's median over 0.52 ms in any of the six. The
Mac's numbers are to be measured. The fog
Halloween holds is a
screen pass in four strips along the edges (0.36 of the screen at
3024 × 1964 with no music, deeper as it breathes), two octaves of noise
and a lattice cell for its eyes a pixel, nothing past its reach. On the
RTX 5080 (`frame_cost`, 3024 × 1964, classic then Halloween one after the
other, the machine shared with other agents' builds) the `fx` step's
median went from 0.085 to 0.115 ms in the normal scene (the fog alone)
and stayed within the machine's noise at the tiers (Diva 0.294 classic,
0.280 Halloween); the GPU total's medians were 1.0–3.5 ms in both. Both
runs had single frames over the budgets, in steps that draw no fog
(the lyrics scene's bursts and composite, a tier's bloom), as often in
classic as in Halloween: the machine's. Winter's snow
(`gui::backdrop::snow`) is its shader over the backdrop: three layers of
flakes, each pixel one cell a layer (a hash says whether a flake is in
it, a few more where one is), and the frost within a quarter of the
height of a corner (three value noises a pixel there, nothing past its
reach). Its Christmas lights are a shape of the bulbs' own pass (one
branch on the theme's uniform picks the shape: only its code runs), its ornaments the coins' bursts in a dress (a look picked
once a quad in the vertex shader, two more looks), its frosted line
the frost's lyric treatment in the fire's place, its holly and snow a
few dozen discs and segments on the diploma. On the RTX 5080
(`frame_cost --theme winter`, 3024 × 1964, over a bright scene and a dark
one, the machine shared with other agents' builds) the `backdrop` step's
median was 0.16–0.33 ms, the GPU total's 1.0–3.0 ms over the singing
scenes and 1.4–2.4 ms over the diploma, no step's median over 0.51 ms
(two pairs of runs, the machine busier in the second);
single frames went over the budgets in both runs in scenes and steps
that change nothing between them (the bright run's normal scene once,
38.7 ms in its `backdrop` step, the dark run's 1.4 ms at worst), the
machine's. The Mac's numbers are to be measured.
Spring's petals (`gui::backdrop::petals`) are its shader over the
backdrop: five layers of cells moving with the breeze (three of petals,
two of pollen), each pixel one cell a layer (a hash says whether a petal
or a mote is in it, a few more and an ellipse where one is), their glows
held inside their cells. Its butterflies are one burst of the flights'
(four quads of wings, solid, the rest pollen), its eggs and blossoms the
coins' bursts in a dress, its buds a shape of the bulbs' own pass, its
flowers on the diploma a few hundred discs and segments. On the RTX 5080
(`frame_cost --theme spring`, 3024 × 1964, over a bright scene and a
dark one, the GPU lock held; Classic timed right after in the same
state) the `backdrop` step's median was 0.14–0.27 ms (Classic's
0.16–0.21), the `flights` step's 0.08–0.14, the GPU total's 1.0–2.5 ms
over the singing scenes and 1.5–1.7 ms over the diploma (Classic's
1.3–1.8 and 1.6), no step's median over 0.28 ms; a single frame over the
budget in each run (the bright run's Diva scene once, 6.8 ms in its
`composite` step, a step Spring draws nothing new in; the dark run's
`all` scene once, 4.7 ms in all), the machine's. The Mac's numbers are
to be measured. Summer's shader over
the backdrop (`gui::backdrop::summer`) is a wash, one value noise a
pixel for the heat, the sun's halo and rays and three lens ghosts; its
neon rings and the tube along the row a shape of the bulbs' pass (its
row hook), its seashells and starfish a dress of the coins, its beach
balls a flight of two bursts (their bodies, three balls; their light,
three glows from the balls' surface and fifteen sparkles), its sun and
palm leaves some two hundred plain discs, pills and segments on the
diploma. On the RTX 5080
(`frame_cost --theme summer`, 3024 × 1964, over a bright scene and a
dark one, the machine shared with other agents' builds) the `backdrop`
step's median was 0.15–0.23 ms, the `flights` step's 0.08–0.18 ms, the
GPU total's 1.0–3.1 ms over the singing scenes (Diva 1.8 dark, 3.1
bright) and 1.5 ms over the diploma, no step's median over 0.41 ms; four
single frames of the bright run went over 4 ms in all (at most 4.7 ms,
no step over 2.5 ms), none of the dark run's: the machine's. The Mac's
numbers are to be measured.

**Looks.** A look (`gui::backdrop::song_look`, `docs/looks.md`: a theme's,
or the Shader tab's; a song has none of its own) is not a screen pass:
after the backdrop, each of its passes draws the whole window once (a
pipeline a pass, made the first time it draws), each reading what the
one before drew, in half floats; the stage is drawn over the last. With
no look (Classic and Halloween, so Karaoke mode as it is) nothing more is
drawn. A stack may cost 8 (a whole-window pass reading the picture once
costs 1) in at most six passes; over it, its dearest pass not kept goes.
`frame_cost --look heaviest` times the four presets that cost the most
over the normal scene's singing: on the RTX 5080 at 3024 × 1964 (the
machine shared with other agents' builds) the `look` step's median was
0.65–0.85 ms, its worst 1.09–1.22 ms; the GPU's total median 1.89–2.05
ms, its worst 2.92–3.62 ms; within the budgets (4 ms a frame, 2.5 ms a
step). The look's passes' pipelines are made as it first draws (a new
look's first frame), not as the window opens: 88 of them would add to
every start. An M-series Mac's GPU is slower at whole-window passes:
the budget there is to be measured (`frame_cost --look heaviest
--budget 4 --step-budget 2.5`) before a look is given to a theme.

**Story scenes.** With the game on, the backdrop is the song's story: a
scene (`gui::backdrop::scenes`) is one full-screen pass of its own
pipeline into the backdrop's texture, drawn at its share of the window
(a 1344 × 768 picture: half the window's sides at 3024 × 1964), a look
over it where there is one (a theme's); until the story is there, the plain gradient's small ground
stretched over it (one pass). A scene shows all through the song (the
first from its start, each on till the next), so the cover's card is
gone (November 2026); without the game the backdrop is the blurred
cover's small ground alone, stretched, as it always was. A warp reads the
shape once and the picture once; three layers read the shape six
times (three of them a blurred level), the plate three and the picture
twice. A scene is sent over ahead of its cut, a texture a frame (the
picture, the plate, the shape, each with its levels made on the GPU),
so no frame sends a whole one; only the scene the story starts on (the
story come while its song plays) is sent whole on its frame. Before the
cover went, `frame_cost`'s `story` scene (the normal one over three
scenes in three layers each, a cut in the second timed; now every
scene is over that story) on the RTX 5080 at 3024 × 1964 (the machine
shared with other agents' builds and GPU work): the backdrop step's
median 0.21 ms (the cover's 0.17 in the same run), its worst 1.6 ms, on
the cut's frame; the GPU's total median 1.4 ms, worst 3.1, no frame over
4 ms. With `--look heaviest` the story's backdrop step median was
0.18–0.32 ms, its worst 1.1–2.0 ms (a frame sending a texture), the
GPU's total median 2.1–3.3 ms; its frames over 4 ms fell where the
look's or every step spiked. Sending a scene whole in one frame, before
it went a texture a frame, put the backdrop step's worst at 2.0–2.5 ms.

The strength a look is drawn at (`jodel_looks::guard::strength`: the
look drawn on the processor over the song's picture made 48 × 27, at 64
moments, each strength tried, a look that feeds back drawn two seconds
before each moment) is found once a look, song and picture on a thread
of its own (`gui::backdrop::song_look`), never on the window's: over the
383 presets on this machine (release build, one core) it took 119 ms
on average, 2.3 s at most (a visualizer that feeds back). Only the
newest asked is found next (a look edited on the Shader tab asks each
frame), and a strength found is kept only for the look it was found
for; meanwhile the look draws at none (the picture as it is; for the
same look or an edit of it over the same picture, at the strength found
for it there), the strength drawn easing to the one found. A look whose
strength is found is kept across leaving the mode or the tab.

**The diploma's paper, baked.** `frame_cost` on the M4 Max (Metal,
3024 × 1964, two runs) had every scene within its budget but the
diploma: 1016 frames, the GPU's total median 4.0 ms, mean 4.0, worst
11.4–13.4; the stage step median 1.9, worst 5.8–7.8; the bursts' worst
2.1–3.3 and the composite's and the `fx` step's 1.0–1.4 (all at their
worst in the same frame). Kind by kind the sheet's paper was the dearest:
2.62 ms alone (one a frame, over 0.53 screens), where every other kind
took 0.52–0.8 ms alone, the floor of a pass timed apart. Yet the paper
does not change once it has unrolled: its shader has no clock, and what
moves on it (the stamps, the signature, the stars, the words) are shapes
of their own. So the stage pass bakes it (`gui::stage::gpu::bake`): once a
frame's paper has been the same three frames in a row (a window being
resized is not baked frame by frame), it is drawn into a texture of its
own (in four strips, below; its quad's pixels, half floats, premultiplied, linear where the
frame takes linear light), and from then on read from there, a texel a
pixel, by a shape of its own (`Shape::Baked`, its own pipeline,
`Group::Baked`) while it stays that paper; while it unrolls (0.55 s) it
is drawn as before. The sheet shaken as the seal is stamped down
(0.45 s) shakes by whole pixels (`seal::shake`), everything on it with
it, so the bake is read moved by whole pixels, each pixel as it was
drawn; a paper moved by part of a pixel is another paper. Baked again
where the sheet's size, its inks or anything else of it changes; a
paper larger than the window, never. The texture is the window's size
(47 MB at 3024 × 1964), made as a stage first shows (entering Karaoke
mode) and cleared at once, kept while a stage shows, let go when none
does, made again once a new window size has held three frames: making
it costs about 3 ms on the RTX 5080 (0.6 ms of it on the processor, the
rest the system making the memory the GPU's), which on the diploma's
first frame or its bake frame went over the 4 ms budget, so the reveal
pays only for drawing the paper into it. The pipelines are made as the
window opens. What to do with the texture and a frame's paper (make,
keep, let go; draw, bake, read) is decided apart from the GPU
(`bake::Planner`), tested over frame sequences. It looks the same:
against the same build drawing the paper each frame, every frame of
`result_frames` (six diplomas, 23 moments each at 1600 × 900, the shakes
among them) and `frame_cost`'s pictures at 3024 × 1964 then 1600 × 1000
(a resize) are at most 1 in 255 off, on at most 5 % of the pixels (the
half floats' rounding: a texture of full floats leaves some 70 pixels
so, at twice the memory). On the RTX 5080 (two runs each of the same
build drawing the paper each frame and baking it, the machine shared
with other GPU work, more in some runs than in others) the paper alone
went from 0.35–0.41 ms to 0.28–0.45 (the floor), the stage step from a
median of 0.26–0.27 ms to 0.20–0.24 (p99 0.30–0.36 to 0.26–0.36), and the
diploma's frames (each the lesser of its two runs) were 1.5–1.6 ms at
the median and 1.7–2.3 at the 99th percentile without it, 1.4–1.7 and
1.7–2.8 with it; the worst 1.9–4.1 ms without, 1.9–3.1 with, none at a
moment of the reveal of its own.

**The bake in strips.** Baked so, the M4 Max (`frame_cost --budget 4
--step-budget 2.5` at 3024 × 1964) drew the diploma's paper alone in
0.55 ms, its stage step at a median of 0.58 ms, its frames at a median of
2.54 ms and 3.43 at the 99th percentile, and no singing scene had a frame
over 4 ms. The one frame over the budget was the bake's own, in both runs
of the two: frame 35, 0.583 s into the reveal, its `uploads` step (where
the bake is drawn, in a submission of its own) 2.251 ms, 4.452 ms in all:
the whole sheet drawn into the texture at once. So it is baked in four
strips across it, top to bottom, one a frame (a scissor rect a strip, the
first clearing the texture): while it is baked, the strips in are read
from the bake and the rows below them drawn as they are (the paper's
shape, its quad starting under them), so each of those four frames draws
the paper about once, a quarter of it into the texture; it is read whole
once the last strip is in. Changed, moved (by whole pixels too) or the
window resized before then, it starts over, once it has held still again
(`bake::Planner`, its strips tested over frame sequences). On the RTX 5080
(the diploma's frames each the lesser of two runs; three runs baking at
once, two in strips, the machine shared) the bake frame's `uploads` step
was 0.21–0.26 ms against 0.07–0.08 on the frames round it; in strips it
is 0.15–0.16 ms on each of frames 35–38: a strip about 0.08 ms, a quarter
of the paper's drawing and about 0.05 ms any pass in a submission of its
own costs here, so on this GPU a strip costs half the bake, not a quarter.
The stage step on those frames goes 0.23, 0.21, 0.19, 0.18 ms as less of
the paper is drawn as it is (0.23–0.24 with all of it, 0.18 read), their
totals 1.43–1.48 ms against 1.55 for the bake frame before. It looks the
same: against the build baking at once, `result_frames` (six diplomas, 34
moments each at 1600 × 900: every frame from 0.55 to 0.70 s, the seal
stamped and the sheet shaken in each, and more) are the same but in the
three frames where part of the paper is still drawn as it is (0.58, 0.60,
0.62 s), those at most 1 in 255 off on 1–4 % of the pixels (the bake's
half floats rounded where the drawn rows are not); `frame_cost`'s pictures
at 3024 × 1964 then 1600 × 1000 (a resize) are the same.

**The diploma's sheet, felt since stage 2 of the felt plan.** The paper
gave way to a sheet of the menus' cream felt (`Group::Made`, the felt's
swatch read three times a pixel and its long shade), half the screen
like the paper. The bake is the same, keyed now on the felt whose hand
is `role::SHEET`. `frame_cost` on the RTX 5080 (3024 × 1964, the
lesser of two runs, the stage step's median / p99 / worst): the paper
baked 0.203 / 0.239 / 0.343 ms; the felt drawn every frame 0.341 /
0.373 / 0.449; the felt baked 0.206 / 0.325 / 0.337. Kind by kind the
felt alone took 0.413 ms drawn and 0.282 read from its bake (the paper
read: 0.270). Drawn, the felt costs the 5080 about what the paper did,
and the paper cost the M4 Max 2.25 ms, so it stays baked.
**The diploma's spike.** On the RTX 5080 the worst frame is another in
every run (frames 26, 53, 119, 190, 482, 509, 546, 761, 861, 921 and
924 of 1016 in eleven runs), most in the still end of the reveal where
nothing lands, every step of it slower at once (a frame or a few in a
row); nothing is made there (no pipeline, texture or buffer; the bake's
four strips, 0.58–0.63 s in). Each step's time is the GPU's between two timestamps
with a wait and a submission between them, so whatever holds up the GPU
or the process for a frame (another program drawing, the system) shows
in every step of that frame: with another process's tests on the GPU at
the same time, 229 frames went over 4 ms. The spike is the machine's,
not the diploma's. So `frame_cost` times the diploma's reveal twice and
takes each step of each frame at the lesser of the two runs'
(`Judge::MinOfTwo`): a hitch at the same moment both times (the
diploma's) stays, the machine's own, in one run, goes; that series is
judged by its worst frame, as the other scenes are. It says which frame
was the worst and what was on screen then (its time, the beats that had
just landed, how much it drew).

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
  P=$(ls "$HOME/Library/Application Support/Jodeldiplom Data/scenes/"*/scene-*.png | head -1)
  cargo +1.100.0 run --release -p jodeldiplom --example frame_cost -- "$P" --budget 4 --step-budget 2.5
  ```

  (any story scene's picture from the player's data folder, or any
  picture: the story every scene is over is made of it; its scenes
  are the normal one, the lyrics set in the middle (no lane), a tier's
  each at its rung, every effect at once and
  the diploma: the RTX 5080 takes 1.3–3.4 ms at worst over the singing
  ones, the diploma 1.6–3.1 ms, each frame the lesser of its two runs;
  before the ground (the iced port's K2) the normal scene's first frame timed went
  over, 4.0–4.7 ms, its pixmap step 3.1–3.3 ms, the whole pixmap sent
  over; the ground sends nothing).

## Background work beside the window (November 2026)

The owner's M4 Max trace, a story drawing while the Shader tab showed:
52 to 62 frames a second with none dropped, yet the pace counted 7 to 14
ticks "late" in every 5 s (a quarter of a frame), called the window
starved on four in a second, cut background work's share to 10 to 40 %
and rested 2.2 to 3.7 s of every 5 s; anything moving held it at 75 %
besides. A portrait took 50.4 s against about 30 s alone, and the fan
spun down. Now (`jodel_gpu::pace`):

- Moving alone costs no rests: background work keeps a piece's worth on
  the GPU (two submissions of half a piece, the next made while the last
  runs). Waiting for each before making the next, the first try, cost
  klein 5 to 39 % on the 5080 beside other agents' builds: each wake-up
  left the GPU idle.
- Only a missed refresh (a tick a whole interval late) with background
  work on the GPU then counts, two in a second starve the window; a miss
  behind one submission more than twice its piece (klein's first-use
  dispatches of 24 ms, an upload batch of 60 ms) is told but not counted:
  no pace splits it, and counting those rested klein 27 to 80 % longer
  on the 5080.
- Starved, the pieces shrink first (5 ms to 1.5 ms), then the share,
  never under half but in the game (Karaoke mode, the Transition tab
  while music plays, a lane following the playhead: a tenth there); five
  seconds on, a step a second comes back.
- The window caps what moves by itself by what shows, one table
  (`gui::paint::cap`): the game at the refresh always; the Shader tab at
  60; everything else at 30 while background work runs (the spectrum at 30
  always, as before). Input and a press holding the pointer are drawn at
  the refresh always: they come in short bursts. On the 5080 (143 Hz, 3840
  × 2160) the Shader tab's frame is 1.2 to 1.7 ms of GPU on average at its
  picture's size (`frame_cost --look heaviest --size 1920x1080 --density
  1.5`, worst frames 2.4 to 12 ms): uncapped about 215 ms of GPU a second,
  at 60 about 90, at 30 about 45: the cap gives the work 12 to 17 % of the
  GPU.
- Karaoke mode takes the card (`work::stages`): no background work runs
  for another song, nor the story's models even for the song sung (its
  story cannot show while it is sung), a job running stops at its next
  submission and is queued again, every model the song sung's light jobs
  (its stems, beats, hearing, timing) do not need is let go.

The frames probe on the 5080 (`frames MODELS --told --moving` against
the same probe told nothing, run in turn, the machine shared with other
agents' builds), klein's picture: 3.91 / 3.72 s, 4.86 / 5.49 s, 4.88 /
5.64 s (moving / flat out); Gemma's steps 121 tokens a second either way;
the frames' longest latency while klein drew 24 to 26 ms both ways (its
first-use dispatches). Before, the 5080 never starved (its few late
frames came one or two at a time), so its numbers there were flat out's
too.

On the M4 Max (the frames probe, the window at the player's rates):

| The window | klein's picture | Missed | Gemma's prompt (2,779 tokens), steps |
|---|---|---|---|
| nothing moving (60 a second) | 25.6 s | 0 | 6.3 s, 73 a second |
| moving outside the game (30 a second, the cap while background work runs) | 25.4 s | 0 | 7.9 s, 61 a second |
| the game (120 a second, strict) | 49.9 s | 278 (240 behind a dispatch far longer than its piece), the share down to 19 % | 123.5 s |

main before (8e8eb59), nothing moving: 24.9 s; the owner's
Shader tab on main, about 50 s a picture. So outside the game the work
runs flat out beside the window, none of its frames missed. In the game
klein's and Gemma's single dispatches (up to 51 to 61 ms on the M4 Max)
hold a 120 Hz window up whatever the pace does: so the story's models
never run while Karaoke mode holds the card, not even for the song sung,
and only the song's light jobs do there.
What going back costs after the mode, the models loaded again from the
file cache on the 5080: the text encoder 2.2 to 2.4 s, klein's drawer
2.4 to 2.6 s, Gemma 3.1 to 4.3 s, the depth model 0.3 to 0.9 s, the
cut-out 1.0 to 2.2 s.

## The menus' felt and clay (stage 2, November 2026)

The menus draw their felt and clay on the GPU (`gui::widgets::plate`): a
primitive a widget, every primitive of a frame gathered into one buffer
of instances as iced prepares them, one instanced draw of one pipeline
each, a texture read a pixel (two 1024² RG8 swatches, read at level 0 as
the research's prototype read them); the shapes and the light are maths.
The menus redraw only while something moves. `examples/plates_cost.rs`
on the RTX 5080 (Vulkan, the GPU's turn held) draws a dense main screen
at the look's sizes, each widget's plates made by the widgets' own
builders and handed over as the window hands them (`plate::primitive`):
the felt ground, two panels and two cards, the tabs' felt track with the
shown tab's stitched patch and a hovered tab, a selected row with its
felt bead and a hovered one, 12 chips and 6 buttons of clay (one
hovered, one pressed), 3 tracks with a thumb, the bottom bar (30 draws,
37 pieces). Median / worst GPU ms a frame: 0.178 / 0.183 at 3024 × 1964
at scale 2 (the full-window felt ground alone 0.036, the rest 0.144),
0.041 / 0.044 at 1280 × 800 at scale 1. Not measured on the Mac yet: the
prototype's estimate was 3 to 5 times the 5080's.
`examples/view_cost.rs` (1512 × 982 at scale 2, median / worst ms in all,
the machine shared with other agents' builds; the worst frames single
ones): Main 0.351 / 0.581, the queue 0.382 / 1.120, the settings 0.099 /
0.280, the Karaoke tab 0.119 / 0.314, the help 0.127 / 0.318, as before
stage 2 (Main 0.353, the queue 0.363, the settings 0.105, the Karaoke tab
0.121, the help 0.135): a plate is one primitive where stage 1's was up to
four quads, and the words pressed into it one widget drawing its text
three times.
