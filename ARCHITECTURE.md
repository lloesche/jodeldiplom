# Architecture

Jodeldiplom is a music player for folders of files that turns into a
karaoke game. Every song queued is got ready in the background: its beats
and bars found, its stems separated, its lyrics fetched and timed word by
word, its karaoke story planned and drawn. It then plays as it is, mixes
into the next song with the beats matched, or is sung: the microphone is
listened to (never played), the singer's pitch held against the original
singer's, and every reward drawn on the GPU and sounded by a synthesizer
of our own on the exact frame of its moment.

This file is the map: which crate holds what, how data moves, which
threads run and what they may not do, where state lives, how to add the
common things, and what the project's own words mean. The details are in
the module docs, which explain each part and its decisions; the rest of
the documentation:

- [README.md](README.md): what the player does, building, testing, the
  crates in one table, the licences.
- [player/README.md](player/README.md): the player as its user sees it:
  keys, screens, settings, folders.
- [player/INTERACTIONS.md](player/INTERACTIONS.md): every rule of how the
  controls interact, each named in the tests that hold it.
- [PERFORMANCE.md](PERFORMANCE.md): what is computed when, the GPU's rules
  and the frame budgets.
- [docs/window.md](docs/window.md): how the window is built, and what it
  does on macOS.
- [docs/look.md](docs/look.md): the native look.
- [docs/tiers-and-effects.md](docs/tiers-and-effects.md): the tiers, the
  rungs, the effects library, the music clock, the game's sounds and the
  themes.
- [docs/felt-plan.md](docs/felt-plan.md): Karaoke, the themes and the
  certificate in felt and clay: what was decided, and its stages.
- [docs/looks.md](docs/looks.md) and
  [docs/looks-catalogue.md](docs/looks-catalogue.md): the story's looks.
- [docs/themes.md](docs/themes.md) and [docs/jingles.md](docs/jingles.md):
  the karaoke themes and the game's jingles.
- [docs/song-pieces.md](docs/song-pieces.md): a song's pieces, what each
  is made from (generated from the registry).
- [docs/todo.md](docs/todo.md): the work agreed on for later.

## The crates

```text
jodeldiplom ─────► jodel-playback, jodel-gpu, jodel-looks, jodel-rhythm,
                   jodel-lyrics, jodel-output, jodel-synth, jodel-tensors,
                   jodel-dsp, durable
jodel-gpu ───────► jodel-rhythm, jodel-lyrics, jodel-tensors, jodel-dsp,
                   durable
jodel-looks ─────► jodel-rhythm
jodel-playback ──► jodel-output, jodel-rhythm, jodel-dsp, durable
jodel-output ────► jodel-synth, jodel-tensors, jodel-dsp, durable
jodel-lyrics ────► jodel-tensors, jodel-dsp, durable
jodel-rhythm ────► jodel-tensors, jodel-dsp
jodel-synth ─────► jodel-dsp
jodel-rhythm-tools ► jodel-rhythm, jodel-tensors, jodel-dsp, durable
jodel-tensors, jodel-dsp, durable: leaves
```

Each line is a crate and what it depends on. The synth, looks and tensors
use `durable` only in their tests and examples, and `jodel-testkit` (what
the tests share) is a dev-dependency only, of nine crates (`durable`,
`jodel-gpu`, `jodel-looks`, `jodel-lyrics`, `jodel-output`,
`jodel-playback`, `jodel-synth`, `jodel-tensors`, `jodeldiplom`; its
optional `gpu` feature depends on `jodel-gpu`, used by `jodel-looks` and
`jodeldiplom`); there are no runtime cycles.

| Crate | Folder | Holds | Depends on |
|---|---|---|---|
| `durable` | `durable/` | every file write: whole or not at all, made durable; journals and atomic folders | nothing |
| `jodel-tensors` | `tensors/` | the networks' numeric base: a `.safetensors` checkpoint's tensors as `f32`, a PyTorch checkpoint's and an ONNX model's (read without running anything in them), GGUF checkpoints, half floats, the JSON reader, what the CPU kernels share (`par_chunks`, `threads`, `fast!`) | nothing |
| `jodel-dsp` | `dsp/` | the signal tools: the FFTs (complex and real, `f32` or `f64`), the Hann window and the windowed sinc's parts, the Slaney mel scale, xorshift, FNV-1a, WAV files as bytes, the 24-bit `FULL_SCALE` and `PEAK` | nothing |
| `jodel-testkit` | `testkit/` | what the tests share: `real_time`/`heavy`, `fixture`, `TempDir`, the counting allocator, `needs` (a GPU, the player's models and songs: skipped or failed without), and (`gpu` feature) the shader compute runner (a dev-dependency only) | nothing (`jodel-gpu` with `gpu`) |
| `jodel-synth` | `synth/` | the real-time synthesizer: ten engines, a voice host, chorus, delay, hall and dynamics; nothing allocates after construction | `jodel-dsp` |
| `jodel-rhythm` | `rhythm/` | the music analysis: the beat grid voted on by several trackers, the meter and bars, the key (KeyNet), a voice's pitch (YIN live; FCPE in `f16`, 21.7 MB, for whole songs in preparation), the stem STFT/chunking `Splitter` and built-in weights (Beat This! and stem inference run on `jodel-gpu`), waveforms, loudness | `jodel-tensors`, `jodel-dsp` |
| `jodel-looks` | `looks/` | Karaoke mode's looks (a theme's, the Shader tab's): shader passes as data (each its WGSL and its maths on the processor), the presets, their catalogue, the music's curves that move them, the guards (ranges, flashes, the lyric band, the budget) | `jodel-rhythm` |
| `jodel-rhythm-tools` | `rhythm/tools/` | the tools that make the built-in weights from the authors' checkpoints (`convert`), and pack and measure the pitch network's | `jodel-rhythm`, `jodel-tensors`, `jodel-dsp`, `durable` |
| `jodel-lyrics` | `lyrics/` | lyrics as data, LRC in and out, speech-model and recogniser tokenisation/packing/calibration (inference runs on `jodel-gpu`), forced alignment, whether a text fits a recording | `durable`, `jodel-tensors`, `jodel-dsp` |
| `jodel-gpu` | `gpu/` | every neural network on the GPU through `wgpu`: stems, beats, speech, the recogniser, moods (CLAP2-S), the story scenes' depth and 3D Gaussians (SHARP, InfiniSplat), the story's language and picture models; the GPU shared with the window in short submissions (`dev-tools` feature gates offline `probe` and CLAP text-tower tools) | `durable`, `jodel-dsp`, `jodel-rhythm`, `jodel-lyrics`, `jodel-tensors` |
| `jodel-output` | `output/` | the device, shared through the system's mixer (WASAPI, Core Audio HAL, ALSA); the mixer (the desk); microphone capture, the echo canceller and the singer's isolation (FFT-based) | `durable`, `jodel-synth`, `jodel-tensors`, `jodel-dsp` |
| `jodel-playback` | `playback/` | the engine: files decoded, routed, resampled, gapless; seeks, bar jumps, stems read from kept `StemFile`s as parts of the output, transitions on two heads, the key shift | `durable`, `jodel-output`, `jodel-rhythm`, `jodel-dsp` |
| `jodeldiplom` | `player/` | the application: the pure core, the window, the workers, the stores, the game | all of the above (except `jodel-rhythm-tools`) |

Two choices hold the graph in shape. `jodel-gpu` sits above the domain
crates: it runs their models, so it knows them. And `jodel-output` holds
everything that touches an audio device or runs on its clock (capture, the
echo canceller, the desk); decoding and anything that looks ahead stay out
of it, in `jodel-playback`.

## The player's layers

The player crate is one crate in layers. The core is pure; everything with
side effects is outside it and driven by what it returns.

```text
 keys, pointer, widgets ──► gui::window ──► Action ──► core::update(State, Action) ──► Vec<Effect>
                                ▲                         (pure: no IO, no clock,          │
                                │ draws                    no threads, no drawing)         ▼
 gui::screens ◄── view (models) ◄── State                                    app::App carries them out:
 gui::stage, fx, backdrop, lanes                                              engine commands, worker jobs,
                                ▲                                             writes, device switches
                                └──── Action ◄── workers, engine events ◄─────────┘
```

| Layer | Modules | What it is |
|---|---|---|
| Core | `core` | `State` (what the player shows and knows), `Action` (every input: keys, widgets, the engine, the workers), `update` (pure), `Effect` (what to do), the keymap table, `Fit` (the window's size as facts). Sub-cores per feature: `core::desk`, `core::transition`, `core::karaoke`, `core::singing`, `core::shine`, `core::lag`, `core::sync`, `core::preview`, `core::stems`, `core::key`, `core::play_gate` (prepare-before-play gate holding playback until preparation finishes; browser preview ungated), `core::prep` (what a song's work found as it went, told by the workers as `Heard`). |
| The game's data | `tiers`, `theme`, `themes`, `jingle`, `events` | the tier table: everything a tier takes, looks like and shows, a row each; `theme` overrides its colours, effect looks and backdrop dress; `themes` layers each theme's `events.toml`, `swaps.toml` and `dough.toml` over the built-in instruments and jingles (`docs/themes.md`). |
| Presentation models | `view` | what each screen says, as plain data (rows, labels, tones, the Karaoke picture, the bubbles' fill). |
| The running player | `app`, `desk_wiring`, `preview`, `sync`, `clock` | `App` holds the `State`, carries out the effects (`app::effects`), pumps the channels, answers the window's frames (`app::frame`); its subsystems own their parts: the microphone, off-UI pitch tracking (`PitchWorker`), off-UI WAV saving (`KeepSaver`), background mic enumeration and the singing (`app::mic`), the cover heard (`work::art`), the spectrum (`spectrum`), the session kept (`store::session`), a data folder's move (`store::mover`); `desk_wiring` builds the desk and the engine on it; `preview` and `sync` play on it beside the engine. |
| Workers | `work` (`work::rhythm`, `work::lyrics`, `work::story`, `work::scenes`, `work::moods`, `work::look_strengths`, `work::art`, `work::shine`, `work::loudness`, `work::download`), `browser` (details, search), `setup`, `store::mover`, `store::grids` | background threads, each with its queue (`work`: a `Queue` its threads wait on, the `Lanes` of what is wanted now and ahead, a `Job` that tells how it stands and waits for a retry); results come back as `Action`s through an `Outbox` (`work::outbox`). Their GPU work goes by model, a queue a model (`work::stages`). |
| Stores | `store` (`store::cache`, `store::dirs`, `store::song`, `store::pieces`, `store::mover`, `store::session`, `store::grids`, `store::delays`, `store::scores`, `store::keep`, `store::stems`, `store::looks`, `store::library`), `themes` (the themes' data: a folder each, built in and the user's over it), `config`; the workers keep their own pieces (`work::rhythm`, `work::lyrics`, `work::story`, `work::scenes`, `work::moods`, `work::look_strengths`, `work::shine`, `work::loudness`) | what is kept on disk, where, and in which schema; everything about a song in its folder, named by its bytes' hash (`store::song`, found through the index of the songs known), derived files tracked by content-addressed piece manifests (`store::pieces`, `docs/song-pieces.md`). |
| Sounds | `sfx` | the game's happenings as sounds (`sfx::happenings`): the conductor (`sfx::conductor`) plans notes of each theme's jingles on the song's grid and key for the synth on the desk's effects input. |
| The window | `gui` | enforces a ≥8 GB GPU at startup (`gui::check_gpu`), runs the iced application (`gui::window`), its screens (`gui::screens`) built from the look's tokens and shared widgets (`gui::look`, `gui::widgets`), the Mixer tab (`gui::mixer`), the lanes (`gui::lanes`), and Karaoke mode on the GPU: the stage (`gui::stage`, its GPU side `gui::stage::gpu` and its shader's shapes `gui::stage::shapes`), the effects (`gui::fx`), the backdrop (`gui::backdrop`, including GPU `FramedPass` for the waiting cover in `gui::backdrop::gpu`), the light (`gui::bloom`), the bursts (`gui::particles`). |
| Platform | `cli`, `diag`, `single`, `icon`, `calendar`, `trace` | the command line, `--diag`, one player at a time, the icon, the date, the timing trace. |

The core never reads a file, the clock or a thread. Time comes in as
`Action::Tick`; the window's size as `Action::Fit`; everything the engine
and the workers learn as their own actions. That is what lets
`INTERACTIONS.md` be tested rule by rule without a window or a device.

## How data moves

### A file played

```text
 file ─► source (symphonia: decode, tags, cover; lossy, float and 32-bit
         samples requantized once to 24 bits)
      ─► route (rate::choose_route: the file's rate against the desk's one format)
      ─► resampler (rational polyphase FIR in f64, only where the rates differ)
      ─► the head on air: as it is, or read along a time map (a transition's
         tempo glide, the key shift)
      ─► an output of lanes: main (the file) and, while a stem is touched,
         the four stems as parts beside it (read from the kept `StemFile`
         on disk by the "jodel-stems" thread; never separated live)
      ─► the output's ring (half a second)                      [jodel-playback]
 ──────────────────────────────────────────────────────────────────────────────
      ─► the mixer ("jodel-mixer"): each input's lanes on their strips,
         faders and strip ramps on one clock, groups, solo in place,
         automation curves, links between inputs, the effects input's synth
      ─► the device's short ring (40 ms) ─► WASAPI / Core Audio / ALSA
      ─► taps on each buffer the device takes: the spectrum's ring, the
         microphone's echo reference                           [jodel-output]
```

The engine plays on the desk's Lead input; `desk_wiring` sets it up: the
player's strip as a group with a strip per stem inside it, the preview's
strip, the Effects strip for the game's sounds, the microphone's strip
(listened to only) and the master. With every strip as it starts, the main
player alone at gain 1 reaches the device as written. A single
prepare-before-play gate (`player/src/core/play_gate.rs`) holds playback
triggers (play, next/previous, queue advance, transition, Karaoke) until
the song's preparation finishes, moving it to the front of preparation
(its lyrics timed right after the step under way, and a story
round under way giving way to it once its lyrics are settled) with a
status line saying what is left; browser preview bypasses the gate so
browsing stays instant.

A transition plays the next track on the player's second head, a second
lane input linked to the first (`Fader::follow`: its frame 0 on the
playing head's stream frame `origin`), both heard through automation
curves the plan sets. At the hand-over the two heads swap roles. The
preview's players are guests on their own strip; their crossfades are
fader ramps on the mixer's clock.

### The desk: what runs in real time, and what runs ahead

Two kinds of processing, kept apart:

- **Real time**: on the device's clock, a block every period, must finish
  in time, never looks ahead. Gain and fades, filters, the limiter, the
  echo canceller, the voice isolation network (10 ms frames via FFT in
  `output/src/isolate.rs`), pitch detection, the spectrum.
- **Ahead of time**: may be bursty, may need look-ahead or the whole
  file, runs off the device clock (and for heavy models, in background
  preparation before playback). Decoding, time-stretch and warp,
  resampling a file; in background preparation, stem separation on the
  GPU and whole-file analysis (beats, lyrics timing, melody, loudness,
  look strengths, story scenes).

Between them is a ring: the player fills it ahead, the desk drains it on
the clock. **The desk holds only real-time processing; a player is
everything upstream of its ring**: a tape machine plugged into a
channel. This decides how fast a control reacts, and each control is put
on the side that gives it the speed it needs: on the desk (within the
device buffer, about 40 ms) mute, a fader, a filter, where the preview
goes; in a player (once its unplayed audio is taken back and made again,
about 70 ms) seek, loop, tempo, key.

The desk's shape, against a real one:

| Real desk | Ours |
|---|---|
| Inputs and outputs on the back | **Ports**: the devices (the speakers, the microphone). The desk opens them once and nothing else touches audio hardware. |
| Channel strip | **Strip**, one per source (a player's output, a stem, the microphone, the game's sounds): filters, a fader whose ramps run on the clock. |
| Groups, cue | **Groups and buses**: the player's strip holds its stems' strips; the master. |
| Insert with a key input | **Sidechain**: the echo canceller, the microphone its input, what went to the speakers its sidechain. |
| Direct out to a recorder | **Taps**: listen anywhere without changing anything (the spectrum, the singing recorder, pitch detection, the echo reference). |

How it runs:

- Changes to the routing are built off the audio thread and swapped in
  whole; parameter changes are messages stamped with a desk frame.
- Few, concrete node types (gain, filter, echo canceller, isolation,
  limiter, taps), not a plug-in system; decoding never goes into the desk.
- The microphone is never played: no route from a microphone to an
  output exists.
- A player has **one transport** (play head, queue, seek) and several
  outputs: `main` and, once separated, the four stems, which stay sample
  aligned because they share it. With every stem at full the strip takes
  `main`; touching a stem crossfades into the stems over a few
  milliseconds.
- Every deck has a **time map** from its media time to desk frames,
  straight or warped onto a beat grid; starts, loops, tempo and key
  changes are scheduled in desk frames. One mechanism gives beat-matched
  transitions, several decks, and later stem loops and the karaoke replay.
- Each device is a **clock domain**; the microphone lives in its own, and
  the echo canceller's delay finder copes with the drift. A second output
  (headphones) would need a bridge, a resampler that follows the drift.

### A song got ready

Every derived file a song keeps is content-addressed and tracked by a
manifest in the song's folder (`player/src/store/pieces/`, listed in
`docs/song-pieces.md`). `Effect::Prepare` sends the queue's songs to two
workers at once, the song playing (or waiting at the play gate) first, and
`Effect::WantStories` each song to a third once its lyrics are settled, in
the same order:

```text
 rhythm worker ─ decode once ─┬─ mono at 22.05 kHz ─► jodel_rhythm::Analyzer:
                              │    flux and Beat This! on the GPU (no CPU fallback),
                              │    each through trackers, voted on one grid; meter,
                              │    bars ─► <song>/beats.<hash>.txt
                              ├─ mono at 44.1 kHz ─► the key (KeyNet)
                              └─ stereo at 44.1 kHz ─► the separator on the GPU
                                   ─► stems kept (<song>/stems.<hash>.bin), waveforms
                                      and FCPE f16 melody (<song>/beats.<hash>.wave),
                                      outlines (<song>/stems.outlines.<hash>.txt),
                                      karaoke loudness (<song>/loudness.<hash>.txt),
                                      and precomputed look strengths (<song>/look-strengths.txt)
 lyrics worker ─ the file's tag, a .lrc beside it, the cache, LRCLIB
              ─► the text that fits the recording (Qwen3-ASR on the GPU)
              ─► voice evidence (<song>/voice-evidence.<hash>.bin) and words aligned
                 to the vocal stem (wav2vec2 on the GPU, CTC)
                 ─► <song>/lyrics.<hash>.lrc, <song>/lyrics.timed.<hash>.lrc
              ─► original singer's phrases (<song>/shine.<hash>.txt)
 story worker ─ CLAP2-S moods on the GPU ─► <song>/moods.<hash>.txt
              ─► the lyrics as settled ─► Gemma 4 E4B splits them into scenes, then
                 writes a picture's prompt a scene ─► <song>/story.<hash>.txt (and model log)
              ─► Qwen3-4B encodes the pictures' prompts ─► FLUX.2 [klein] draws
                 a picture a scene ─► <song>/scenes/*.png, <song>/scenes/scenes.<hash>.txt
              ─► depth on the GPU (DA3), faces on the CPU (YuNet) ─► <song>/scenes/*.parts
              ─► 3D Gaussians on the GPU (SHARP, InfiniSplat)
                 ─► <song>/scenes/*.sharp, <song>/scenes/*.infinisplat
```

Each answers with `Action::Rhythm`, `Action::Lyrics` or a job's state, and
wakes the window. The GPU work of all three is background work: it gives
way while the window draws something moving (`gpu/src/pace/`), and goes
by model (`player/src/work/stages/mod.rs`): each model's jobs wait in a
queue of their own, first in first out, and the models (each a
`jodel_gpu::Resident`, its footprint worked out from its shapes without
unpacking weights twice) stay on the card as its memory budget allows
(`jodel_gpu::memory`), taking turns where they do not fit together, every
one let go after a minute with nothing to do. **Karaoke mode takes the
card** (`work::stages::sing`): while it holds it, no background GPU job
starts — not even for the song sung (what it needs was prepared before) —
any running job stops at its next background submission
(`jodel_gpu::pace::Cut`) and is queued again in its old place, and every
model not at work is let go.

In Karaoke mode two more pieces are read in as a song is sung, both made
as it was prepared and never measured as it is sung: the original singer's
phrases (`work::shine`, the shine's yardstick: measured from the kept
stems' vocals for the words as settled timed and the melody, on the
lyrics' worker's thread of its own for them, again after a Save or an
Audit in Edit Mode; a draft not saved has none) and the song's loudness as
played (`work::loudness`, measured as its stems were separated; the game's
sounds follow it). Theme look strengths (`player/src/work/look_strengths.rs`)
are likewise precomputed during preparation into `<song>/look-strengths.txt`,
so Karaoke playback only loads and draws.

### The game loop

```text
 microphone ─► capture thread ("jodel-input-*"), mono, a lock-free ring
            ─► the tap in the device thread: the voice brought over to the
               device's clock, lined up with what the device plays
            ─► "jodel-mic-clean": echo canceller, suppressor, singer isolated (FFT)
            ─► voice blocks, each with the stream frame it was sung at
 ───────────────────────────────────────────── "jodel-yin" (PitchWorker, player/src/app/mic.rs)
            ─► VoiceClock places each block in the song, less the singer's delay (core::lag)
            ─► YIN pitch frames (jodel_rhythm::yin) off the UI thread [or demo key's perfect singer]
 ───────────────────────────────────────────── UI thread, each frame drawn (MicSession::sing)
            ─► Singing::hear: each frame against the note (in the singer's key),
               the bubbles filling, words scored, the streak and its rung,
               each phrase's shine and tier (kept takes saved on "jodel-keep-save")
            ─► one stream of happenings (player/src/core/singing/happenings.rs)
                 ├─► the stage: the glow and the effects' board, the bubbles
                 │   bursting, the meter, the badge, the score (gui::stage, gui::fx)
                 └─► the sounds: each happening an event for the conductor
                     (player/src/sfx/happenings.rs), planned as notes of the theme's
                     jingles on the song's stream frames, beat grid and key (sfx::conductor)
                     ─► a fixed-size queue ─► the effects input's synth on the
                        mixer thread ─► the device, on the frame of the moment
```

When a song ends its result is revealed (`core::karaoke::result::Reveal`): one
timeline of beats that the stage draws (the diploma) and the conductor
sounds, by the same clock.

## Threads, and what each may do

| Thread | Crate | What it does | Rules |
|---|---|---|---|
| The UI thread | player | iced's event loop: `Gui::update`, `App::pump`, `core::update`, the conductor's planning, the stage's instances, the spectrum's FFT (at most 30 a second) | never waits on a device, the disk or the network; pitch tracking (`jodel-yin`), kept-take WAV saving (`jodel-keep-save`), mic enumeration and cover/framed rendering (`FramedPass` on GPU) all stay off it; slow updates and frames go into the trace (`JODELDIPLOM_TRACE`) |
| `jodel-mixer` | output | the desk: drains every input a device period at a time, sums, writes the device; renders the effects synth | real time: no allocation, no lock, no wait, no I/O after it is set up; it never waits for a late input |
| `jodel-mixer-aside` | output | what the mixer thread must not do: sets the microphone's tap on the device, drops what the mixer lets go of | ordered, one at a time; joined at quit |
| the device threads (`jodel-output-wasapi`, `jodel-output-alsa`, Core Audio's IOProc) | output | hand each buffer to the device; run the taps | real time: no allocation, no lock; the timeline is theirs, read by others through a sequence lock |
| capture threads (`jodel-input-wasapi`, `jodel-input-alsa`, Core Audio's input) | output | the microphone into a lock-free ring | real time |
| `jodel-mic-clean` | output | the echo canceller, the suppressor, the FFT-based isolation network | off the device thread; may fall behind, never holds it up |
| `jodel-yin` | player | live YIN pitch tracking (`PitchWorker` in `player/src/app/mic.rs`) | off the UI thread; bounded queue drops stale blocks on stall |
| `jodel-keep-save` | player | writes kept singing WAV takes via `durable` (`KeepSaver` in `player/src/app/mic.rs`) | off the UI thread; joined on shutdown |
| `jodel-playback` | playback | the engine: commands in, decode, route, write the output's ring, events out | may block on files; writes ahead of the device by its ring |
| `jodel-stems` | playback | a playing track's stems: reads from the kept `StemFile` on disk | never touches the GPU at runtime |
| `jodel-drop` | playback | drops what the engine is done with (closing a file on a network share can take a while) | |
| `jodel-sync` | player | the sync's clicks, on an output of their own | |
| workers | player | details, rhythm (beats, key, stems, waveforms, loudness, look strengths), lyrics, stories (moods, plans, pictures, scenes, 3D Gaussians), shine, grids, the stems store's pruning, the mover, setup, the sweep of crash leftovers, device and microphone opening/enumeration, the art's decode | each owns its queue; answers as `Action`s plus a wake of the window; GPU work marks itself background and gives way to the window (stopped completely in Karaoke mode) |

Real-time rules, and what holds them:

- The mixer and device threads never allocate, lock or wait once they
  run. Counting allocators check it on the named threads:
  `output/tests/device_alloc.rs`, `output/tests/automation_alloc.rs`,
  `output/tests/effects_alloc.rs`, and the synth's own `synth/tests/no_alloc.rs`;
  `player/tests/suite/conductor.rs` checks that the conductor and its synth
  allocate nothing once made, through every kind of event.
- What crosses into a real-time thread goes through fixed-size queues
  (the effects input's commands, the strips' changes) or a published
  snapshot (the timeline's position, `output/src/seqlock.rs`). What the
  mixer thread lets go of is dropped on `jodel-mixer-aside`.
- Everything that may be bursty or look ahead (decoding, kept-stem reads,
  time-stretch, resampling a file) runs in the player, upstream of its
  ring. The desk holds only real-time processing: a player is a tape
  machine plugged into a channel ("The desk", above).
- The mixer thread runs at real-time priority while it does audio work:
  MMCSS "Pro Audio" on Windows, Mach's time-constraint policy on macOS
  (`output/src/backend/priority.rs`).
- The GPU has one queue for everything: every neural network runs in
  background preparation in submissions of a few milliseconds, resting
  while the window animates (`gpu/src/pace/`), and stopping completely
  while Karaoke mode holds the card (`player/src/work/stages/`). Which
  models are on the card is planned before loading, from their declared
  footprints and the card's budget (`player/src/work/stages/`). The window's
  passes follow `PERFORMANCE.md`: one pipeline per group of shapes, screen
  passes only as strips, the frame budgets measured by `frame_cost`.

## Where state lives

| State | Where | Who changes it |
|---|---|---|
| Everything the screens show and every rule's memory | `core::State`, held by `app::App` | `core::update` only |
| How the window looks frame to frame (pacing, the pointer held, the covers' images, the lanes' tiles, the faders' glide, the stage and its effects' board, the backdrop's visualiser) | `gui::window::Gui` and what it holds (`gui::paint::Paint`, Karaoke mode's `gui::stage_view::StageView`) | the window; no rule of the core depends on it |
| The engine's tracks, heads and routes | the `jodel-playback` thread | its commands (`jodel_playback::Command`); it reports as `Event`s, turned into `Action`s |
| The desk's strips, inputs, gains and rings | the `jodel-mixer` thread | handles (`Strip`, `Fader`, `Effects`); read back as `DeskView` and meters |
| The engine, the mixer and the game's sounds | `desk_wiring::Engine` (inside `App`), with `sfx::Sfx` and its conductor | `App`, as effects come |
| The settings | `config.toml` in the settings folder, read into `Config` (in `State`) | the Settings screen and the keys, saved by `Effect::SaveConfig` |
| The user's own records | the settings folder: the session and saved queues, grids fixed by hand, the singer's delays, kept singing (`recordings/`), the data move's journal; and per-song `lyric-edits.txt` in the data folder | their stores; legacy v1–v3 lyric-edit versions were retired (only current v4 is read, and newer versions are refused cleanly without overwriting) |
| What can be made again | the data folder: the models, and a folder a song (`songs/ab/cd/<key>`, the key the xxh3 of the file's bytes) with its content-addressed pieces (`player/src/store/pieces/`, `docs/song-pieces.md`: analysis, waveforms, stems, outlines, lyrics, voice evidence, shine, loudness, moods, story, scenes, scene parts and 3D Gaussians) plus precomputed `look-strengths.txt`; the best scores | the workers, through `durable`; read only in the schema version written (`player/src/store/cache.rs`); legacy migration shims (`rekey`, pre-manifest adoption) are retired |

Two folders, decided once at the start (`store::dirs::Folders`) and handed to
everything that reads or writes there:

- **Settings**: small, the user's, where the system keeps an app's
  settings, never moved.
- **Data**: large, could be made again, its parent chosen in the
  settings. Moving it is a journal of folders to move and a file at a
  time (`store::mover`), a model's stamp of setup's noted in the journal
  before it lands and carried over once it has; while it moves, every
  store writes where things go and reads from wherever a file still is.

Every file is written through `durable` (a temporary beside it, fsync,
rename, the folder fsynced); clippy refuses any other write
(`clippy.toml`). The cache contract is in `player/src/store/cache.rs`: a schema
version per kind of file, a sample of each version pinned byte for byte
in `player/tests/schemas/`, content versions (the analysis's, the
aligner's, the story's (`work::story::VERSION`) and the scenes'
(`work::scenes::VERSION`)) apart from the schemas.

## How to add things

Most of what grows is data: a row in a table, read by everything that
needs it. Where that is so, it is said; the tests named check the table.

**A key.** One row in `core::keymap::table::KEYMAP`: where it applies, its
keys, its `Op`, its words in the help. The help screen, the command
palette and every hint a screen shows are written from the table. What the
`Op` does goes in `core::update`'s `apply_op`, or in the module of its
concern that it calls (`core::browse`, `queue`, `settings`, `help`, a
tab's own).

**A setting.** A field of `config::Config` (its doc says what it means) and
one row in the `settings!` table in `config.rs`: its key and the kind of
value. The file is read, written and merged from the table. To show it on
the Settings screen: a `core::SettingsRow` and its row in the screen's
model (`view::settings`).

**A tier.** One row in `tiers::TIERS` (`player/src/tiers.rs`): its name,
bars, streak (its rung of the multiplier), colour, meter fill, glow, the
effects it lists, the backdrop's light, its sticker. The meter's marks,
the WGSL arrays, the rungs and the diploma all read the table (the tier's
sounds are mapped as events in `player/src/events.rs` and `player/themes/`).
`every_row_is_in_order` holds the rows in order and each unlike the one
before. Calibrate its bar on real songs with `player/examples/shine.rs`.
See `docs/tiers-and-effects.md`.

**An effect.** A module in `player/src/gui/fx/` with a `const SPEC: Spec`
(its slots in the stage's draw order, its draw function, its kinds of
shape, its WGSL, its lyric treatment if it is one, its look's four numbers,
its shader's reference in Rust), and one line in the `registry!` of
`player/src/gui/fx/mod.rs`. Then a tier's row lists it.
`the_registry_is_whole_and_its_names_unique` checks the registry,
`shader_check` holds the WGSL to the Rust reference on a GPU,
`player/tests/suite/fx_digest.rs` pins the stage's draw list (a change on
purpose takes the new digest from the test's output), and `frame_cost`
measures it against the budget.

**A sound.** The game's sounds are data (`docs/themes.md`,
`docs/jingles.md`): instruments (one to eight synth patches in
`player/instruments/`), jingles (short multi-track tunes in
`player/jingles/`, parsed by `player/src/jingle/`), and events
(`player/src/events.rs`) mapped per theme in `player/themes/<name>/events.toml`
with instrument swaps in `swaps.toml`. At run time
`player/src/sfx/happenings.rs` turns each game happening into a conductor
`Event`, and `player/src/sfx/conductor/mod.rs` plans its jingle's notes on
the song's grid and key (keeping timing/hold rules in
`player/src/sfx/conductor/sounds.rs` and fixed sheet/pen/call atoms in
`player/src/sfx/conductor/palette.rs`). The conductor's tests in
`player/src/sfx/conductor/tests.rs` hold the levels, the grid and the key.

**A theme.** A `static` `Theme` in a module under `player/src/theme/`
holding its visual overrides (tiers' colours, the count-in's accent,
effects' dress, effects held throughout, its shader over the backdrop
`gui::backdrop::theme_shader`, the backdrop's grade and look, diploma trim
and menu `Ui`), its place in `theme::THEMES`, plus its folder under
`player/themes/` (`theme.toml`, `events.toml`, `swaps.toml`, `dough.toml`);
the setting `karaoke_theme` finds it by name (or a name it had before).
`every_theme_overrides_what_there_is_once` checks its fields. See
`docs/tiers-and-effects.md` and `docs/themes.md`.

**A screen.** Not one row: a `core::Screen` (or a `core::Side` for the list
pane's tabs), its keys' rows in the keymap with a `Context` of its own,
its model in `player/src/view/` (what it says, testable as text), its view
in `player/src/gui/screens/` (built from `gui::look` and `gui::widgets`,
never its own numbers), and an arm in `gui::screens::view`. What its size
changes for the keys goes into `core::Fit`. Its interactions are rules in
`player/INTERACTIONS.md` with simulator tests in
`player/tests/suite/screens.rs`. See `docs/window.md`.

**A kind of file kept.** A `store::cache::Schema` in
`player/src/store/cache.rs` (in `ALL`), and for derived song files a piece
entry in `player/src/store/pieces/registry.rs` (`docs/song-pieces.md`), its
sample pinned by `player/tests/suite/schemas.rs` (`UPDATE_SCHEMAS=1` adds
a new version's), written through `durable`, read and written through the
mover (`store::mover::locate`, `store::mover::current`) if it is in the
data folder.

**A network.** Heavy models run on the GPU in `jodel-gpu` on the shared
engine (`gpu/src/engine/`), paced as background preparation work
(`gpu/src/pace/`), with weights streamed directly into GPU buffers and
verified against published reference fixtures (no CPU inference
fallbacks). Small preparation-only networks (KeyNet, FCPE in `f16`, YuNet)
run in background workers and never on the UI or audio threads.

## Glossary

The project names things as a person would say them. This is what each
name means in the standard words, and where it is.

| Word | Standard term | Where |
|---|---|---|
| along | playback along a time map (time-warped reading) | `playback/src/engine/along.rs` |
| atom (palette atom) | an instrument preset: one synth patch a sound is made of | `player/src/sfx/conductor/palette.rs` |
| backdrop | the karaoke background visualiser: the blurred cover, or with the game the song's story scenes in depth layers, lit by the stems | `player/src/gui/backdrop` |
| badge | the combo multiplier's display ("Amazing 82 in a row ×16") | `player/src/gui/stage/badge.rs` |
| board | the effects' strength envelopes, eased frame by frame | `player/src/gui/fx/board.rs` |
| bubble | a word's note target: the capsule under a sung word that fills as it is hit | `player/src/core/bubbles.rs`, `player/src/gui/stage/shapes/pop.rs` |
| burst | a particle effect drawn on the GPU from one record | `player/src/gui/particles.rs` |
| conductor | the adaptive sound-effect scheduler: plans the game's sounds on the song's beat grid and key | `player/src/sfx/conductor` |
| cues (rhythm) | onset detection curves: kick, snare, hats, bass and chord changes | `rhythm/src/cues.rs` |
| delay (the singer's) | input latency: from a frame leaving for the device to the microphone hearing it sung | `player/src/core/lag` |
| demo key | autoplay: a perfect singer while `p` is held | `player/src/core/singing/demo.rs` |
| desk | the mixing console: the mixer as the user sees it | `output/src/mixer`, `player/src/core/desk` |
| diploma | the results screen, drawn as a certificate titled "Jodeldiplom" | `player/src/gui/stage/result.rs`, `player/src/core/karaoke/result/verdict.rs` |
| Effects strip | the sound-effects bus | `player/src/desk_wiring.rs` |
| epoch | one opening of the device; a time of another never comes | `output/src/mixer/mod.rs` |
| fit (lyrics) | whether a lyrics text matches a recording, by speech recognition | `lyrics/src/fit.rs` |
| `Fit` (core) | layout metrics the window reports to the core: page sizes, which strips show | `player/src/core/fit.rs` |
| glimpses | sliding-window speech recognition over the voice | `lyrics/src/glimpses.rs` |
| glory | the score meter's shader, with the countdown ring and the progress marks | `player/src/gui/stage/shapes/glory.rs` |
| glow | the combo glow's level, 0 to 1, from the tier the singing is at | `player/src/gui/shine.rs`, `player/src/tiers.rs` |
| grab | pointer capture: a press that holds the pointer until release | `player/src/gui/pointer.rs` |
| guest | a secondary mixer input (a preview), against the Lead | `output/src/mixer/mod.rs` |
| head | a deck: one of the engine's two outputs on the desk; the head on air and the parked one | `playback/src/engine/heads.rs` |
| heard | the playback position as heard, latency-compensated | `player/src/core/mod.rs` (`State::heard`) |
| HUD | the heads-up display over the lane: badge, meter, score | `player/src/gui/stage` |
| lane (output) | one channel group of a multi-lane stream: main or one stem part, sharing one ring | `output/src/lanes.rs` |
| lane (stage) | the note highway the bubbles scroll along to the playhead | `player/src/gui/stage.rs` |
| lanes (tabs) | the Transition and Karaoke tabs' waveform tracks | `player/src/core/lanes.rs`, `player/src/gui/lanes` |
| Lead | the primary mixer input, whose frames the microphone is timed in | `output/src/mixer/mod.rs` |
| link (follow) | sample-accurate sync of one input to another's stream | `output/src/mixer/follow.rs` |
| liquid | the fill shader of a bubble | `player/src/gui/stage/shapes/liquid.rs` |
| marquee | the chasing light bulbs round the lane | `player/src/gui/fx/bulbs.rs` |
| happening (moment) | a game event (a word scored, a bubble bursting, a rung reached, a phrase rated) in one ordered stream | `player/src/core/singing/happenings.rs`, `player/src/sfx/happenings.rs` |
| music clock | audio-reactive modulation signals: beat and bar phase, pulses, levels, pitch | `player/src/gui/fx/music.rs` |
| odometer | the rolling score counter | `player/src/gui/stage/score.rs` |
| pacer | frame pacing: one tick per display refresh, sent from inside the redraw | `player/src/gui/pacer.rs` |
| par | the score the original singer's everyday hearings reach on a phrase, the bars' scale | `player/src/core/shine/reference.rs` |
| part | a stem carried beside main in a lane stream | `output/src/lanes.rs`, `playback/src/engine/lanes` |
| pop | a bubble bursting, and its sound; `gui::stage::shapes::pop` draws the bubbles on the stage | `player/src/gui/stage/shapes/pop.rs`, `player/src/sfx/conductor/sounds.rs` |
| reveal | the results screen's animation timeline | `player/src/core/karaoke/result/reveal.rs` |
| rescue shot | forgiveness for one missed word: the next word hit shoots it and keeps the combo | `player/src/core/singing/bursts.rs` |
| rung | a combo multiplier level (×2 to ×32), reached at so many words in a row, named after a tier | `player/src/core/singing/mod.rs` (`rung`), `player/src/tiers.rs` |
| scaffold | the line times of synced lyrics used as soft anchors for the word alignment | `lyrics/src/scaffold.rs` |
| seal | the results screen's wax-seal and ribbon renderer | `player/src/gui/stage/result/seal.rs` |
| shine | a phrase's vocal similarity score against the original singer's | `player/src/core/shine` |
| slam | a big title word hitting the screen ("DIVA!", "×32", a rescue's "SAVED!") | `player/src/gui/fx/slam.rs` |
| snake | a bubble's tube geometry: a capsule following a word's notes | `player/src/gui/stage/shapes/snake.rs` |
| spread | timing words without a model: line times split by syllables | `lyrics/src/spread.rs` |
| stage | Karaoke mode's GPU renderer: SDF shapes and text from an atlas, a pipeline per group | `player/src/gui/stage.rs`, `player/src/gui/stage/gpu.rs` |
| stinger | the short musical hit when a rung is reached | `player/src/sfx/conductor/sounds.rs` |
| streak | the combo: words hit in a row | `player/src/core/singing/tally.rs`, `player/src/gui/streak.rs` |
| strip | a mixer channel strip (fader, mute, solo, meters); a group is a strip with strips inside it | `output/src/mixer/strip.rs`, `player/src/core/desk` |
| sync | latency calibration: clicks played, the singer's answers timed | `player/src/core/sync`, `player/src/sync.rs` |
| take | a recording of a song sung, kept for tuning the game | `player/src/store/keep.rs` |
| tap | a read-only hook on each buffer the device takes | `output/src/tap.rs` |
| theme | a skin: tier colours, effect dress, backdrop grade/shader, and data-driven event jingles and instrument swaps (Classic, Halloween, Winter, Spring, Summer, Fall) | `player/src/theme.rs`, `player/themes/` |
| tier | a phrase's rating grade (Good, Great, Awesome, Amazing, Diva) | `player/src/tiers.rs` |
| verdict | the song's medal or the words in its place | `player/src/core/karaoke/result/verdict.rs` |
| vote | beat-tracker ensemble: the grid the candidates agree on, and the agreement as confidence | `rhythm/src/vote.rs` |
| wake | an event-loop wake-up from another thread | `player/src/gui/wake.rs` |
| yardstick | the original singer's phrase measured, the reference a take is held to | `player/src/core/shine/measure.rs` |
