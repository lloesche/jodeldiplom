# Jodeldiplom

A music player with a plain file browser instead of a library database, in
a window: `jodeldiplom` (iced on wgpu: it needs a GPU with at least 8 GB of
video memory);
on macOS the app `Jodeldiplom.app`. Its command-line jobs (`--help`, `--diag`,
`--list-devices`, `--clean-cache`, `--clean-diag`, `--data-folder`) print to the terminal
it is started from.

What it does:

- **Formats**: FLAC, WAV (RF64), AIFF/AIFF-C, CAF, ALAC (in M4A/MP4 and
  CAF), AAC-LC (in M4A/MP4), MP3, MP2, MP1 and Ogg Vorbis, read with
  symphonia, lossy ones gapless. HE-AAC and Opus are refused with a message
  saying so.
- **Shared output**: the device is opened through the system's mixer
  (WASAPI shared mode on Windows, the Core Audio HAL without hog mode on
  macOS, ALSA `default`, the sound server, on Linux), once, at the rate
  the system runs it at, so other applications play beside it and a
  call's screen share hears it. A file at that rate reaches the system's
  mixer unchanged; the signal path on screen shows a resampling step.
- **Gapless**: tracks at one output format play into one stream; lossy
  files have their encoder delay and padding trimmed. A format change
  reopens the device cleanly.
- **Resampling** only where the file is at another rate than the device's:
  our own rational polyphase FIR in `f64` (≥ 160 dB stopband),
  requantized once to 24 bits with TPDF dither, with optional headroom.
- **A mixer in front of the device**: several players on one device; the
  browser's preview of a song is a second player on it. Alone at gain 1 the
  main player reaches the device bit for bit.
- **Stems**: drums, bass, vocals and other are separated in background
  preparation (our own inference of Mini-BS-RoFormer through `wgpu`), kept
  on disk, and read back during playback (never separated live at runtime);
  each can be switched off. A single prepare-before-play gate holds
  playback until a song's preparation finishes (browser preview is
  ungated).
- **Beat-matched transitions**: crossfades from one track into the next
  with the beats paired, each stem on its own envelope, by varispeed or a
  time-stretch, on the Transition tab or on the next-track key.
- **Rhythm analysis**: beats, downbeats, tempo and key of every track
  (spectral flux and our own inference of the Beat This! network voting on
  one grid, a meter that listens for the backbeat), and beat grids that can
  be fixed by hand.
- **Lyrics and karaoke**: lyrics looked up on LRCLIB, every line and word
  timed by our own forced alignment (wav2vec2), checked against what is
  sung by a speech recogniser (Qwen3-ASR 1.7B, packed by us at 5 bits); a fullscreen
  karaoke mode with a count-in, the voice turned down, and the microphone
  echo-cancelled and scored, never played.

The player's own documentation, keys and settings are in
[player/README.md](player/README.md). How the code is put together (the
crates, the data flow, the threads, where state lives, how to add a tier,
an effect, a sound, a setting or a screen, and a glossary of the
project's own words) is in [ARCHITECTURE.md](ARCHITECTURE.md), with the
designs of the window, the look and the game's rewards in [docs](docs).

## Building

```sh
cargo build --release -p jodeldiplom
```

builds the player into `target/release`: `jodeldiplom` (`.exe` on
Windows, where a release build has no console window of its own and
attaches to the one it is started from). `make` (or `make jodeldiplom`)
does the same and, on macOS, puts the player into the app
`Jodeldiplom.app` (signed ad hoc, through `player/macos/make-app.sh`);
`make diag` runs the player's `--diag`, `make clean-cache` forgets its
analyses, stems and lyrics.

- **Rust**: 1.100 or newer, one version for every crate (the workspace's
  `rust-version`); `rust-toolchain.toml` pins 1.100.0, which rustup
  fetches on the first build, and the CI builds with it too.
- **Windows**: the GNU toolchain (`x86_64-pc-windows-gnu`, e.g.
  `RUSTUP_TOOLCHAIN=1.100.0-x86_64-pc-windows-gnu`) with MSYS2's
  UCRT64 environment first on `PATH` (`C:\msys64\ucrt64\bin`: the linker, and
  `windres`, which builds the player's icon into its executable;
  without it the executable builds without its icon, and the window still
  sets it at run time). On Windows without MSYS2 `make`, run the test tiers
  with `pwsh scripts/test.ps1` (`fast`, `models`, or `bench-checks`).
- **Linux**: the ALSA headers (`libasound2-dev` or `alsa-lib-devel`) and
  `pkg-config` to build, the ALSA library (`libasound.so.2`) to run.

The player's fonts (Sarasa Fixed J, Noto Emoji, Atkinson Hyperlegible
Next, and Karaoke mode's Nunito, Fredoka and M PLUS Rounded 1c) are built
in from [player/fonts](player/fonts), or from
the folder `JODELDIPLOM_FONTS` names. The speech models are not part of a
build: the player gets them on its first start (its setup screen) and
checks each download against the checksum built into it (the recogniser,
packed here from its checked download, is checked by reading it back
whole).

`bash scripts/bundle.sh BUILD_DIRECTORY [linux|macos|windows-x64]`
builds the bundle for one platform in `BUILD_DIRECTORY/jodeldiplom-PLATFORM`:
`bin/jodeldiplom` (on macOS the app `Jodeldiplom.app` instead) and every
licence. From Linux it
cross-builds for Windows: `windows-x64` with MinGW-w64 GCC and the Rust
target `x86_64-pc-windows-gnu`. The CI workflow
(`.github/workflows/build.yml`) checks the project's rules, formatting
and lints, runs the tests (on Linux, macOS and Windows) and builds the bundles for Linux on x64 and
ARM64, macOS on Apple silicon and Windows on x64; a tag starting with `v`
publishes them as a release.

## Testing

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets
make test
bash scripts/check-rules.sh
```

`make test` runs the fast everyday test suite in release: pure-CPU crates
in parallel, GPU-touching targets one test at a time so GPU devices never
overlap. `make test-models` runs the slow real-checkpoint tests (including
a `JODEL_VISION_PRECISION=full` pass over `vision::`, `sharp::`,
`infinisplat::`, and `clap::`), failing if required models are missing.
`make bench-checks` runs the timing measurements one test at a time on an
idle machine. The tests on the models and on songs the player has prepared
read them from the player's data folder (`make test` asks the player for
it, `jodeldiplom --data-folder`; `JODEL_DATA` names another), and only
read there. A missing GPU is a failure (`JODEL_REQUIRE_GPU=0` lets those
skip). A test whose model or song is not there skips, and `make test`
lists the skips at the end, each test with the file it wanted: the
player's setup fetches the models, and the player prepares a song's
analyses, lyrics, story and scenes as it is queued. `make test
JODEL_REQUIRE_MODELS=1` makes those skips failures, for a run that must
cover everything. Plain `cargo test` (CI) skips those tests too, each with
a note. Each test's variable (`JODEL_GEMMA`, `JODEL_STORY_SONG` and the
like, in its doc) names another file instead.

`scripts/check-rules.sh` checks the project's rules over the tracked
files: no external process launches in runtime sources, a word that stays
out of the project, LF line endings, no Python files, shader lane writes,
deterministic conductor maths, smoothstep edges, and that every path cited
in `ARCHITECTURE.md` exists. It also lists the source files over 1000
lines of code: a big file is a question for review, split by concern where
that helps, not to hit a number. That every file is written through
`durable` is clippy's to check (`clippy.toml`): a call that writes a file
any other way fails, unless an `#[expect(clippy::disallowed_methods,
reason = "…")]` on it says why.

No test needs an audio device. The shared fixtures are in
[tests/fixtures](tests/fixtures): small format files (`formats`) and two
PCM FLAC files (`pcm`), made by `jodel-playback`'s `fixtures` example
with FFmpeg.

## Crates

| Crate | Folder | What it is |
|---|---|---|
| `durable` | [durable](durable) | every file the workspace writes: whole or not at all, made durable (temporary file, fsync, rename, directory fsync), and journals for changes of several files |
| `jodel-output` | [output](output) | shared PCM output through the system's mixer (WASAPI, Core Audio HAL, ALSA default), the mixer, microphone input with echo cancellation and singer isolation |
| `jodel-playback` | [playback](playback) | the playback engine: files to the device, the rate policy, the resampler, gapless track changes, seeks, jumps, stems, transitions, events timed to what is heard |
| `jodel-rhythm` | [rhythm](rhythm) | beat, downbeat, tempo, key and pitch analysis (`f16` FCPE in preparation, YIN live), stem STFT/chunking and built-in weights (Beat This! and stem inference run on `jodel-gpu`) |
| `jodel-looks` | [looks](looks) | Karaoke mode's looks: shader passes as data (WGSL and processor reference), presets, catalogue, music-driven curves and safety guards |
| `jodel-tensors` | [tensors](tensors) | the networks' numeric base: a `.safetensors` checkpoint's tensors as f32 or as stored (for the speech, depth and picture models), a PyTorch checkpoint's and an ONNX model's, a GGUF file's metadata and tensors (for the story's language model), half floats, a small JSON reader, and what the CPU kernels share (threads, the AVX2 builds) |
| `jodel-dsp` | [dsp](dsp) | the signal tools the audio crates share: the FFTs, the windows, the mel scale, xorshift, FNV-1a, WAV files and the 24-bit full scale |
| `jodel-testkit` | [testkit](testkit) | what the tests share (a dev-dependency only): one real-time test at a time, the PCM fixtures, a temporary folder that goes, an allocator that counts, what a test needs of the machine (a GPU, the player's models and songs) |
| `jodel-gpu` | [gpu](gpu) | the stem separator, the beat network, the speech recogniser, the mood model (CLAP2-S), the story scenes' depth and 3D Gaussian models (SHARP, InfiniSplat), the story's language model (Gemma 4 E4B) and its picture model (FLUX.2 klein) on the GPU, through `wgpu` |
| `jodel-lyrics` | [lyrics](lyrics) | lyrics for karaoke: LRC in and out, tokens for a speech model, forced alignment of words, and the speech recogniser's 5-bit packing (head at 4 bits) and fit checks |
| `jodel-synth` | [synth](synth) | a small real-time synthesizer for the karaoke game's sound effects: engines of our own, a voice host, a bus of chorus, delay, hall and dynamics |
| `jodeldiplom` | [player](player) | the player: the window on its UI core and widgets, the browser, queue, Transition tab, karaoke, setup |

## Licences

The code is under the MIT licence ([LICENSE](LICENSE)).

Built-in models and fonts keep their own licences, kept beside them:

- the beat, stem, key and pitch networks' weights in
  [rhythm/models](rhythm/models): `LICENSE-beat-this`,
  `LICENSE-mini-bs-roformer`, `LICENSE-musical-key-cnn`, `LICENSE-fcpe`;
- the story scenes' face detector's weights in
  [player/models](player/models) (YuNet, MIT, folded by
  `jodeldiplom`'s `convert_yunet` example): `LICENSE-yunet`;
- the player's fonts in [player/fonts](player/fonts):
  `LICENSE-SarasaGothic.txt`, `LICENSE-NotoEmoji.txt`,
  `LICENSE-AtkinsonHyperlegibleNext.txt`, `LICENSE-Nunito.txt`,
  `LICENSE-Fredoka.txt`, `LICENSE-MPLUSRounded1c.txt`, and the fallback
  font Cascadia
  Mono's, [player/assets/CascadiaMono-OFL.txt](player/assets/CascadiaMono-OFL.txt).

The singer-isolation network (`output/models/voice-v6.bin`) and the
recogniser's calibration statistics (`lyrics/models/asr-calibration-1.7b.stats`)
are our own.

Two speech models are not in the repository; the player's setup downloads
them from Hugging Face and checks their SHA-256s: `facebook/wav2vec2-base-960h`
(Apache 2.0) for the word timing, and `Qwen/Qwen3-ASR-1.7B` (Apache 2.0,
at a fixed revision) for the speech recogniser, which setup packs (each
matrix at the bits it needs) into `qwen3-asr-1.7b.jdlasr` in the data
folder. Nor is the model that
finds the depth of a karaoke story's scenes for the game's background,
downloaded the same way at a fixed revision: `depth-anything/DA3-SMALL`
(Depth Anything 3 Small, Apache 2.0) as `da3-small.safetensors`. Nor are
karaoke story mode's models,
downloaded the same way at fixed revisions, as published, into `story/` in the data
folder's `models`: its language model Gemma 4 E4B-it (Google DeepMind,
Apache 2.0) as Unsloth's 4-bit `gemma-4-E4B-it-Q4_K_M.gguf`
(`unsloth/gemma-4-E4B-it-GGUF`), which `jodel_gpu::llm` reads as it is;
the models that draw its pictures (`jodel_gpu::image`), FLUX.2 [klein] 4B
(Black Forest Labs, Apache 2.0), the transformer at 8 bits from
`black-forest-labs/FLUX.2-klein-4b-fp8` and the VAE and settings from
`black-forest-labs/FLUX.2-klein-4B`; and the image model's text encoder
Qwen3-4B (Apache 2.0) at 8 bits with its tokenizer, `Qwen/Qwen3-4B-FP8`.
The story's folders and files are listed in
[player/src/work/story_models.rs](player/src/work/story_models.rs).

### The 3D scene makers

Setup also downloads the two models that rebuild each
scene in 3D for the game's background: Apple's SHARP (`apple/Sharp`'s
`sharp_2572gikvuh.pt`, at a fixed revision, as `sharp.pt`), whose licence,
the Apple ML Research Model licence, allows research use only: it is got
from Apple's repository for the user, never bundled; and InfiniSplat v1
(`PLUS-WAVE/InfiniSplat`'s `infinisplat_rgb.ckpt`, at a fixed revision, as
`infinisplat-rgb.ckpt`) by ZJU3DV (Zhejiang University), its weights under the Apache License
2.0: it too is got from its authors' repository for the user, never
bundled. Their Gaussians are
made for every story, and the game's background shows either, chosen in
turn
([player/README.md](player/README.md#the-3d-scene-makers)).
