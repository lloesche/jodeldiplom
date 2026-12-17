# jodeldiplom

A music player for PCM files (FLAC, WAV, AIFF, CAF, ALAC in
M4A/MP4), and for AAC-LC (in M4A/MP4), MP3 (MP2, MP1) and Ogg Vorbis, on top of
[`jodel-playback`](../playback) and [`jodel-output`](../output): output
through the system's mixer, beside every other application (a call's
screen share hears it), a plain file browser instead of a library database, in
a window: `jodeldiplom` (iced on wgpu; it needs a GPU:
see [The window](#the-window); on macOS the app
`Jodeldiplom.app`). A Windows release build opens no console window;
started from a terminal, it attaches to that one, so `--help`, `--diag`,
`--list-devices`, `--clean-cache`, `--clean-diag`, `--data-folder` and errors print there
(a console prompt does not wait for a window program: pipe its output,
`jodeldiplom --diag | more`, or run it through `make`, to have it wait).

## Running

```sh
cargo run --release -p jodeldiplom -- [options] [path]
```

To build it for the system you are on, run `make` (or `make jodeldiplom`)
in the repository's root: `jodeldiplom` in `target/release` (or
`$CARGO_TARGET_DIR/release`), and on macOS the app `Jodeldiplom.app`
there too (signed ad hoc, through `macos/make-app.sh`).
The build is the whole player: the speech models are not part of it (the
player gets them itself, see Setup below), so a build can be shared as it is.
`make
diag` builds the player and runs its `--diag`. `make
clean-cache` forgets what the player made in each song's folder (the beat
analysis and waveform, the stems, the lyrics found and our timings, the
loudness, the shine, the story and the scenes' parts), so each track is
analysed, looked up and timed again when it is wanted. `make
clean-diag` forgets the record of the last analyses that `--diag` shows
(all it keeps of its own). Neither touches the settings, the beat grids
fixed by hand, the lyrics edited by hand, the best scores, the scenes drawn or the speech model. `make clean` does both and removes the
build output; `make CARGO="cargo +1.100.0"` picks another cargo.

It needs Rust 1.100 or newer, as every crate of the workspace does.

`path` is a folder to start the browser in, or a file to play at once
(the browser opens on its folder); without it, the current folder (the
macOS app, which Finder starts in `/`, opens `~/Music`, or the home folder
without one).

| Option | |
|---|---|
| `--device ID\|NAME` | the output device (an id or a unique part of a name from `--list-devices`); default: the system default |
| `--headroom DB` | routes that change the samples play this many dB below full scale (`0`, `0.5`, `1`, `2`, `3`; default `0`), so overs need not clip: resampled routes (inter-sample overs) and floating-point files; lossy files (MP3, AAC, Vorbis) always at least 1.5 dB, as their decoded signal goes over full scale where the master was near it; files played as they are are never touched |
| `--config FILE` | the settings file (default: `config.toml` in the settings folder, see Folders and setup) |
| `--list-devices` | list the devices and what each takes (its rate and format, as the system mixes it) |
| `--clean-cache` | forget, in every song's folder, the beat analysis, the stems kept, the lyrics, the loudness, the original singer's phrases, the story planned and the story scenes' parts, in the data folder and in the one a move is still taking it from (each made again when wanted); and the index of the songs; the models, the lyrics edited and the beat grids fixed by hand, the scenes drawn and the best scores stay (`make clean-cache`) |
| `--clean-diag` | forget the record of the last analyses `--diag` shows (`make clean-diag`) |
| `--data-folder` | print the data folder (the models setup fetched, every song's analyses, lyrics, stories and scenes) as the settings choose it: the path alone, for a script (`make test` hands it to the tests) |
| `--diag` | print what the player finds on this system, for a bug report: the build, the OS and processor, the settings in force, the cache folders, every output device with what it takes, and the GPU side (every adapter with the limits the separator needs, whether the separator sets up on the one it picks or the error, a 6 s chunk's time and how it splits between the kernels, the upload and the readback, and whether the beat analysis will listen to stems), then the last three beat analyses the player made (`recent-analyses.txt` in `songs` in the data folder: when, the file's name without its folders, what the cues heard, the tempo found, and how long decoding, the stems, listening and deciding took; analyses taken from the cache are not counted). Plays nothing. The Windows window binary has no console: run it with `jodeldiplom` |

Options override the settings file for one run; settings changed in the
player are saved to it (only what was changed there, not the options).
The file holds `device`, `headroom`, `bpm`, `beat_voting`, `beat_methods = "flux, network"`
`beat_method = "network"`, `stems`, `stem_switch = "bar"|"instant"`, `skip_mix = "cut"|"mix"`, `skip_preset = "transition-tab"|"fade"|"drums-first"|"bass-swap"|"vocals-last"`
(what the next track key does), `transition_preset` and `transition_tempo =
"varispeed"|"stretch"` (the Transition tab's transition preset and tempo mode,
as last chosen), `transition_lyrics` (the lyrics on its vocals lane, `L`), and
the karaoke settings. A setting the player does not know is reported
and skipped; the rest of the file still loads.
For tests there are two options not in the usage: `--null` plays into a
null output (no device is opened) and `--exit-after SECONDS` quits; the
window also takes `--save-frame FILE.png`.

### The 3D scene makers

Every story scene's Gaussians are made by two models, so the backdrop can
show each to compare them: Apple's SHARP (the reference InfiniSplat is
held to) and InfiniSplat. Each makes a whole scene of Gaussians in the
picture's camera (`work/scenes/camera.rs`):

- setup gets SHARP (`sharp.pt`, about 2.8 GB) and InfiniSplat v1's RGB
  checkpoint (`infinisplat-rgb.ckpt`, about 3.1 GB) into the models
  folder, before the player starts, where there is a GPU. SHARP's
  licence, the Apple ML Research Model licence, allows research use only;
  InfiniSplat's weights are under the Apache License 2.0 (ZJU3DV,
  Zhejiang University). Each is got from its authors' repository
  at a fixed revision and checked against its SHA-256, never bundled.
- each scene picture of a story gets SHARP's Gaussians and InfiniSplat's
  beside it (`<picture>.sharp`, `<picture>.infinisplat`, one layout, its
  grid and camera in it), made once the scenes are taken apart, each
  model in a turn of its own (some 7 GB on the card each) in the same
  round, SHARP's first, in the queue's order like every other model, then
  their limits still owed measured. They are part of the story: a song's
  story is made (and the game can start on it) only once every scene has
  both models' Gaussians and their limits; meanwhile its queue row spins
  and says the step ("InfiniSplat's 3D, scene 2 of 7…", "measuring its
  3D's limits…"), or that its 3D waits its turn. A model that fails on a
  song, or is not there (setup did not get it), leaves the story not made
  now, said why, and tried again later. Until a scene's are read the game
  shows its loading screen (below).
- InfiniSplat runs Depth Pro on the picture (resized to 1536 × 1152, its
  aspect not kept), picks 1.5 million points on the surface its depth
  makes, and makes a Gaussian at each from DINOv3's features and a small
  encoder's; those far from their 16 nearest neighbours (floaters) are
  dropped. Its weights take 3.8 GB on the card, its largest plan 3.3 GB
  more (Depth Pro's head is made a quarter at a time to keep it so).
- in Karaoke mode, `b` switches the backdrop between SHARP's Gaussians
  and InfiniSplat's, at once; a caption in the top left corner says
  which shows (and how far the scene is zoomed in), for two seconds after
  each press, then fades out (clear of the score top right). SHARP's and
  InfiniSplat's Gaussians stop at the picture's edge, so a scene is
  zoomed in as far as it takes (up to 4×) to keep the camera's move
  inside them: the frame never sees past them.
- while the scene showing has no Gaussians drawn yet (the story not
  ready, none made for the scene, still being read, or the card not
  ready), the game shows a loading screen: the song's cover filling the
  window, calm and still, and on a felt card its title, its artist and
  what it waits for. It stays a second at the least and fades into the
  scene in half a second once the scene is drawn. The song never waits
  for it: Shift+Start plays at once, Start's countdown runs over it, and
  a seek into a scene not read yet brings it back.

### A song's moods

Every song in the karaoke story's rounds gets a mood profile over time,
heard by CLAP2-S (`laion/clap2-small-audioxl-s1B` by LAION, 104 million
parameters, Apache License 2.0, as its model card states), an audio and
text model trained to put a sound and a sentence about it near each
other (`work/moods/`):

- setup gets its OpenCLIP checkpoint (`clap2-small.safetensors`, about
  416 MB) from its authors' repository at a fixed revision, checked
  against its SHA-256, into the models folder where there is a GPU.
- its audio tower is our own Rust on the GPU (`jodel_gpu::clap`, the
  vision networks' kernels, tensor cores where the card has them), held
  to OpenCLIP's embeddings in `gpu/tests/suite/clap.rs` (cosine 0.99999998 and
  better on tensor cores, 1.0000000 in f32). It hears the song's kept stems
  summed (its file where there are none) at 32 kHz, in windows of 10 s
  every 5 s, the last ending where the song does: 8 windows a turn,
  about 0.3 s on the card for a four-minute song, a second or two more to
  make the windows' mel patches on the CPU.
- each window's embedding is scored against 60 mood words, MTG-Jamendo's
  56 moods and themes and aggressive, euphoric, mysterious and scary: a
  word's cosine with the mean of four captions about it ("Calm music.",
  "This is a calm song.", "A piece of music with a calm mood.", "A
  recording of calm music."). Two axes are each the cosine with three
  captions of their high pole less that with three of their low one:
  energy (intense, aggressive, fast against calm, soft, relaxed) and
  brightness (happy, uplifting against sad, dark, melancholic). The table
  of them (`work/moods/words.txt`) is made by our own text tower on the CPU
  (`cargo run --release -p jodeldiplom --example clap_words -- CLAP_DIR
  SONG_FOLDER...`), with each word's mean cosine and each axis's mean and
  spread over the songs given (47, 2,429 windows): a word ranks by how far
  it lifts over its mean, an axis reads -1 to 1 against music on average.
- the moods are the first step of a round, before any language model:
  one turn of the moods model for every song looked at, then it gives the
  card back. They are kept in the song's folder (`moods.txt`, the
  `moods` piece: each window's start, its scores and its embedding in
  half floats), with the model's log beside them (`moods.model.txt`).
  Kept moods scored by another table are scored again from their
  embeddings when read; a new version of how they are heard makes them
  again.
- the preparation view draws them as they are heard and says the word
  that fits best ("It feels dreamy"); the Story tab's last view shows the
  whole song's (below); `cargo run --release -p jodeldiplom --example
  song_moods -- SONG_FOLDER...` prints each section's energy, brightness
  and best five words.

## Folders and setup

The player keeps two folders (`store/dirs.rs`):

| Folder | What | Where |
|---|---|---|
| Settings | `config.toml`, the session and the saved queues, the karaoke recordings, the record of a data move under way | fixed: `%APPDATA%\Jodeldiplom`, `~/Library/Application Support/Jodeldiplom`, `~/.config/Jodeldiplom` (`$XDG_CONFIG_HOME`); with `--config FILE`, that file's folder |
| Data | what the player makes or gets and could make again: `models` (the models setup gets: the speech models, the story scenes' depth and, under `story`, karaoke story mode's) and `songs`, a folder a song (see below); and the user's own: `scores.txt` (the best scores sung, a line a song: its points, words hit, words scored and key), `themes` (your themes, a folder each, layered over the built-in ones a file at a time: each theme's `theme.toml`, the jingle each event plays, `events.toml`, and the instruments it swaps, `swaps.toml`; see `docs/themes.md`), `instruments` (your instruments: the built-in ones edited on the Synth tab and your own, `instruments/<instrument>.txt`, its layers in it), `jingles` (your jingles: the built-in ones edited on the Sequencer tab and your own, `jingles/<jingle>.toml`; `docs/jingles.md`; what older versions kept, `sounds/`, the themes' `sounds.toml`, `moments/` and `instruments/`, is taken into these once, at the start), `looks`, and `comparisons` where the alignment benchmark put a comparison pack there (`docs/alignment-benchmark.md`) | `Jodeldiplom Data` in a folder of your choice (the settings row Data folder, `data_folder` in the file); by default in `%LOCALAPPDATA%`, `~/Library/Application Support`, `~/.local/share` (`$XDG_DATA_HOME`) |

**A song's folder.** Everything kept about a song is in one folder,
`songs/ab/cd/abcd…`, named by the song's key: the 128-bit xxh3 of the
whole file's bytes, split as git splits its objects. A song moved or
renamed, or its disk under another letter, keeps its folder; a song whose
bytes change (its tags saved again) is another song, with another folder,
and is made again. Derived files are content-addressed and tracked by
piece manifests (`store/pieces/`, listed in `docs/song-pieces.md`):
`beats.<hash>.txt` and `beats.<hash>.wave` (the beat analysis and
waveforms), `stems.<hash>.bin` (the stems kept) and
`stems.outlines.<hash>.txt`, `lyrics.<hash>.lrc`, `lyrics.none`,
`lyrics.timed.<hash>.lrc`, `lyrics.edited.<hash>.lrc` (the words found,
none found, our timings of them and of edits), `lyric-edits.txt` (the
lyrics confirmed by hand, saved or audited: every word's text and times,
words moved, words not to be sung, the voice's level over them, what was
heard and the aligner's timing apart; the user's own; copies set aside as
`lyric-edits.<aside>.txt`), `voice-evidence.<hash>.bin` (what the speech
models heard in its voice, and the voice itself, its words timed on it),
`vocal-tracks.<hash>.bin` (the Edit Mode inspector's tracks, made from
it), `alignments/*.lrc` (the aligners compared, each one's timing of the
words found), `grid.txt` (the beat grid fixed by hand on the Transition
tab; the user's own), `loudness.<hash>.txt`, `shine.<hash>.txt` (the
original singer's phrases), `look-strengths.txt` (precomputed theme look
strengths), `moods.<hash>.txt` (CLAP2-S moods), `story.<hash>.txt` with
its model log `story.model.txt` (and the one before), `scenes/` (the
scenes drawn, `scenes/scenes.<hash>.txt`, each picture's depth and heads
beside it as `<picture>.parts`, and its 3D Gaussians as `<picture>.sharp`
and `<picture>.infinisplat`), `preview.<hash>.png` (the scenes'
thumbnail for the queue, rendered ahead), and `info.txt`: the song's title, artist, album
and year exactly as its tags have them, and its length (`Length-Ms:`),
written once when the song is first prepared. A person browsing the folders
knows from it whose folder it is, and the story and its check read the song
from it rather than the music file (an `info.txt` without `Length-Ms:`, an
older player's, is written anew from the tags once). A song is checked against its key by its
file's quick fingerprint: its size and three 64 KB samples (its start,
middle and end; a file under 192 KB whole), three small reads. A song in
the queue carries its key and fingerprint: the session and the saved
queues (M3U8, which other players read too) have a line
`#JODEL:xxh3=<32 hex figures>,quick=<16 hex figures>` before each hashed
song's path, as `#EXTINF` goes before one. Reading a queue or saving one
looks at no file; when the song is first used its fingerprint is checked
(then trusted for the run): the same, its key holds; another (the file
replaced), the song is read for its key anew, and the queue saved next
carries the new one. A line without `quick` (an older player's) is read
for its key on first use. A song without a line (added anew, or a
playlist from another player) is looked up in `songs/index.txt`, which
knows a song by its path and fingerprint (not its time: a library copied
to another disk is still known). That index is only a cache that saves
time: written whole through `durable` (the first song read at once, then
at most every 10 s, and on quitting), used for a song only where its
fingerprint is what it says, and read as empty when it cannot be read
(or is of another version, or has a line amiss or cut off: said in the
trace); deleting it costs only reading songs again (`--clean-cache`
forgets it too; `--diag` shows how many songs it knows). A song not known is read once and hashed as its bytes come in; only where
its preparation's work (its analysis) runs on it are the
bytes kept, up to 512 MB, and decoded from (a larger song is hashed as it
streams by, and decoded from the disk), going with the work and dropped
when it no longer needs them: none are ever kept for a song in the queue
or between songs.

A queue shows each song's preparation at once from `songs/status-cache.bin`,
a hint of what was found made when the song was last checked (by its key,
and by the settings it was made under). The hint only shows: nothing is
started or skipped on it. A checker on its own thread looks at each song's
pieces (their manifests and lengths, the same rule each worker keeps for
"done"), the song playing or about to first, then the ones in view, then the
rest of the queue; only what it finds is written to the cache (whole, on a
thread of its own, through `durable`), and only then is a song's owed work
sent to the workers. A piece a reader finds broken (it does not decode) is
removed alone and made again, once a run; a file that cannot be read now is
left as it is and checked again shortly. Karaoke on a song shown made but not
checked yet waits for its check up to 5 s, then goes by the hint. The cache
is as disposable as the index: unreadable, of another version or of another
index, it is read as empty, and `--clean-cache` forgets it.

Both are decided once, when the player starts, and every part of it is
given them: a player started with `--config FILE` keeps its session,
queues and move record beside that file and its data where that
file says, and touches nothing of the usual player's.

**Data folder** (the settings' last row) opens a folder list: `enter` or
`→` opens a folder, `backspace` or `←` goes up (to the drives on Windows),
and the first row, **move the data folder here**, chooses the folder shown;
the data folder is made in it (or taken, if it is there already). Then
everything in the old one moves there (`store/mover.rs`), with a bar on the row:

- The move is written down first (`moving.txt` in the settings folder),
  then each file goes over alone: renamed where both are on one disk, else
  copied beside where it goes, made durable, checked whole, renamed to its
  name, and only then removed where it was. Interrupted (the player quit,
  the system rebooted), the next start finds the record and goes on;
  nothing is lost and nothing done twice. A file already where it goes is
  the newer, and the old copy goes.
- A model setup has checked keeps its stamp in `checked.txt` (see Setup):
  just before it lands where it goes, its stamp there (its checksum and
  length, when it was written there, its new path) is noted in the record,
  and once it has landed the stamp is kept, so the next start hashes
  nothing that only moved. A stamp is kept only for a file there whole as
  noted (never for a copy cut short or not yet renamed to its name), and
  one noted before an interruption is kept, where its file landed, when
  the next start goes on.
- A full disk stops the move with what is left, said on the settings page;
  `enter` on the row goes on. A file held open (Windows) is left for a
  later pass.
- While it moves, the player writes into the new folder and reads what has
  not come over yet where it still is: nothing is analysed, separated,
  timed or taken apart again, and the best scores load. That the copy
  already in the new folder is the newer holds because what the player
  writes there is either made afresh (an analysis, lyrics, a story) or,
  for a file it adds to, made from what it read through the move: the
  best scores are written with every best the file held, wherever it
  was, so a best sung mid-move keeps all the earlier ones. A file the
  player removes goes from both folders, so an old copy never comes over.

**Setup.** The player requires a graphics card with at least 8 GB of
video memory (checked at startup before opening the window,
`gui::check_gpu`). Most of what the player needs is inside it; some models
are too big for that: the speech model that times karaoke's words
(`wav2vec2-base-960h`, 378 MB), the speech recogniser that checks fetched
lyrics belong to the song (Qwen3-ASR-1.7B, packed at 5 bits, its head at
4, to 1.49 GB), karaoke story mode's depth model for its scenes (137 MB),
the mood model (CLAP2-S), the 3D scene makers (SHARP and InfiniSplat),
and the story's models (14.4 GB): its language model, Gemma 4 E4B-it at 4 bits (Unsloth's
Q4_K_M GGUF, 4.98 GB), and its image model, FLUX.2 [klein] 4B at 8 bits
(4.07 GB) with its house style (Jodeldiplom's felt-and-clay LoRA, 46 MB),
its VAE and settings (168 MB) and its text encoder Qwen3-4B
at 8 bits with the tokenizer (5.2 GB). Every file's name, length and
SHA-256 is built in, each downloaded from its repository at a fixed
revision, the house style from a release of Jodeldiplom's
(`setup/manifest.rs`, `work/story_models.rs`). The story's models are
kept as published, under `story` in `models`, each image model in a folder
of its own with its files at the paths its repository has them:

```text
story/gemma-4-E4B-it-Q4_K_M.gguf     unsloth/gemma-4-E4B-it-GGUF
story/flux2-klein-4b-fp8/            black-forest-labs/FLUX.2-klein-4b-fp8: flux-2-klein-4b-fp8.safetensors
story/felt-flux2-klein-4b.safetensors lloesche/jodeldiplom, release felt-flux2-klein-4b-1
story/flux2-klein-4b/                black-forest-labs/FLUX.2-klein-4B: model_index.json,
                                     scheduler/scheduler_config.json, transformer/config.json,
                                     vae/config.json, vae/diffusion_pytorch_model.safetensors
story/qwen3-4b-fp8/                  Qwen/Qwen3-4B-FP8: config.json, model.safetensors.index.json,
                                     model-00001-of-00002.safetensors, model-00002-of-00002.safetensors,
                                     vocab.json, merges.txt, tokenizer_config.json
```

At every start the player looks for them in `models` beside its executable
(or a macOS app's `Contents/Resources/models`), then in the data folder's
`models` (a model's folder whole in one of them); a file is taken once it
passed its check: a download matched its built-in checksum, the packed
recogniser (made here, so no checksum pins it) read back whole as the
player reads it (its format's version and hash, every tensor at its kind
and shape, its vocabulary); hashed or read the first time, a stamp of its length and
date in `checked.txt` sparing later starts the hashing: a start only stats
each file, a few milliseconds for all of them; a move of the data folder
carries the stamps over with the models). A file missing, or of
another length (a download cut off, a file cut short), is got again alone;
one changed since it was stamped is hashed again, and got again where it
is wrong. A download cut off goes on where it stopped, however long ago
(its `.partial` is kept: the bytes in it hashed again, the rest asked for);
that is safe because the whole is checked against the built-in checksum,
and a file that is not it starts afresh. A source that sends another file
than the one built in is said so. With all of them there, it never goes
online for them. While the player runs, a model that cannot be read (gone,
or not read as its format) is checked again (hashed, or read back) in the
background, one model at a time. Nothing is downloaded while the player
runs: one missing or damaged is said on the status line (its wrong files
in the data folder removed) and left until the next start, whose setup
gets it again; one whole is left (the fault was not its file's).

The window comes up at once on the setup screen, at every start: while the
graphics card is chosen and the files looked for, then the session read and
the sound device opened, it says so, step by step; the player shows once it
has started. When files are missing, getting them comes first on that
screen, and cannot be skipped: each step says what it does and why
(downloading the word-timing model; downloading the recogniser's
checkpoint with its vocabulary and tokenizer; packing it at 5 bits, its
head at 4, with the calibration built in, then reading the packed file
back to check it is whole (one of an older player's format, or not whole,
is packed again from a fresh download); removing the download; downloading
the depth model, the 3D scene makers, the mood model, the story's language
model, each of the image model's folders and its house style in a step
of its own; of a folder only the files not there and right yet), with a
bar for the step (its MB and speed, the time left) and one for the whole.
A list of more than eight steps shows the last one done, the one under way
and the next four, those before and after folded into a line each, so that
the buttons stay in sight.
Before downloading it checks the disk has room, before packing that the
computer has the memory (about 7.5 GB). A failure says what went wrong and
what to do, with **Try again** (`enter`) and **Quit** (`q`): a part
downloaded whole is kept. The speech models take about 45 s on a fast
line; the story's 14.4 GB took 22 min on one (the language model and the
image model at about 100 MB/s, the text encoder's server at 4.5 MB/s). To spare a computer
the downloads, put the `models` folder beside the executable.

## Screen
One list pane with **Browser / Queue / Transition / Karaoke / Mixer /
Synth / Sequencer / Themes / Shader / Story** tabs on its top edge (click one or
press `tab`, which goes round all ten in that order, `shift+tab` the other way round; the queue's tab
carries its length); the browser shows where it
is above its rows, and the filter line at their foot. The command
palette (`:`) opens over everything, the window dimmed under it: a click
on a command runs it, a click beside it closes it. The right column has
the cover and under it, in line with it, the title, the artist and the
album; what the file is (the status light, `PCM`) beside the tempo and
key, a metronome before them lit on each beat; and the signal path as
tags joined by arrows, for example `file 48 → DAC`.
The output device is opened once, as the player starts, shared, through
the system's mixer: other applications play beside it, and a call's
screen share or "share sound" hears the music and the karaoke. It runs at
the rate the system runs the device at (set in the system's sound
settings, Audio MIDI Setup on macOS; 48 kHz as a rule), in the system's
mix format (32-bit float as a rule), and stays open until the player
quits: songs, stems, the preview and the game's sounds are all played at
it, so nothing is ever cut short by the device opening again between
songs, and the echo canceller keeps what it has learnt of the room. When
the system starts running the device at another rate (its format changed
in the sound settings), the song playing stops and the next one played
is routed to the new rate. A file at that rate plays as it is; any other
is resampled and the path shows the step in the
warning colour, for example `file 44.1 → resample 48 (160/147) → DAC`
(with headroom: `resample 48 (160/147, -1 dB)`); samples the resampler had
to clip are counted there too. The path says nothing of bit-perfection:
after the device's name comes the system's mixer, which may resample and
sets the volume. A lossy file plays 1.5 dB down (or the headroom
setting's, when more), as its decoded signal goes over full scale where a
loud master was near it: `file 44.1 decoded from MP3 (-1.5 dB)`. Its
path ends with what it was decoded from, for example `file 44.1 → DAC,
decoded from MP3`, and the status light names the codec and its bit rate
(`○ MP3 320 kbps · lossy`). Lossy files play gapless (encoder delay and
padding trimmed).
The right column's width is set by the window's alone (a third of a wide
one), so it stays put from track to track; where the path does not fit
it wraps before a `→` step or before what follows the device (`decoded
from MP3`), never inside a tag. Long titles, artists and albums end in
`…`. The title, artist
and album are links (underlined under the pointer): the title and the album show the track in its folder, the artist
the folder above it with the album selected (`T`, `B`, `R`).
At the bottom, the bar: the spectrum of what is heard (the mix the device plays,
the preview and its fades too, at the DAC's clock), a curve over a faint
grid with the level in dB on the left and the frequency under it; the
seek bar between the time heard and the length (press it and drag: the
pointer moves it from anywhere, and it seeks where it is let go of); the
transport buttons, the stems' switches, the message, and
the settings and the help. The wheel over it scrolls the list.
Clicking the cover (or `f`) opens Now playing: the cover as large as the
window holds it, with the title, artist and album (links, as in the right
column), the file's format and rate, the status light's word and the
tempo over its bottom; `esc`, a click elsewhere or `f` returns. Clicking
the device name opens its setting. `,` (or the button) opens the
settings, in sections (output, tempo and beats, stems, next track,
karaoke, data):
each row says what it is set to, with a switch, a check or a choice of a
few to click, and a click on a row does what `enter` does on it. The
output device (with what it takes: the rate the system runs it at and its
format) and the headroom (for what is resampled) come first. The device's rate is not a
setting of the player's: the system's sound settings set it, and a file
at another rate is resampled to it. A settings file from before, with a
`rate."<id>"` or a `resample` line, says once that it is an unknown
setting, and is written again without it.
Another device chosen opens it, the queue and the place carried over. The changes show at once and are saved at once; the engine gets them 400 ms after the last one, so stepping through
values reroutes the track once, without a break. A change never
stops playback: when the track has no route with the new settings, or its
new output does not open, it keeps playing as it was and a message says
so.

A setting that moves the track playing to another route (resampling,
the headroom) does so without a break, about half a second later (the new
route is decoded ahead and takes over at an exact frame, crossfaded over
20 ms). Below 72 columns the right column becomes a two-line summary; below
18 rows the spectrum goes.

`alt+↑` and `alt+↓` move the player's own volume a step of 1 dB, never
above 0 dB (also the palette's "Volume: up / down", and `↑` `↓` or the
wheel on the Mixer tab's master), and say where it is: the master's gain,
over everything the desk plays (the song, the preview, the game's
sounds), on every system. The system's volume is the system's: its keys
and sliders.

The stems of the track playing can be switched on and off: `alt+1`
drums, `alt+2` bass, `alt+3` vocals, `alt+4` other, `alt+0` all on (`option` on a Mac; also the palette's "Stems: …"
commands, and the `drums` `bass` `vocals` `other` buttons
after the transport buttons, `D B V O` where the row is short; a stem
that is off is crossed out). Each stem is a strip of the Mixer tab inside
the player's (below), and these keys mute its strip or unmute it; `alt+0`
puts every stem's strip back as it starts (unmuted, 0 dB, not soloed).
With every stem's strip as it starts the file plays as it is; with
one touched the desk plays the stems in place of the file (a 10 ms
crossfade, the stems being the same music). A stem switched is heard within the
device's buffer: the stems are read beside the file from the kept
`StemFile` on disk (separated ahead of playback in background preparation;
never separated live at runtime) while a stem's strip is touched or the
Mixer, Karaoke or Transition tab shows (elsewhere none are read, so the
processor rests). A single prepare-before-play gate (`core::play_gate`)
holds playback until a song's active preparation finishes, moving it to
the front of preparation with a status line saying what is left (its
lyrics are timed right after the step under way, and a story
round under way gives way to it once its lyrics are settled, keeping what
it made; browser preview bypasses the gate so browsing stays instant).
With the Stem switching setting at **on the next bar** (the default) a key's change
lands on the first beat of a bar of the playing track, to the frame: the
first bar at least 0.1 s ahead, during a transition too, and the message
says which bar; pressed
again before that bar, the change is taken back. The bar is held to when
it is heard: looping a bar, the change comes at the loop's end. Where the
playing track's bars are not known (the tempo off, the analysis not in
yet), and at **instantly**, the change is at once. The strips stay as
they are for the next tracks and seeks; nothing of the desk is kept, so
the player always starts with the file as it is. If the stems fail, the
track goes on as its file whatever the strips say, and a message says so.

Under the status light is the tempo of the track playing:
- `♩ 128 BPM` when it is steady;
- `♩ 98 BPM · 92–104` when it varies (the tempo where it is playing, then
  the range);
- `♩ … BPM` while it is analysed;
- `♩ – BPM` where the beat is unclear.

After the tempo comes the key, as its name and its place on the Camelot
wheel (`· E major (12B)`), the same on the Transition tab's header and
the Karaoke tab. It is heard from the first ten minutes of the track
([`jodel_rhythm::key`](../rhythm#the-key-key)); a key in the file's tags
(`INITIALKEY`, ID3's `TKEY`) is taken instead.

The `♩` lights up on every beat where the beat is clear, in the accent
colour on the first beat of a bar. The beats of the track playing and the
next two are analysed in the background with [`jodel-rhythm`](../rhythm),
in about 1.5 s per four-minute track with spectral flux alone and 4.5 s
with the network too; with stems separated on the GPU (through
[`jodel-gpu`](../gpu)), about 10 s on an RTX 5080. At start the player only
asks which GPU there is; the separator is set up the first time stems run. The results are kept in
the song's folder in the data folder (see Folders and setup below; one small text file, the
choice of methods and stems in it, recomputed when the file, the analysis or the choice
changes), so a
track is analysed once. `M` (palette: "Tempo and beat pulse on / off")
turns all of this off and on; it is saved as `bpm` in the settings file,
and while it is off nothing is analysed.

After those, the whole queue is got ready in the background, from the
track playing to the end and then from the start: each track analysed
(beats, bars, stems and waveforms, the stems' audio kept) and its lyrics
looked up and, with the speech model there, timed word by word, all into
the caches, so the Transition and Karaoke tabs have them at once when it comes
up, and playing it on stems separates nothing. In the queue, left of
each track's format, seven icons are grey until the track has that thing
and light up once it has, in the order the work finds them, so they
light one after the other as the queue is got ready: `♯` its key (found
as soon as the file is decoded), `▥` its stems (separated alongside, on
the GPU), `♩` its tempo (decided last, from the beats and the stems),
`¶` its lyrics (looked up and timed alongside, by another worker; a song
no source has lyrics for is heard from its voice instead, once a run, and
the icon lights once it is), `§`, an open book, its karaoke story (the
plan of its scenes the language model writes) and `▣`, a framed
landscape, its pictures (each scene drawn and taken apart in the
background, by the GPU's models in turn; the game's backdrop) and `◈`, a
cube, its scenes in 3D (every scene's Gaussians by each maker, SHARP's
first, made after the pictures). Under the
pointer each icon shows what is known: the key (`Key: D major (10B)`) and
the tempo (`124.4 BPM`) in a line; the rough outlines of the four stems,
a row each (vocals, drums, bass, other: each stem's loudness at 300
points, made once from the levels its waveform keeps and kept in the
song's folder as `stems.outlines.txt`, about 2.5 kB; `…` until they are
read); where the lyrics came from, how their words were timed and how
well they fit the song; the story's scenes in its plan's words, each cut
short; its pictures small, four a row (read once, when the story is
made, and sent to the GPU once); how many of its scenes each model has
made in 3D and of those how many have their limits measured (how far
karaoke's camera may move in each: `3D by SHARP: 12 of 14 scenes, limits of
12`, then each scene's limits), lit once every scene has every model's,
limits and all. A step's last icon (the tempo, the lyrics, the pictures)
lights only once that step is done, so with every
icon lit nothing is left
to do for the track. They show where the row has room for its title too. Left of its number, a
spinner turns while work on the track is on (its analysis, its lyrics
looked up or timed) and a dot shows while some is still to come. What is in the cache is handed over at once
when it is wanted, even while another track is being analysed.

Getting a song ready takes a while, so the queue shows what the work is
really doing, never more than it found. Beside a row's spinner a short
caption says the step under way ("finding the beat…", "taking the song
apart…", "looking up the words…", "planning the story…", "thinking…"
(the language model, before it writes the plan), "drawing scene
4 of 23…") and, for a moment, what it found ("123 BPM ✓", "scene 4 of 23
✓"); the Karaoke tab and Karaoke mode say the same of a song they wait
for. With that song selected, the right column becomes its preparation:
each step with what it does or found, and in the cover's place the latest
result big: the beat's ticks coming in over a stretch of the song's
waveform and pulsing as a play head passes them, the key's chord on a
keyboard, the four stems' lanes filling chunk by chunk as they are
separated, the words lit in time as they will be sung. While its story is
made, it is built on the song's cover: its words typed out over the cover
darkened as the language model writes them, then its scenes taking the
cover's place tile by tile as they are drawn; once it is made, the cover
itself again. With
no music playing, each result found sounds a soft pluck from the game's
synth; while a track or a preview plays, nothing. The view rests when
nothing changes, and goes once the song is ready: a ready song selected
shows its cover alone (the song playing, its cover and text as ever).

The settings (`,`) choose how beats are found, below the engine's rows:

| Row | What it does |
|---|---|
| Tempo and beats | the same switch as `M` |
| Beat voting | on: the checked methods vote on one beat grid; off: one method decides |
| Spectral flux | onsets through two trackers; `[x]` / `[ ]` while voting, `(●)` / `( )` without |
| Beat This! network | our own inference of a neural network that knows tempo levels, on the GPU (no CPU fallback); the same marks |
| Stems | on: the meter's cues listen to stems (bass, drums, other, vocals) separated on the GPU, and the drum stem's flux votes where the drums play; off: the cues listen to the mix |
| Stem switching | on the next bar: `alt+1` to `alt+4` (and the stem buttons) are heard from a bar's first beat; instantly: as the key is pressed (above) |
| Next track (N) | what `N` does: cut, the next track starting at once, or mix into it, beat-matched; `X` switches it too |
| Its transition | the preset `N` mixes by: the Transition tab's as it is set (the default), or one of its own (fade, drums first, bass swap, vocals last) |
| Data folder | where the models, analyses, stems and lyrics are kept: `enter` opens a folder list to move them into another folder (see Folders and setup); while they move, a bar |

While voting, at least one method stays checked. Without voting the
methods are a choice of one, and the checked ones are kept for when voting
comes back. Both methods voting is the default and the surest; flux alone
is the fastest, but often reads rock and hip-hop at twice their tempo.
Stems are on by default where there is a GPU; if the GPU fails on a
track, that track's cues listen to the mix and a message says so.

Keys: `?` shows them all, `:` runs any command by name; both are generated
from the one keymap table (`src/core/keymap/table.rs`). On the help, `/` searches
it: only the keys whose name or text contain what you type stay, under
their section's title (`volume` leaves `alt+↑` and `alt+↓`); `enter` keeps
the search, `esc` clears it, and a second `esc` leaves. `space` play/pause, `←→`
seek, `shift+←→` previous/next track, `↑↓` move, `enter` opens a folder and
queues a file or playlist (the queue is never replaced by it),
`shift+enter` queues one and plays it at once (on a folder: queues it all),
`alt+enter` plays a file with its whole folder (or a folder or playlist)
in place of the queue; a double click does what `enter` does (opens a
folder, queues a file or playlist, plays a queue row), a right click
queues. `backspace` goes up (on Windows a drive's root has the list of
drives above it), `/` filters the folder as you
type; `enter` then goes to the folder, file or drive typed (`D:`,
`..\Other`, `~/Music`) if it exists, and otherwise searches every
subfolder for it. `ctrl+v` (`cmd+v` on a Mac) pastes the clipboard's
text into the filter or the palette; on the list it opens the filter with
it, so a copied path is one `enter` away. Line breaks and tabs in what is
pasted become spaces. `tab` always goes to the next tab, `shift+tab` to the one before. `N`/`P` next/previous (`X`: whether
`N` cuts or mixes into the next track, below), `T`/`B`/`R`
go to the playing track, its album or its artist folder, `Q` or `ctrl+c`
quit.

`ctrl+z` undoes the last change on the tab shown, `ctrl+shift+z` (or
`ctrl+y`) redoes it; on a Mac `cmd` in place of `ctrl`. Each tab keeps
its own history, in order, across everything it edits: on the Synth tab
change Bell, then Pluck, and `ctrl+z` twice undoes Pluck, then selects
Bell and undoes it. One drag of a slider or a note, or a key held, is one
step; selecting something is never a step, but an undo selects what it
puts back. Saving does not clear the history, and Discard edits and As
built are steps too (only the edits come back: a file As built took away
stays away until it is saved again). The history is in memory, up to 200
steps a tab; it follows renames, and forgets what was deleted. Save as
drops the edits it copies at once (`ctrl+z` brings them back, should the
copy fail to be written). The Synth, Sequencer and Shader tabs keep one,
and so do the queue and Karaoke mode's Edit Mode (below); elsewhere the keys say so. While a text is typed (a search, a name)
`ctrl+z` is no undo, and while a drag is held it waits until you let go.

Holding `ctrl` in the browser previews, as tuning a radio: once it has
been held alone for 0.3 s (so `ctrl+s`, `ctrl+l`, `ctrl+v` and `ctrl+c`
do what they do and preview nothing) the file selected plays from a third
of its length (its start when the length is not known), fading in from
its first sound while the song playing fades out under it (0.2 s, equal
power) and runs on unheard. While `ctrl` stays down, `↑↓`,
`pgup`/`pgdn`, `home`/`end`, a click, the wheel and the pointer over a row
select another file, which crossfades in from its third in turn; a
folder selected is silence. Fast moves never pile up: only the file
selected last is opened. Releasing `ctrl` fades the preview out and the
song back in where it has got to (a song paused stays paused). Each file
plays on a player of its own, a guest on the mixer that holds the device,
at its format (resampled when it must be); each crossfade starts both its
sides on the frame of the new file's first sound, on the mixer's clock.
The song's player, its queue and its place in it are not touched; `ctrl+enter` does what `enter` does (queues the file)
and ends the preview, as any other key or click does first. The status
line says `Preview: <title> from a third in · release Ctrl to go back`
meanwhile.

In the browser and the queue, typing jumps to names as in a file explorer:
lowercase letters, digits and other name characters select the first name
(as shown, the title once read) starting with what you type (a pause of a
second starts over; the same letter again moves to the next such name).
While a name is being typed, `space` is part of it (`02 b`); otherwise it
plays and pauses. Any other key or click, and opening or leaving a folder,
starts the next name afresh.
Lowercase letters never run commands there; commands use capitals (`Q`,
`N`, `P`, `S`, `F`, `T`, `B`, `R`, `M`, `G`, `X`, `J`, `K`) and the other keys.
The Transition tab has no names to type, so its transition keys are lowercase.

In the queue, `del` or `backspace` takes the selected track out (the one
playing gives way to the next), and `K` / `J` (or `shift+↑` / `shift+↓`)
move it up and down, as does dragging it with the mouse; playback goes on
as it was, a transition whose next track changes is called off.
`ctrl+z` undoes the last change to the queue, `ctrl+shift+z` (`ctrl+y`)
redoes it, from the Queue tab or the browser alike (they share the pane,
and what the browser queues is a change to the queue): a track taken out,
moved (one drag, or a key held, is one step), queued (a file, a folder, a
playlist) or the queue replaced. Undo never touches playback: the song
playing plays on where it is, the songs played stay before it, and a song
that was still to come is to come again, right after the song playing if
its place has been played since, so a track taken out by mistake and put
back is heard. The selection goes to the first row that changed.
`ctrl+s` saves the queue as a playlist (M3U8, which other players read)
among the saved queues, named after its first album and its length
(`Evolve – 12 tracks`); `ctrl+l` shows them in the browser, where `enter`
queues one and `alt+enter` plays it in place of the queue. Any `.m3u` or
`.m3u8` in the browser works the same way.

The session comes back at the next start: the queue (with the track that
was playing, or the row selected in it, selected; nothing plays) and the
browser's folder and row (unless a folder or file is given). It is saved a
couple of seconds after it changes and on quitting, as `session.m3u8`
in the settings folder; the saved queues are in `queues` there. Both are
plain M3U8 playlists; a song hashed has the line
`#JODEL:xxh3=<32 hex figures>,quick=<16 hex figures>` (its key and its
file's fingerprint, see Folders and setup) before its path, which other
players pass over; reading the queue back looks at no file, and the key
is checked against the file's fingerprint when the song is first used.

### The Transition tab

**Transition** takes the whole width above the transport bar, with no cover,
track text or spectrum, on a panel under the tabs. It shows the track
playing (**Now**) and below it the next one in the queue (**Next**), each
with:

- **a header:** the block's name (in the accent, with a mark, on the track
  the keys move), the title, and its facts as chips at the right: the
  tempo, the key, the bar the cursor is in (`bar 23 / 96`), `no stems`,
  `grid fixed by hand` where it was, and on the playing track the
  transition set up (below: its preset and tempo mode, `armed` or `mixing`
  lit, what to do next, the next track's tempo and the glide); in a narrow
  window the facts that matter least go first;
- **an overview:** the whole track in one row, with the playhead, the
  span the lanes below show (the rest of the track shaded, when they show
  less than all of it), and the selection;
- **a ruler:** the bar numbers (in the window, each starts at its bar's
  line, to the pixel, so they scroll with the waveforms), with the cursor
  as `▼` and the track's transition cue as `◆` in front of its number;
- **the lanes:** `song`, and with stems `drums`, `bass`, `other` and
  `vocals`, each labelled by a small tag in its colour (lit while its fade
  is edited), as tall as both tracks fit (18 to 64 points a lane; the next
  track's block only where it fits with 18). Bars start where a lane is shaded (a line in the
  window), the selection is tinted, the playhead is the accent colour,
  stretches where the beat is unclear are dimmer, and a stem turned off
  (`alt+1` to `alt+4`) is grey. The `vocals` lane carries the song's
  lyrics across its middle once they are timed (see Karaoke): each word
  where it is sung, each letter in the cell where the aligner heard it and
  a line where a sound is held (`Mi───ster`, `go────`; a word whose letters
  were not heard spread by syllables), the word heard now in the accent
  colour; where words crowd (zoomed out) those with no room are left out,
  and the words are laid out from the song's start, so scrolling never
  moves them. `L` turns them off and on (`transition_lyrics`); `z`, or the
  `fit lyrics` button at the right of the tab's footer, zooms the
  track selected (`↑` `↓`) to the widest zoom that leaves out none of its
  words; the other track keeps its zoom.

The waveforms come from the beat analysis, so the Transition tab needs the tempo
on (`M`). The stem lanes need stems (a GPU and the Stems setting); without
them there is the song lane alone. The lanes measure the peak and RMS of
each 10 ms, on a scale from −60 dBFS to full scale.

The window paints every lane and bar numbers once, in tiles, and shows
them from there (on the GPU, or by the processor without one): while the
playing track's view follows the playhead it scrolls them at every refresh
of the display by itself, a view moved by hand shows the tiles it already
has, and a mark that moves (the cursor going along, a cue, the fades)
paints only the tiles it is in.
On the developer's machine the Transition tab goes by at about 130 frames a
second on 12 % of a core.

Both tracks show the same span of time, so their tempi compare at a glance:
1, 2, 4, 8, 16 (to start with), 32 or 64 bars of the playing track, or both
tracks whole. The playing track's lanes follow what is heard (it sits a
third from the left) until the cursor moves; `.` follows again. The next
track's start at its first bar; while a transition is armed or mixing, they
follow the next track too, with its playhead (once it is heard) right
under the playing one's. When the next track takes over, its block slides
up into the playing track's place, and the one after it comes in below.

| Key | Transition tab |
|---|---|
| `↑` `↓` | the playing track / the next one |
| `←` `→` | the cursor a bar back / on (`alt`: a beat) |
| `shift+←` `shift+→` | select bars back / on |
| `pgup` `pgdn` | eight bars |
| `+` `-` | zoom in / out |
| `z` | the track selected to the widest zoom that leaves out no word of its lyrics |
| `enter` | the transition's cue on this track: the bars selected, else eight from the cursor's bar (playback stays as it is) |
| `.` | follow the playhead again |
| `L` | the lyrics on the vocals lane off/on |
| `1` … `9` | when the bar heard ends, jump to a bar's start: `5` the bar heard (it plays once more), `6` the next, `7` the one after, `4` the one before, … |
| `shift+1` … `9` | the same at once (`shift+5`: the bar heard starts again) |
| `[` `]` | the bars start a beat earlier / later |
| `{` `}` | every beat 5 ms earlier / later |
| `<` `>` | half / double the tempo |
| `D` | a bar starts on the cursor's beat (bars of four from there) |
| `U` | undo the grid fixes: the beats as the analysis found them |
| `p` | a transition: the next preset (named in the header; its fades show on the tracks cued) |
| `m` | a transition: varispeed / time-stretch |
| `r` | a transition's beats paired by the tempi, 1:1, 2:1 (the next track at half tempo), 1:2 (at double) |
| `e` | a transition: edit its fades (below) |
| `g` | arm the transition at the two cues, or call it off (not once it is mixing: it plays to its end) |
| `esc` | stop editing, else clear the selection, else call off a transition armed, else clear this track's cue (it never leaves the tab: `tab` does) |

A bar jump is heard some 30–60 ms after the key, crossfaded over 20 ms
from the bar that would have come next, never with a gap: the engine
keeps 24 s of the playing track either side of what is heard (gigabytes
are not needed: some 20 MB at 44.1 kHz, 150 MB at 384 kHz). With a stem
off the same: the stems are made beside the file, so a jump takes them
along.
Striking `5`
again and again stutters the bar. `shift` with a digit counts on any
keyboard layout. Not while a transition is set up.

The footer shows the zoom of the track selected (or, while a fade is edited,
which and at which bar) and the main keys as key caps; those that do not
fit go from the end.

`space` still plays and pauses, and `←` `→` move the cursor here instead
of seeking (the progress bar still seeks). With the mouse, a click on a
lane puts the cursor there, a double click sets the cue there (as
`enter`), a drag selects bars (following the pointer anywhere, until it is
let go of), the wheel zooms the track under the
pointer around it (`+` `-` zoom both), a drag with
the right button moves the view (the waveform goes with the pointer; over
the overview, the span shown does), a right click (the pointer kept within
a few points) seeks to the time under it on the playing track's lanes or
overview, paused or playing (the next track's view goes there), and over
the overview the wheel scrolls and a click seeks there on the playing
track (its view following the playhead again) and moves the view there on
the next one.

#### Transitions

A transition crossfades from the playing track into the next one, stem by
stem, with the next track's beats on the playing one's. It runs between
two cues, one on each track, set with `enter`: click (or move the cursor)
in the playing track and press `enter`, the same in the next track, then
`g`. A cue covers the bars selected (drag, or `shift+←` `shift+→`), else
eight bars from the cursor's bar (while the playing track's cursor
follows the playhead, from the first bar at least 4.5 s ahead, the
soonest the engine can get the tracks ready for). The window starts at
the playing track's cue and the next track comes in at its own; where
the two cues differ in length the window lasts as long as the longer one
(a cue selected outweighs one of the default eight bars). `enter` never
moves playback. `p` goes through the presets, named in the header; their
fades show on each track once it has a cue:

| Preset | |
|---|---|
| fade | everything crosses over evenly |
| drums first | the next drums come in over the first quarter, the bass swaps on the middle bar, the other instruments cross in the second half, and the vocals swap on the last bar |
| bass swap | everything fades, but the bass swaps hard in the middle |
| vocals last | the playing track's vocals stay to the end, the next one's come in after |

`m` chooses how the tempi meet: **varispeed** plays a track faster or
slower (its pitch moves with it), **time-stretch** changes its tempo and
keeps its pitch. The tempo glides across the window: the playing track
starts it at its own tempo, the next track follows its beats, and by the
window's end the playing track is at the next one's tempo and the next
one at its own (the glide changes the speed by 30 % at most; the rest
the next track makes up after the window). It then plays as it is
again where it did before.

Where the two tempi are far apart, the beats pair two to one rather than
one to one, whichever needs the smaller change (the tempi measured from
the beats where the tracks meet): a track at 60 BPM into one at 120 is
not sped up; one of its beats falls on every other beat of the other,
and its bars on every other bar. The cursor on the faster track then
moves two bars at a time, a window covers whole bars of the slower one,
and the header shows the pairing (`next 2:1 +3.1 %`) with the glide
(`tempo 128 → 132 across the window`). `r` sets the pairing by hand
(`(set)`), round to by the tempi again.

The window is tinted on both tracks, each lane is as bright as its gain,
and a line over it draws the fade. The header says the preset, the mode,
`(edited)`, `enter sets the cues`, `g arms`, `armed` or `mixing`, and how far apart the tempi are
(`next −7.2 %`).

`e` edits the fades by hand, bar by bar, on the eight lanes (the playing
track's four stems, then the next one's):

| Key | Editing the fades |
|---|---|
| `↑` `↓` | the lane |
| `←` `→` | the bar |
| `+` `-` | the gain there a quarter up / down |
| `0` `1` | off / full there |
| `c` | a hard cut there, or a fade again |
| `esc` `e` | done (the edits stay; a preset starts afresh) |

`g` arms it, once both tracks have a cue and the playing track's has not
been heard yet: it runs when the playing track reaches its cue. While it
is armed, edits, `m` and a new cue go to the engine at once; `g` again
(or `esc`) calls it off, as do a seek and a new queue, and the cues stay
for another go. Called off inside the window, the playing track goes on
alone.
Without stems every lane is the whole track, so every preset is a
beat-matched fade. The desk mixes the two tracks: the next one plays on
an input of its own on the same strips, locked to the playing one's
frames, and the fades are the desk's automation on each. The stems'
strips act on both tracks as they are set (a stem muted stays out of
both, a fader's level goes into both fades, a stem key lands on its bar
during the mix too), and nothing jumps where the next track goes back
onto its file after the mix. The device stays at the rate the mix played
at for the tracks after it, gaplessly, until you pick a track or stop
(or a track cannot play at that rate).

The next track key (`N`, `shift+→`, `▶▶`) can mix too: `X`, anywhere,
switches what it does, **cut** (the default, as ever) or **mix**.
Mixing, `N` arms a transition into the next track from the first bar at
least 4.5 s ahead, over eight bars, in the tempo mode `m` set, by the
Transition tab's preset as it is set then (`p`, its fades as edited), or
by a preset of its own chosen in the settings' row under it, Its
transition; `N` again before it starts cuts at once, and `N` while it
mixes cuts into the next track where it is heard (the playing track
stops there, the next one plays on alone). Where it cannot (no analysis
yet, no bars), it cuts and says why. Both are saved (`skip_mix`,
`skip_preset` in the settings file) and are rows of the settings, Next
track (N) and Its transition. The Transition tab's own preset (`p`) and
tempo mode (`m`) are saved too, so the next run starts from them.

The grid fixes are kept in the song's folder (`grid.txt`), found by the
song's key like the rest: a song moved or renamed keeps its grid. They
are the user's own, never forgotten with the caches (`--clean-cache`),
so a new analysis never throws them away. The tempo, the beat pulse and the
Transition tab all use the fixed grid. The waveforms are cached with the
analysis (`beats.<hash>.wave` beside it).

### Karaoke

The Karaoke tab (`tab` to it) sets karaoke up: the voice's level (off by
default) and the microphone, saved in the settings file (`karaoke_voice`,
`karaoke_mic_device`). The Voice slider is on the faders' taper (the
Mixer tab) from −∞ up to 0 dB, the voice at its own level, and shows its
level in dB; the settings file keeps where it is along its travel, 0 to
100 % (25 %: −30 dB, 50 %: −17 dB, 75 %: −8 dB).
On the tab, as in the mode, the voice plays at its
level (a gain on the vocals' lane on the desk, over the VOCALS strip,
which stays as you set it; heard at once), so what you hear, the meter
and a recording there are as in the mode; on other tabs that lane is at
full again.
`esc` on the tab does nothing. The tab also shows the microphone, first
on the card of what it knows, with a meter of the singer and its name
taking the rest of the row (what was found of a song's lyrics is said
on its lyrics icon in the queue). No line of keys at its foot: the help
lists them (`enter` the mode, `↑` `↓` the row, `←` `→` its value, `s` sync,
`i` the next microphone). Under it, where the other tabs have the spectrum, is the
playing song's voice (its stem, as on the Transition tab's `vocals` lane) with
its words on it as they are sung, the playhead a third of the way in, each
word where it is sung. Its zoom is fixed for each song: the widest at which
no word is left out, so every word can be read (a song sung fast goes by
faster). In the window the words are two
cells tall, and the lane goes by at a frame for every refresh of the display
(60 a second where its rate is not known) on a clock eased
from the positions reported, so it moves evenly. With the GPU showing the window, the lane is painted once, in tiles 512
pixels wide, and the GPU scrolls it between frames by itself (to a share
of a pixel), the rest of the window drawn at 30 a second: following it
costs little (on the developer's machine 12 % of a core with the song
playing, from 37 %).

In the window the lane also shows the notes sung: a bar for each, on a row
a semitone apart across the song's range, the rows of its key's scale
lined faintly across the lane (the tonic's a little brighter). The pitch
is heard in the voice's stem as it is separated, by
[`jodel_rhythm::pitch`](../rhythm#the-pitch-pitch) (about 1.5 s a song on
the processor), and kept with the track's waveforms. A note is the median
of the frames around it the network is sure of, to the nearest semitone.

The microphone (the system's default input, or the one chosen: from the
list its name opens on the tab and on the Mixer tab's strip, listed
afresh each time it opens, or the next one with `i`; kept in the
settings) is open while the tab or the mode shows (and on the Mixer tab
while its strip is selected), to hear the singer: it is never played.
Nothing of it reaches the speakers, so what plays is exactly what it
would be without it, and nothing can feed back. It sees what the device
plays (a tap at the output's last step that only reads), so the music's
echo can be taken out of what it hears (`karaoke_echo = true` in the
settings file, the default): an echo canceller learns from the music how
what plays comes back from the speakers, left and right each its own way
(within a second or so), and subtracts it, and takes nothing else out, so
the singer always passes whole. What it cannot predict of the echo (on a
laptop's own speakers, most of what they play apart and their limiter) is
then turned down where it outweighs the voice, for the pitch the game
hears; a singer much quieter than that leftover loses a few dB there,
which the pitch does not mind. The meter shows the singer isolated from
that voice: a small
network trained on singing takes out what the canceller leaves of the band
(through a laptop's speakers, most of it) and the room's own sounds (a
fire, a fan), so only the voice moves it. The tab says how many dB of the echo
go, and how late it comes, once it has learnt the room (it finds echoes up
to a second late, from a wireless speaker too). The voice is kept block by
block with where in the song it was sung, for scoring the singing. With
`JODELDIPLOM_TRACE` set, the trace gets a line a second on the microphone
and the canceller. `r` (on the tab or in the mode) records 30 s of what
the canceller works with, as a WAV file of five channels of 32-bit float
(the microphone, the music going to the left and the right speaker, the
voice the canceller gives, and that voice as the game hears it, its
leftover turned down; the extensible header with a channel layout, which
every player reads), in
`recordings` in the settings folder: sing over the music while it
records, to tune the canceller to a room. On macOS the system asks once
whether the player (the app, or the terminal it runs in) may use the
microphone; until it may, the microphone gives only silence, and the tab
says so.

Lyrics come from the file's tags, a `.lrc` file beside it, or LRCLIB
(lrclib.net; `karaoke_online = false` turns that off), and are cached in
the song's folder in the data folder. Only their words are taken: whatever
times they come with (LRC line times, Enhanced LRC word times, LRCLIB's
synced lyrics) are dropped and never kept. Every line and word is timed
by us, against the voice: with the speech model
(`facebook/wav2vec2-base-960h`, Apache 2.0, 378 MB, got by setup with the
speech recogniser, `qwen3-asr-1.7b.jdlasr`, `jodel_gpu::GpuAsr`), the song's voice is
separated on the GPU and the whole text aligned to it at once
(`jodel_gpu::GpuSpeech`, about a second a song). Before that a text from LRCLIB is checked against what the
speech recogniser hears in the voice (on the GPU, about 4 s a song; in
parts of 30 s): when under 35 % of its words were heard, in order, LRCLIB's
other texts of the song are compared too, and the best that fits is the
one timed and kept instead (`jodel_lyrics::prepare`, `jodel_lyrics::fit`). A text
none of whose fellows fits is kept as it is: the recogniser also misses
some texts that fit (German heard as English, heavily processed voices).
The file's own texts (tags, `.lrc`) are heard the same way, for their fit
and to pin their words (below), but never swapped. The fit is kept with the
timed lyrics (a `[fit:78]` line, `[fit:64 swapped]` for a text swapped in) and the
song's lyrics icon in the queue says it under the pointer: `fits the song (78 % heard)`, `its first text did not
fit the song, this one does`, or `may not fit the song (only 31 % heard)`. The result is cached as Enhanced LRC, with where each letter was heard (a `[#:letters ...]` line other players pass over; a song timed before that is timed again once), and what the recogniser heard where a line was put in or words are missing (below): a `[#:heard START END TEXT]` line after a line put in, a `[#:missing START END TEXT]` line for a stretch, read back as written. A word fills in Karaoke mode letter by letter as each is sung, so a held vowel holds the fill. A line is sung from its
first word to its last as timed. Until a song is timed its first lines
show, untimed. `cargo run --release -p jodeldiplom --example lyrics_align
-- MODEL FOLDER` measures how close the aligned line starts come to songs'
own LRC times (those are only compared against, never used).

A song none of those has lyrics for is heard instead: the speech
recogniser writes down what the voice sings, the speech model times it as
any other text, and its lines are made where the timing says the singer
breaks (`jodel_lyrics::lines`): the most likely breaks over the whole song,
from the pauses, how long the word before lasts against the song's words,
how likely each line's length is (in words and seconds, 12 words at most)
and, weighing most, the recogniser's stops and commas. Learnt from 33
songs with real lines (`--example line_bench`), its weights tuned on 31
real transcripts of songs whose lines are known (`--example line_asr`,
half tuning, half scoring), it finds the real breaks at F1 0.64 (0.75
within a word; cutting at stops, else every 9 words: 0.60 and 0.71).
Keeping lines to the bars helps rap whose lines are a bar long, but
nothing overall; rhymes added nothing measurable. Such lyrics come from no trusted source and may well be wrong, and
the player says so everywhere: the Karaoke tab names them `heard from the
voice by machine learning (no trusted source)` in orange with a warning
line under them, Karaoke mode shows the warning under the song's title as
it starts, and the queue's `¶` is lit orange rather than yellow. They are
cached marked as heard (`[source:transcribed qwen3-asr-1.7b 3]`: the
recogniser setup gets, `models::SHIPPED`, whose name every song's timing
also records: a song timed by another is timed again). A
song in which too little is heard to make lines of is kept as having no
words.

Two things keep a quiet voice from misleading the timing. The speech model
brings each piece it hears to one level, so that a soft verse is heard as
well as a loud chorus; but a piece is never lifted more than 15 dB above
the level of the song's singing, or an intro holding nothing but the
separation's leftovers would be lifted to speech and heard as letters.
And a word may be held for as long as the voice sings on (a long note is
heard as little more than its first letters), but its letters are not
spread across a pause in the voice; between words a pause is free.

Then the words are settled on the voice's notes (`jodel_lyrics::notes`),
by its level and its pitch (as the song's melody has it, worked out from
the same voice before the timing, a few seconds on the processor): a dip
in the voice ends a word (a sound after it belongs to something else);
within a line, the singing between two words goes to the second from the
note it starts on, so a held vowel is no longer a gap with the word put
at its last consonants; a line's last word is held until its voice ends;
and the words heard unsurely go onto the notes between their neighbours.
No word is held, or started earlier, over a dip in the voice or over
letters the speech model hears that are not its own (another word's, sung
where the text has none).

Two more keep the lines in their place when something else in the voice
sounds like them (an intro's chant, a sample, a spoken part). Where the
speech recogniser heard a line, in the parts of 20 to 30 s it hears a
song in for the fit check, the line costs to start outside that part
(`jodel_lyrics::anchors`): only runs of three words heard together count,
not a line whose words were heard in another part too (a chorus), and
not a part where the recogniser fell into a loop. And the song is aligned
twice: the second time, the words before the first four heard surely in a
row are pulled toward them, so a first line heard weakly stays near the
lines after it instead of going to anything sung earlier.

The parts say where a line is to half a minute; the recogniser also hears
the voice in glimpses of 3 s every 1.5 s (`jodel_lyrics::glimpses`, about
half a minute a song on the GPU; a glimpse where the voice is silent is
not heard), which say it to a second or two, and where nothing with words
is sung at all. The speech model hears letters in sounds without words: a
chant's "yo" as "you", a choir's "oh", a synth left in the voice. In the
second alignment each line's first word costs to start outside where the
glimpses near it heard it start (those that heard its first words, less
the middles of those that heard none of them), and a line costs for every
second it would go on over a stretch where the glimpses heard no words.
A line's first words heard too weakly to time are put just before its
first word heard surely, at a sung pace, not stretched back toward the
line before. On Kate Bush's "Running Up That Hill" (a "yeah, yeah, yo"
before each verse line, a choir's pads between the verses) this took the
lines within 1 s of LRCLIB's from 40 of 46 to 43, and the words no longer
run on over the pads. On 153 songs (`--example lyrics_set`) the lines
within 1 s went from 81.4 % to 82.6 % (English) and stayed at 81.3 %
(German), the first lines over 3 s off stayed as they were, and the lines
running on over 1 s past the next one's start went from 466 to 420
(English).

A text often writes a chorus or hook once that is sung more often; with
nothing in the text for the second time, the words around it were
stretched over it and the lines after it drifted. The text decides the
words; what the recogniser heard (its transcript's words, timed by its
glimpses: `jodel_lyrics::heard`) only says where. The text's words are
matched to the heard ones near where its times say each line is sung, the
nearest way first, so a chorus sung four times is matched where it is
written. Where the recogniser heard a run of words the text has nothing
for, and those words are lines the text has elsewhere, sung up to eight
times in a row, the lines go in there again before the timing
(`jodel_lyrics::repeats`): each only where most of its words were heard in
order and the glimpses say when (one of them heard by a glimpse, or
between words glimpses heard at most 12 s apart: the transcript says what
was sung, a glimpse when), its backing parts only where they were heard
too, and held there by the timing. A line put in that the speech model then hears too faintly
there (its words' mean confidence under 0.3, as weak as the weakest 2.5 %
of all lines) comes out again. What no line accounts for is marked as
words missing, what was heard kept only as a hint (never lyrics), and the
lines beside it are not stretched over it. On 145 songs
(`--example words_set`, English and German) the lines within 1 s of
LRCLIB's went from 78.9 % to 79.5 % (English) and from 74.0 % to 74.2 %
(German), on the songs with repeats from 57.1 % to 60.6 % and from 71.8 %
to 76.4 %; the stray words (over silence, stretched, or apart from their
line) went from 199 to 184 and from 149 to 138. Lines went in for 19
songs (15 before, matched anywhere), words missing were marked in 22.
Kool & the Gang's "Cherish", whose LRCLIB text
leaves out two choruses, gets both: the short one at 81–99 s without the
backing line not sung there, the long one at 141–180 s with its backing.

A song's lyrics are fixed by hand in Karaoke mode itself, while it is
sung: **Edit Mode** (`E`, that is shift and `e`, or `home`;
`core::karaoke::edit`, its model `core::lyric_edit`). `E` pauses the
song where it plays (`space` goes on at once there and after, no
count-in), lays a fog over the backdrop and slides in, along the top, a
band of felt (Inspect, the song's versions and what the draft is, where
the playhead is, its time and its bar, undo, redo, Revert, Save and Done)
and under it the voice stem's waveform with its melody and its words,
scrolling with the song (the Karaoke tab's voice lane). Along its top a
ruler says where in the song it is, in Edit Mode and Inspect alike: the
bars' numbers from the song's rhythm analysis and the times, as many as
keep apart at the zoom (every 1, 2, 4 … bars, every tenth of a second up
to every ten minutes; `core::karaoke::edit::ruler` chooses them, one
widget draws them). With the tempo off or the song not analysed yet it
shows times only. The word bubbles on the lane take the mouse:

- drag a bubble's middle across: the word moves in time; up or down: its
  whole pitch moves by whole semitones;
- drag either end across (the arrows show over the ends): shorter or
  longer; up or down: that end's pitch, onto a semitone, the other end
  as it was: the word a slide (a snake) from its start's pitch to its end's;
- a click selects a word (ringed in the accent); `del` or `backspace`
  takes it out of the lyrics;
- a double click on a bubble writes the word (`enter` keeps it, `esc`
  leaves it; nothing takes it out, several words put the rest in after
  it), a double click on the line sung or the next under the lane writes
  the whole line (its backing words too, words put in or taken out).

A drag goes the way it first went (across or up and down). A word moved
or made longer or shorter is set by hand: never across another set by
hand, never shorter than 50 ms, its unpinned neighbours making room at
once. A pitch set by hand is the game's note for that word in place of
the melody's (one note, or a slide's two halves), in the song's own key (a
key setting moves it as it moves the song). The bubbles and the lines are
one copy of the lyrics: an edit in either shows in both at once, and the
song is sung by it at once (while a word is dragged its notes follow it,
the scoring starting over once it is let go of), but it is a draft until **Save**
writes it: the whole timing as shown, the song's record (`lyric-edits.txt`
in the song's folder, `work::lyrics::edits`), saved, never timed again by
an aligner. **Audit**, with nothing unsaved, marks the song verified, every
word heard correct: the user's hand-labelled reference for measuring and
training aligners (`bench audits` gathers them, one song a line). It is
refused while a sung word is not timed (the aligner found no singing for
it): time it, or mark it not to be sung. A change saved after an audit is
saved, not audited, until audited again; the audit itself is kept, only a
new audit or Revert replaces it. A save that fails keeps the draft to save
again and leaves a copy beside the record (`lyric-edits.unsaved.<secs>.txt`,
recovered by hand: copied over `lyric-edits.txt` with the player closed); an
edits file the player cannot read is never written over. Leaving Edit Mode
(`E`, `home`, `esc` or Done) with edits not saved asks: Save, Discard or Keep
editing; left any other way (the song gone on to the next, Karaoke mode
left round its keys) its edits are saved, and said: nothing done is lost.
`enter` starts no song in Edit Mode, and `N` `P` wait for it to be left.
The band's versions button (the draft named by what it came from, such as "Aligner v45 · edited"; or a take and "read only") opens the
list of the song's versions, as every value's list opens: the draft, then
every automatic take the song has (only those that ran for it). A take
chosen shows in the draft's place, read only, and **Use this** stands in
the place of undo, redo, Revert and Save: it makes the take the draft, one step undo takes back, kept as the song's timing by Save.
Which aligners run is set in Settings; which version a song uses, only
here.
**Revert** (asked first) forgets every edit of the song, the record set
aside (`lyric-edits.reverted.<secs>.txt`, one a Revert): at once the song
as the player detected it (its word timing as kept in the song's folder,
which edits never touch; nothing is looked up nor timed for it) is the draft, an undo
away from the edits, Edit Mode and Inspect left as they are; where that
timing cannot be read, the words as found take the draft's place and are
timed again, and the status line says so. A run of the game Edit Mode was on in is not sung
whole (no medal, no best), however its scoring starts over; only a new
run (another song, Next from the start) is.

Undo in Edit Mode is the player's one history (`ctrl+z`, `ctrl+shift+z`
or `ctrl+y`; `cmd` on a Mac), the song being edited only, one step a gesture: a drag once let go of, a
text once kept with enter (typing in the field is the field's own, as its
`ctrl+z` is), a word taken out. An undo puts the song's draft back (not
saved) and selects the first word it changes; Discard and Revert are steps
too, so reopening Edit Mode and undoing brings dropped edits back as a
draft. "Edited by hand" compares the lyrics with the text as found, which
the worker delivers with a song's edits where it has it; where it does
not, the lyrics count as edited and the edits are always kept.

**Inspect** (its button on the band; `core::karaoke::edit::inspect`, its
rows made from the state as they are drawn: `view::karaoke::inspect`) lays
read-only comparison rows under the waveform: the voice's spectrogram, the
source's times, the raw path, each aligner's take, the recogniser's
letters and transcripts, what was saved by hand. The pill lane, the
waveform and the rows share one time map (`gui::stage::Axis`): the
song's own lane as Karaoke mode lays it (the same code: at 1×, following
the playhead, every pill is where, as big and as fast as in Karaoke mode),
zoomed by Inspect, the one thing Edit Mode changes of it; the waveform
and the rows stretch where the lane runs faster through a dense passage,
so a pill and its marks stay one over the other (running right to left
for a right-to-left song, as its pills do; a guide for a word the aligner
left out is laid after the song's words and moves none of them).
Closed, the waveform and the palette fit over the lane's glass and
nothing of the lane moves; open, the whole lane (its glass, pills,
labels, rails and playhead) moves down under Inspect's panels, laid and
sized exactly as it was (no pill grows or shrinks, nothing is laid
again), the line sung and the next are not shown, and Inspect's rows take
no more room than leaves the lane over the progress bar (a window 500
points high is too short for that: the lane, its size kept, reaches onto
the bar there). While a pill is held, dotted guides at its edges run down
the waveform and the rows. A left-drag on the waveform, the spectrogram or
any row **marks a stretch** (`core::karaoke::edit::stretch`): a band of the
accent across all of them, kept through zoom and pan until `esc`, a click
off it or a new mark, its edges dragged longer or shorter. A new mark is
heard as it is let go of and a click inside hears it again (`shift`: the
voice alone; while playing, a seek to its start), by the right-click's own
excerpt player; a click on a word of the Raw CTC row or an aligner's marks
that word as that row timed it, and hears it. Dragged from inside down onto
the pill lane, the stretch shows the word it would place there exactly over
it, the pills it overlaps trimmed back to its edges (`core::lyric_edit::place`);
let go of there, it is written at once, its text selected: the word clicked,
else the draft's aligner's word overlapping most, else a word left out whose
guide lies there, else none. `enter` places what was written: a word of the
draft the stretch overlaps of the same text (case and punctuation aside) is
moved there, never doubled (and shown so while carried); any other text is a
new word in the line whose span holds it (the nearer in a gap), between its
neighbours. One undo step either way; `esc` takes it away as if never
dropped; let go of
anywhere else, nothing is placed. Never while a take shows read only. In the
pill box, under the words,
**labels** (`core::karaoke::edit::labels`, drawn by `gui::stage::edit`)
mark what else is heard over a stretch (a breath, backing vocals, a shout,
…: ten kinds on the palette over the pill box). A label comes to be only by
a kind's chip dragged from the palette onto the pill box: carried there, it
lies where it would land (its row, as long as the chip is wide at the zoom
there, its guides down Inspect), the glass stitched in the accent; off the
pill box a faded chip follows the pointer, and let go of there nothing is
placed. A label is taken anywhere on it as drawn (the nearest where two are
near), resized by an edge and moved by its body as a word's pill is (by as
far as the pointer goes from the press), taken out with `del`, and a
right-click hears its stretch (as on a word; `shift` held, the voice alone,
while paused or stopped: playing, it seeks there). Overlapping labels lie in
rows: each gets its row as the song opens (the first where it fits, in the
order they start) and keeps it; only one moved or newly dropped looks for a
row (the lowest free under every label it overlaps), one made longer or
shorter keeps its own while it fits, and no other ever moves for them. The
rows lie under the words, set apart by a groove, the glass reaching down
into the room under it in Edit Mode (as far with Inspect open as closed;
the words' lanes as Karaoke mode's); each row a palette chip high, two
show, more scroll (the wheel over them, a slim bar at their right). They are steps of the song's history as its
words are, and Save and Audit write them into the song's record with its
lyrics (its `labels`, by start: neither rows nor the order they were placed
in are kept).

The edits are the user's own: their text is the song's from then on. A
word marked as not to be sung in an edits file (`not-sung`, from an older
player) gets no bubble and is not scored, and in the mode the voice is
turned up over it, 6 dB over the Voice slider's level and to at least
−6 dB (a level set over a word, `voice:`, takes its place): the vocals
part's automation on the desk, timed on the playing head's frames
(`core::voice_curve`). Edit Mode itself sets neither. Lines put in as the
timing put them in where the recogniser heard them are not edits (the
lyrics are as found); one taken out is an edit, even where what is left is
the text as found, which timed again would put it back.

| Key | Edit Mode (in Karaoke mode) |
|---|---|
| `E` or `home` (in Karaoke mode) | Edit Mode on: the song playing or paused as it was |
| `E` / `home` / `esc` / Done | Edit Mode off (edits not saved: Save, Discard or Keep editing) |
| drag a word's middle | across: earlier or later; up or down: its pitch |
| drag a word's end | across: shorter or longer; up or down: that end's pitch (a slide) |
| a click on a word | select it |
| `del` / `backspace` | take the word or the label selected out |
| `z` | restore the default Karaoke zoom |
| `.` | follow the playhead again |
| right-click a word or a label | hear it (while playing: seek there); `shift` held, the voice alone (paused or stopped) |
| left-drag on the waveform or Inspect's rows | mark a stretch, heard as it is let go of; its edges drag it longer or shorter |
| a click inside the stretch, on an aligner's word, off it | hear it again; mark that word as its row timed it; no mark (`esc` too) |
| drag the stretch from inside onto the pill lane | a word placed there and written (`enter` keeps it, `esc` takes it away) |
| drag a kind's chip from the labels' palette onto the pill box | a label of it there, as long as the chip is wide |
| drag a label's edge, its body | longer or shorter, earlier or later (as a word's pill, by the pointer's move) |
| wheel over the labels' band (more rows than show) | scroll its rows |
| a double click on a word, on a line under the lane | write the word, the line (`enter` keeps it, `esc` leaves it) |
| `enter` | the question's first answer: Save, or Revert |
| `ctrl+z`, `ctrl+shift+z` (`ctrl+y`) | undo the last change (the word it changed selected), redo it (`cmd` on a Mac) |
| `space` | play or pause as in the mode |
| Key | Karaoke tab |
|---|---|
| `enter` / the button | Karaoke mode |
| `shift+enter` / shift+click on the button | Karaoke mode where the song is: no rewind, no count-in |
| `↑` `↓` | the row the arrows move: the voice, the delay, the key |
| `←` `→` | its value down, up: the voice 1 dB (at −45 dB or below: off; from off: −45 dB; `shift`: 1 % of its travel), the delay 10 ms (its nudge), the key a semitone; a click, drag or the wheel on a slider too |
| `-` `+` (or `=`) `0` | the key a semitone down, up, the song's own (also on the Mixer tab) |
| `s` / a click on sync | sync: measure how late your voice comes (a microphone open) |
| `i` | the next microphone |
| `r` | record 30 s of what the echo canceller works with (also in the mode) |
| `g` / a click on Game | the game on or off: the singing scored, or just sung |
| `p` / a click on Notes | the song's notes shown or hidden (hidden, the game's bubbles and their sounds go too; its diploma stays) |
| a click on Keep | your singing of each song kept, or not |

The **key** (the tab's Key row, −6 to +6 semitones, `0` the song's own)
plays the song higher or lower, its tempo kept, to sing it where it suits
your voice: every stem but the drums is shifted (pitch-shifting drums
smears their hits), or the whole mix when playing without stems. A change is heard within about a tenth of a second, without a
click; back at 0 the file plays bit for bit again. The song's notes and
the scoring move with the key heard, so singing in the new key scores as
singing in the song's own did. The key stays for the songs the queue runs
into, and for the song it is on started again (Next in the mode); another
song picked plays in its own key; a key set while nothing plays (a song
held for Next) is the next song's. Another output or the engine started
again keeps it. No transition is armed while the key is shifted, and the
key stays while one is; new settings wait for the song's own key or the
next song, and bar jumps are refused meanwhile (each says so).

The game is set on the tab only, not in the mode: a song is sung at one
level from its start to its end, and only a song whose words were nearly
all heard wins a medal or a best (one sought into, or sung from late on,
does not).

Your voice reaches the game a little after the music it is sung to (the
output's buffers, your ears, the microphone's): the **delay**, one value
for the scoring and for what Keep records. It is the first there is of:
the delay **measured** by a sync for the output and microphone in use;
the echo canceller's, once **steady** (within 10 ms of itself for 3 s;
with a headset there is no echo, so never); the delay **estimated from
your singing** (the last 20 s of it held against the song's notes every
2 s, at each delay from 0 to 400 ms, averaged over about half a minute:
where the most of each word scores, held to the notes a little more
strictly than the game, once clearly better than 150 ms); or 150 ms. Your singing
corrects a delay measured or the echo's too: where its estimate (all your
singing averaged, the delay nearest the one measured that fits within
0.5 % of the best, once the best fits 1 % better) is within 60 ms of it,
that is taken (a sync's "ta" comes a little sooner than a sung word does);
silence and noise move nothing, and a sync again starts the correction
over. Your nudge wins: nudged (even to 0), the delay is the one measured
and your nudge, whatever the singing says; a sync drops the nudge, and so
does `0` on the Delay row (it is "not nudged" again). The tab's **Delay** row shows the value in force
(0 to 600 ms) and its sync row where it comes from (`measured · your
singing +30 ms`). Mid-song it
moves at most 20 ms a second towards a new value, so the scoring never
jumps; `←` `→` on the Delay row (or the pointer) nudge it, at once
(−200 to +400 ms, kept per output and microphone). Another output or
microphone starts the echo's wait and the estimate over.

**Sync** (`s`, with a microphone open) stops the song and plays 8 clicks
at 90 BPM after a second of silence: say "ta" (or clap) with each click.
Each sound's start is timed in the very frames the voice is scored in, so
this measures the whole way, output, ears and microphone. The dots light
up as the clicks play, gold once answered; at the end, your delay (the
median of the answers within 150 ms of the median, at least 5 of 8, else
"again?"): keep (`enter`) keeps it for the output and microphone it was
measured with (in `delays.txt` beside the settings, the nudge dropped),
again (`r`), cancel (`esc`), each a button too. The clicks play on the
player's strip: with it muted, far down or another soloed on the Mixer tab,
there is no sync, and the tab says why.

With **Keep** on, each song sung in the mode is saved when it ends (or
the mode is left), unless there is no voice in it (under a second with a
pitch: the microphone muted or silent, nothing sung): a folder `recordings/sing-<seconds>` beside the
settings file with the voice as the game heard it, the echo cancelled and
its leftover turned down (`voice.wav`), where in the song each part was
sung (`times.txt`), the
lyrics with our word times and the song's melody as the game held the
singing against them, and the delay the game took (and where it came
from), and the key the song was heard in where it was not its own
(`about.txt`'s `key` lines). The `sing_replay` example hears it again as
the game does (in the song's own key) and
tells how the pitch was detected (how much of the notes had a pitch, how
steadily, the jumps), when the singing came in against the words, and
what each level scored, word by word with `--words`, and how many words
would burst at each; the delay in force as the game follows it from the
one it took then (every 10 s, and where the estimate settles); with
`--auto`, the delay the game estimates from the singing as the song goes
at each level, and the scoring at it: for tuning the game on real
singing.

The song's notes show (`p` hides them): from the voice's melody, each
lead word on its own (backing words in parentheses none). A word the
melody hears no sure pitch of its own in (rapped, spoken, screamed) gets
one flat note under all of it at its line's middle, and any sound you
make while it plays counts, at any pitch or none; it looks, bursts and
scores as any other word.

**In the window** (where it draws with the GPU) they run along a lane
across the upper half of the screen towards a playhead a little left of
the middle, 4 s of the song ahead of it. The stage is felt and clay
(`docs/felt-plan.md`): the lane a see-through band of the theme's felt
(the story's scenes show through it; its stitches, grooves and words stay
opaque), stitched round, its pitches' rows pressed in as grooves, the playhead a
peg of the accent's clay. Each word is a string of dough through its
notes, as long as it is sung (its text made smaller to fit before the
next word; a one-note word a straight piece of clay), its label on its
flattest stretch. Each starts when its word is sung, a tiny word's a
little earlier or later (0.1 s at most) to share room with its
neighbours, whichever line each is in; the lane runs at its usual speed
wherever the words fit so, and through a passage too dense for that at
the one speed it needs, never more than twice the usual (a passage denser
still keeps that speed, its words then as near their singing as they can
be), so no word overlaps the next, speeding up over 0.3 s before the
passage and slowing down over 0.3 s after it (worked out once for the song: the words
never move on the lane, only the lane goes by faster or slower, the same
after a seek). Every word of a song is in one pair of doughs from the
theme's list, chosen by its cover's colours (else fixed by the song): the
unsung background dough (Classic's first pair, yellow, in the default
look), and the dough your singing pushes in from the word's start, the
playhead pushing a wave of it on ahead of your bead, kneaded in only at
that front, its leftover streaks narrower the better you sing. The tier
never shows as the pushed colour: it shows as the word's glow, its
sparkles (none at Good, dense at Diva) and its confetti (more the
longer the streak). Your voice is a glowing bead of clay at
the playhead, gliding to your pitch (a spring that settles in about
40 ms, at any frame rate), a comet's tail behind it (the bead keeps its size): a short glowing
neck, then a long, warm, translucent fan of light opening back along the
path your voice took like a spearhead (with weight: where your voice
jumps, the tail swings after it in a curve, a little past and back, and
pieces breaking off as it swings are flung on that way), streaked lengthwise, with a
fainter, cooler streak running straight back beside it; fine pieces of
clay break off the head and stream back in the streaks, see-through,
sparser, smaller and fainter further back, with real gaps between them,
some burning warm as they shrink away; faint stardust rides along it,
sparks fly off it on the note. A word missed turns grey and is squashed
flat. The line sung (filling word by word, the part sung in the accent)
and the next are plain at the bottom on a soft felt pill; a lyric
treatment (the line on fire, frosted) goes on the part sung alone, in
strong colours to its letters' feet, and the part still to sing steps
back (dimmer) while it is on, so where you are reads at a glance
(`gui::stage::lines`' test holds the two at least 0.15 apart in OKLab in
every theme); and along the bottom edge the song's progress, its sung
stretches apart from the breaks and instrumental parts (4 s or more
without singing). All of it is drawn by the GPU each frame (shapes as
signed distances, the felt and clay by the menus' own material, the
dough kneaded in a compute pass, the text from an atlas), over the
song's story's scenes (the blurred cover with the game off); nothing of
it is painted by the processor frame by frame.

A song whose lyrics are mostly in a script written right to left
(Hebrew, Arabic, Persian, Urdu and the like: more of its strong letters
run right to left than left to right) has its lane mirrored, decided once
from its lyrics: the playhead stands as far from the right as it usually
does from the left, the words come in from the left and run by to the
right, each pill starts at its right, its dough pushed leftwards, the
comet's tail, the sparks and bursts stream to the right, and the count-in
and the effects' big words sit right of the playhead. A song mixing two
scripts that both run left to right (Korean and English) or with only a
word or two of Hebrew keeps the usual way. Every text keeps its own
direction: the stage lays out text with letters running right to left
by the Unicode bidirectional algorithm and shapes it (HarfRust: Arabic in
its joined forms), so a pill's word reads right to left, and the line at
the bottom (numbers and English inside it in their own order) fills from
its right.

As you sing, the microphone's pitch (YIN, 100 frames a second, at the
time in the song it was sung: the output frame playing as it was caught,
less the delay) is held against the notes, and with the game on (`g`)
the words you hit count. There is one way of scoring, generous: it
follows the key you sing in (how far you sing from the song, octaves
aside, over the last 3 s) and wants the melody's shape, within 3
semitones. A word counts when a tenth of its note time is hit (a pitch
is heard on only about half of a word sung well, its consonants and
breaths having none): 100 points, times the multiplier, shown top right.
The points roll up there as on an odometer: each figure that changes
turns to its new one, the one going out sliding up as the next slides
in, in about a third of a second (a big jump a little longer, never
more than 0.6 s behind); on a jackpot the low columns spin whole laps
in a blur, and the number glows and swells while it counts. A lower
score (a seek back, another song) shows at once.
Words hit in a row are a streak, climbing the multiplier's rungs, each
named after a tier: 8 make it ×2 (Good), 20 ×4 (Great), 40 ×8 (Awesome),
75 ×16 (Amazing), 120 ×32 (Diva). It shows over the playhead as
"×16" pressed into a disc of the accent's clay, popping as it goes up a
rung, and left of it a patch of dark felt stitched in the tier's colour
with the rung's name in its tier's colour over the streak ("Amazing" over "82 in
a row"; the meter is right of the playhead); the points
top right have the rung under them ("Amazing ×16"). Two words missed in
a row end it; a word missed alone is saved by the next one won: that
bubble shoots it (a glowing bead of clay arcing back onto it, with a
zap), and as the word it hits bursts "SAVED!" is slammed down behind the
playhead where "DIVA!" lands (the same big bouncing letters and dust, a
little smaller, butter yellow rimmed tomato red; a tier's slammed word
wins) with a quick bright pluck up the chord, the word counts
as sung and the streak goes on. Your
line snaps onto the note where it hits; off the notes it is drawn as you
sing it, smoothed (a median over 50 ms, then a glide half way each
frame).

Each **phrase** (a sung line) also **shines**: as it ends it is measured
against the original singer's same phrase (the song's vocals, heard as
your voice is) and scored as a share of it: how much of each word you
sang while it is sung (half as much as the original is heard on it is
all of it), times how near the notes your
pitch was, your timing, how steady your held notes, how long you held
the long ones and whether you reached its top and bottom, each against
the original's. The **shine meter** at the top (clay pressed into a
groove in a stitched felt strip, the five tiers' marks clay LEDs that
light as the clay passes them) fills as you sing a phrase and springs to
its shine as it ends, its tier popping under it in plain bold letters in
the tier's clay colour with a soft shade, tilted a little (drawn over the
light, so the bloom never washes it out):
**Good** (60 % of the original), **Great** (72 %), **Awesome** (80 %),
**Amazing** (87 %), **Diva** (94 %, the pitch at 92 % of the original's
too: the original from its second phrase on, a good take on a few
phrases a song). Diva
has to be earned in a row: a phrase at Diva's bars counts as Diva only
right after a phrase that was Amazing or better, else as Amazing, so the
first phrase you sing is never Diva (nor after starting over). Each
phrase's bars are set by what the original itself reaches on it, heard every
everyday way (another rate, the delay off, octave errors, pitch lost),
so the original singer reaches Diva's bars on every phrase (and is Diva
from its second on), and a rough original
makes Diva easier; a phrase the original reaches under 70 % of itself on
(so rough that half of it sung could be Diva) has no shine. A phrase the
original is heard too little on (fewer than two words, or under 15 % of
its notes) only fills its bubbles. The
original's phrases are measured as the song is prepared, never as it is
sung: once its words are settled timed and its analysis and stems are
kept (a few seconds, from the kept stems' vocals; nothing separated for
them), and again for the words a Save or an Audit in Edit Mode settles,
as saved. They are kept in the song's folder (`shine.txt`, with what they
were measured for: its words as timed and its melody); the karaoke only
reads them in. A song sung without them kept for the words it shows has
no shine; its preparation is asked to measure those very words, before
what waits ahead, and it shines once they are kept. Nothing is measured
while Karaoke mode holds the card (one under way stops at its next
hearing of the voice, nothing kept): a song sung without them kept has
no shine while it is sung, and is measured first once the mode lets go. A
draft not saved in Edit Mode (or a take shown in its place) has no shine
until it is saved, and words timed line by line have none. The tier
lights the stage: Good is a rainbow streak (bands fanning out from the
playhead behind the pills, a swirl round your arrow, the multiplier in
rainbow; each tier up throws stars, notes and rainbow bits from the
playhead; a phrase with no tier collapses it into the playhead), Great
adds a glow round the lane, and from there it grows like a jackpot, each
tier keeping what the one below has:

- **Awesome** lights half the lane in the rainbow and sets the screen's
  edges glowing with fire (soft light, no flames drawn: deepest along the
  bottom, shallower up the sides, swelling on each bar's first beat and
  breathing with the bass). Its
  rung (×8) pays out: a fountain of gold coins shot up from the playhead
  as it is reached, and a coin flicked up out of each word hit while it
  holds.
- **Amazing** lights all of the lane, a glow of fire off its edges, the
  edges' glow deeper and the line being sung warmed by low flames at its
  letters' feet; at its rung (×16) marquee bulbs light up round the
  lane, chasing a bulb a beat.
- **Diva** has the theme's flight coming down, mostly behind the lane
  (Classic's disco balls),
  the edges glowing their warmest and the sung line
  burning hotter. A phrase reaching it fires a jackpot of coins and
  stars from the meter and slams "DIVA!" down onto the top of the lane
  (on a bar's first beat, with a squash, a shake of the screen and a
  ring of dust). Reaching its rung (×32) slams "×32" down, rains coins
  over the screen in bursts on the beats with the fountain, and every
  other bulb flashes, the two halves in turn. Each slammed word is sung
  too, by an announcer on the game's synth, in the song's key and landing
  with it: "di-VA!", "times thir-ty-TWO!" (softer while a line is sung).

The lyrics and the score stay readable through all of it: the edges'
fire and the fog shrink back from the lyric band and the score's corner
and show only faintly inside them, never on the lane's felt, the
rainbow and the lane's glow are held to a share on the felt, the bulbs'
glow ends well before the line, the slammed word lands between the top of the screen and the lane
(never over the notes or the lyrics), the coins cross the line in a few
hundredths of a second, and the line on fire keeps its letters' shapes
and brightness, on the part sung only. The count-in is drawn last, over
everything (the lane, the effects, the shapes over everything), at the
start and on resuming alike, and never over the result screen. Each of these is an effect the tier's row lists in the
tier table (`tiers.rs`, a row a tier: its bars, its rung, its colours,
glow, sounds and sticker; the effects are `gui::fx`): held while the
singing is at the tier (eased between the rows as the glow eases),
fired by a phrase reaching it, fired by reaching its rung, or held while
at its rung; a row can have an effect move with the music (its beat and
bars, the stems' levels, the pitches). The line sung frosted is made too
and no row lists it: the jackpot only heats up.
Where the song's beat grid is unsure they run freely, off the beat.

The game comes in a **theme**: the settings' row Karaoke theme, its
value opening a list of the themes to choose from, Classic (the default),
Halloween, Winter, Spring, Summer or Fall (`karaoke_theme` in the settings
file, `"classic"`, `"halloween"`, `"winter"`, `"spring"`, `"summer"` or
`"fall"`, a
theme's name before read as it: `"spooky"` is Halloween; `theme.rs`). A
change is in force from the
next frame, mid-song too: the colours, the looks, the fog and the grade
at once, and the game's jingles and instruments the new theme's (the
synth holds every instrument a stage plays: what rings rings on in its
own sound, a note held is let go of with its key, and nothing planned is
lost). A theme says which jingle each of the game's events plays and
which instruments it swaps for others (the Themes tab, below), overrides
by key what the tiers and their effects look like, and may hold effects
throughout, draw a shader of its own
over the backdrop (before its look, where it has one, which restyles it
too; in the mode, not on the Shader tab) and grade the backdrop:
the tiers' colours (their badge, verdict, marks and stickers), the
count-in's colour, an effect's look. A theme picks what comes down at the top, never where it
is drawn: each figure of a flight (an angel, a ghost, a disco ball) flies
behind the lane (under the lane, the bubbles and the lyrics, over the
backdrop) or in front of it, kept so for its life, never more than a
third of those on the screen in front at once, nor more than two; one
in front may fly across a word but never stays over one longer than
four tenths of a second: one that would is behind the lane all its life,
and a disco ball, which hangs, is pulled up its thread out of a word's
way before the word reaches it, eased, and let down again once it has
passed (the window resized, it finds its way again from where it is),
and the disco balls hang anywhere over the lane but never meet: in a
layer each in a column of the screen of its own, a few for the window's
width (one a layer for each 400 px, at least two), one in front over one
behind only clearly above it (one without room does not come);
over the words besides
fall only a few small, faint sparkles of its glitter. Every theme's
sprites (its bulbs, coins, flight, fog and what falls over its backdrop)
are felt and clay like the menus (`docs/felt-plan.md`, stage 4), shaped
pieces cut and turned (a star, a leaf, a teardrop as well as rounded
ones); light (fire, the sun's halo, glints, bursts) stays soft light
following the music. **Classic** is the game as made, a
karaoke night: stage
spotlights hung above the screen sweep their beams slowly to and fro
over the backdrop, a faint haze drifting in them, brighter on a bar's
first beat; gold felt sockets hold its bulbs' warm clay LEDs, its coins
gold clay (a star struck on each); at the top three balls of silver clay
are let down on felt threads anywhere over the lane, one in front of the
words at most (pulled up out of a word's way), the others behind the lane, glinting as they spin, throwing thin rays
of coloured light out from their surface that turn with them and spots
across the screen, then pulled up again; a bright pop, gold
coins, a bell, the cash register's ka-ching, a gospel choir's "ahh", a
sad trombone's "waaah" for a streak lost, and a game show's MC calling
the tiers. **Halloween** is its
Halloween: the tiers in slime green, pumpkin, witch's purple, a ghostly
mint and moonlight; the fire green (the screen's edges, the lane's
glow, the line sung); the marquee's bulbs clay jack-o'-lanterns with felt
stalks and grinning felt faces, their candles lit as the chase runs; the
coins wrapped candy (clay sweets in felt twists), each shower a sweet's
colour; felt ghosts drifting down where the angels would; the backdrop
graded cold under a clay moon, felt fog lying along the bottom and a haze
at the edges, where now and then a pair of glowing clay eyes opens and
blinks. The pops bubble like a cauldron
over a skeleton's xylophone, the clinks are sweets in a jar, the chimes
toll as bells, the choir wails a ghost's "ooh", and a streak lost slides
down like a theremin. **Winter** is its Christmas: the tiers in ice,
pine, holly red, gold and snow white; snow falling over the backdrop in
layers, the near flakes felt pom-poms, swaying as they fall, and frost
creeping in at its corners as the song goes, under a cool grade; the fire
cold, violet through aurora green to ice blue, and the line sung frosted
where it would burn; the marquee a string of coloured clay Christmas
lights on a felt wire; the coins clay ornaments in silver and red under
felt caps with felt snowflakes among them; felt angels with clay haloes
drifting down at the top; the diploma's
stitches holly green and red, snow along its top and
holly at its corners and on the seal. The pops tick and jingle like
sleigh bells, the clinks are glass ornaments, the chimes a celesta, the
register rings sleigh bells, carolers sing "ahh", a streak lost howls
like the wind, and a jolly deep voice calls the tiers. **Spring** is its
spring: the tiers in mint, lilac, peach, sky and buttercup; blossom
petals drifting over the backdrop on a breeze (the near ones felt), turning and tumbling,
pollen motes floating and twinkling, the highlights blooming softly, the
picture between them as it is; the fire in blossom
pinks, cherry to pale; the marquee's bulbs felt flower buds, closed in their
sepals until the chase lights them and they open into felt flowers round
clay hearts; the coins pastel clay eggs and felt blossoms; felt
butterflies (stitched wings, clay bodies) fluttering across at the top,
wandering, their wings beating; the diploma's stitches leaf green and pink, a wreath
of flowers round the seal and sprays of them in its corners. A word's pop
is a little bird's chirp, the clinks wind chimes, the chimes a harp, the
register a bicycle bell, the choir children singing "la", a streak lost
a balloon deflating, and the announcer bright and chirpy. **Summer** is a
beach party: the backdrop graded orange-teal (teal above and in the
corners, warm near the sun and low down), the sun a disc of warm clay
flaring in its top right corner (its halo, slow rays and the lens's ghosts across the
picture, brighter on a bar's first beat) and the heat shimmering along
its bottom; the tiers in coral, turquoise, sun-yellow, lime and hot
pink; the fire from a sunset's orange into hot pink; the marquee a neon
line of clay LEDs, pink and teal in turn, joined by thin clay tubes along
the row that light up as the chase runs; the coins clay shells and
starfish with paler clay beads, tumbling; inflatable beach balls of six
glossy clay gores bouncing in at the top, their gores turning about the
valve as they roll along, squashing as they land and kicking up sparkles, the sun's light
coming off them, one at most in front, bouncing high over the top
words; on the diploma a sun in sunglasses stamped on the seal and palm
leaves growing in at the sheet's corners. The pops are a
ukulele plucked, the clinks shells and a marimba, the chimes a steel
pan, the register ice cubes into a glass and a steel pan rolled, the
choir a doo-wop "ooh", a streak lost a steel pan sliding down, and the
announcer a laid-back beach radio's host. **Fall** is
autumn: the tiers in rust, mustard, burgundy, olive and copper; leaves
drifting and tumbling down over the backdrop in three layers (the near
ones felt, their veins stitched), their
paler backs flipping round, through a low sun's warm haze, under a warm,
faded grade; the fire crimson to deep amber; the marquee's bulbs clay
lanterns under felt caps glowing round their candles; the coins a
harvest of clay acorns under felt caps, clay chestnuts and felt leaves
tumbling; felt crows crossing at the top, flapping a while and then
gliding, the low sun's glow round them;
the diploma's stitches copper, a wreath of autumn leaves round a
medal's seal. The pops are a wooden knock and a crunch of
leaves, the clinks acorns dropping on wood, the chimes a kalimba, the
register a handbell, the choir a warm hummed chord, a streak lost a
branch creaking, and a warm radio DJ calls the tiers.
The light blooms (the GPU draws it
apart, at high range, blurs it and tone maps it over the frame). Along the bottom the song's progress is a
stitched felt ribbon, each phrase pressed into its groove as clay in its
tier's colour as its tier is decided (a little jackpot on Diva), a bead
of pale clay where the song is, and the time left on a felt patch
ringed by 24 clay LEDs that drain as the song goes, in the tiers'
colours while you shine. In the
picture (no stage) the bar under the word you sing gets a rainbow edge,
and a smaller burst a step up.

The notes are **bubbles** that fill as you hit them (a gap of a
consonant under 60 ms bridged), from the note's start to a level: how
much of it you hit. On the stage a word's bubble is its string of dough,
the playhead pushing a wave of the new dough on ahead of your bead: the
colours mixing and the string bulging in front of it, now and then
squishing a little further and settling, as if a thumb pressed the new
colour in where you sing (the bulge growing while you hit, leaning up
when you sing above the note and down below it), and reaching the
word's end only once the playhead has (a word not counted yet no
further than its bubble is filled); in the lyrics set in the middle it
is a glowing liquid poured into the bar under the word, its front
rippling. The moment a word counts all its bubbles fill, the
part already sung and the part to come: a quick sweep to full (0.2 s).
Full, the whole of it bursts (0.5 s) once its word is over, its end past
the playhead: on the stage the string swells, glows and squashes onto
the lane in 80 ms, then tears: its end splats flat, a flash runs along
it and it flies apart into beads of its clay (small crumbs and a few big
chunks) and chips of felt (the accent, its tier's colour, its pair's
chips; more beads and chips, thrown harder, the higher the tier), which
shoot out stretched along their flight, slow, fall (some bouncing once
on the lane and settling) and fade; in the middle the liquid overfills
and tears, splashing out in drops. A word you hold on after it counts
(a long note) keeps its bubble full to its end: it grows a little
thicker and glows more, then bursts the bigger the longer you held it
(up to twice the crumbs or drops, flying further, and a louder pop). A
bubble only partly filled never bursts: it keeps its level. Each bubble
bursts by your singing's own time (the song's less the delay, so you see
the whole sweep and burst; a paused song holds them); sought back before
what filled it, it shows again as it is. In the window the GPU draws all
of it.
When a song ends its result is revealed, beat by beat over a few seconds,
each beat with a sound: the title drops in, the points count up (faster
and faster), the words hit fill their bar, the longest streak pops up,
each phrase pops in as a sewing button of clay in its tier's colour,
threaded through its holes (Diva's glowing), then a wax seal on felt
ribbons, an edelweiss pressed into it, by the words (gold, silver or bronze
wax for 85 %, 70 % or half of them) is stamped down, or a calm seal pops on
(red wax for a cheer, blue for a song not sung from its start, grey-lilac
where nothing was scored); a new best is slapped on at a slant and rains confetti, else the
best before shows. The diploma is a sheet of cream felt unrolling, stitched
round twice, its rules and the examiner's signature sewn as running
stitches; its big words ("Jodeldiplom", "New best!", "Zzz…") plain bold in
a clay colour on a soft shade, and Next a clay button beside it. Every
song played to its end gets its result, the last of the queue too, and one where nothing was scored
asks, with a wink, whether the microphone fell asleep (no medal, no
best). Next during the reveal shows it all at once; the next Next
sings the next song (after the last, the same one again: "Again"). The
screen takes its light from the colours of the story's scene showing;
it twinkles a few seconds once settled, then holds still
(drawing nothing) until Next. The best
score of each song is kept (`scores.txt` in the data folder, by the song's
key: a song moved or renamed keeps its best).

Karaoke needs a GPU (a graphics card on Vulkan, or Metal on a Mac, not a
software renderer): without one there is no karaoke, and the tab says so and
why none was found (no graphics card on Vulkan, its driver perhaps not
installed, or only a software renderer); at
the start, while one is still looked for, it says that. Everything else
plays without one. A song is sung only once it is fully prepared: all
of what the queue's icons show for it done (its analysis and waveforms,
and its stems where they are separated; its lyrics, found or heard from
the voice, and timed, or found where they cannot be timed; with the game
on, its story made, where stories are made), and only if it has lyrics
to sing (and, for the game, a story: a song left with none for good is
sung with the game off). What cannot be done on the machine (no speech
model to time the words, no story's models) counts as done, as for the
icons, so no song waits for it for ever. Until then the button into the
mode is disabled, with what is still being done for the song beside it,
job by job in the icons' words with the step each is at ("its story:
drawing scene 4 of 23…"; or why it has nothing to sing: none found, an
instrumental), its key does nothing but say so, and Next's button in the
mode is greyed out. A big folder just queued is got ready a track at a
time, so its songs come singable one by one. In the mode, a song held
for Next (the one after a song's end, or `N`'s) while it is still being
prepared shows what is still to come for it; Next then waits for it,
and the song starts, after its count-in, as soon as it is prepared
(`N`, `P` or `esc` call that off).

Karaoke mode fills the window (fullscreen): its title and, once they are
known, its lyrics, over the song's story with the game on (where stories
are made), else (plain lyrics karaoke, the notes on or not, or a machine
that makes no stories) over the song's cover blurred heavily under a
dark layer, still, with no look over it; switching the game mid-song
cuts to the other. While the mode waits for Start or Next (entering it,
a song held after another's end, the result screen), the game on or
off, the window shows the cover of the song Start or Next plays as an
album cover: whole and sharp in the middle of the window, three quarters
of its height, its corners slightly rounded and a soft shadow under it,
over the same cover blurred and dark filling the window; never the song
before's story or cover (a song paused mid-song keeps its story for
Resume). As that song starts, the backdrop
fades from its cover through black to its story's first scene (or, the
game off, its blurred cover; without a story yet, the plain ground): a
quarter second down, a quarter second up, eased.

The game's backdrop is the song's story (`work::scenes`), drawn from
each scene's Gaussians: a scene each with its span in the song, cut in
on the bars, each filling the window, the first from the song's start
and each held until the next one's cut. The camera makes one slow move
through each scene, a 3D Ken Burns, one way from the cut to the end: a
push in or a pull out, its look going from one of the scene's subjects
to the next (the largest faces found, up to three, else the middle of
what is nearest; with one subject, a pan its own way drifting towards
it), never showing the scene's edge, while the camera turns about the
subjects' depth (from the first's to the next's) so the near slides
against the far: up to 10° over a scene, half either side of the
picture's own camera, never faster than 0.44° a beat (half the old
swing), so a short scene turns less rather than faster; a far sky
slides about a fifth of the window's width behind the subject over a
whole move. The depth it
turns about is never further than the middle of the surface, so a far
sky never swings the foreground wide. Which way it goes turns from scene
to scene. The move
goes at the song's time, breathing with the beat in glides of eight
beats (sixteen over 140 a minute), each slower on the bar and quickest
between but never stopping (half steady, half smootherstep), keeping
its own steady count of the beats pulled gently towards the grid's and
following on a spring, so a jumpy grid never jerks it and a seek eases
it over; where the grid is unsure it goes steadily. Each scene makes as
much of the turn as its Gaussians cover zoomed in no more than 1.3×,
the turn made smaller by as little as it takes. Where the scene's
limits were measured as its story was prepared (how far the camera may
turn, tip, move across, up or down and in from the picture's own camera
before the frame shows too much of what the Gaussians get wrong: holes
where the blurred picture behind them misses detail, more at the
frame's edges, Gaussians seen edge on, surfaces the picture never
showed, colours changed and near things sweeping across; as the Story
tab's Measure finds them with its camera not moved in, kept beside the
Gaussians and measured again only when the measure changes), the scene
is framed as the Story tab's drag view
frames it instead, never zoomed in for cover, the holes at its edges
showing the picture blurred far away (the sky), and the whole move,
the beat's push and the kick's thump at their most included, is held
within the limits each way: as much of the push made by moving in as
stays within its most in (the rest zoomed), then as much of the turn as
keeps it, its tip and the move across it makes within theirs. On top, the camera is
pushed in a little on the beat and thumped on the kick drum, each
moving it in towards the subjects' depth so the near grows more than
the far and every kick shows the scene's depth (never more than 8 % of
the way on to the nearest surface; past that the rest is zoomed), and a
cut lands with a punch. Until a scene's Gaussians are drawn the loading
screen shows instead (`gui/backdrop/loading.rs`, see "The 3D scene
makers"). The scene shows
as it was made: only the theme's colour grade changes it (Winter
icier and a little less colourful, Summer more orange, the contrast
never lowered), the light a section adds rolls off softly towards white,
and the far corners are shaded faintly. Over it the theme's shader
(Classic's spotlights) and the theme's look, where it has one
(neither does): a story has no look of its own. A song's scenes are where the story's drawing step leaves them:
`scenes/` in the song's folder in the data folder, its
pictures and their `scenes.txt` (what made it, `made HASH`, then a line
`scene START END PICTURE` a scene, seconds and a file in the folder).
A scene with a maker's Gaussians kept beside its picture (`<picture>.sharp`,
`<picture>.infinisplat`) is drawn from them, the file never changed.

What is placed in the scene (later: coloured lights behind the people in
it, the theme's things landing on its ground) goes by the scene's camera
as the window sees it (`gui/backdrop/splats/view.rs`, `SceneCamera`): a
point of the scene projected through it lands on the very pixel where
the Gaussians show that point, the camera's move and the
beat's enlargement of their texture all in it; a pixel and a depth give
the scene's point back. Each frame's camera reaches the stage and its
effects with the frame (`Song::scene`, `StageView::scene_camera`; none
while the loading screen covers the scene). The lyrics, the lane and the
rest of the stage stay where they are on the window. Beside their colour
the Gaussians draw the depth of the surface they show
(`SplatStage::depth_view`, metres ahead of the camera, 0 where nothing
is): each Gaussian's depth weighed by how much of it shows, in the same
blend as the colour, so over a person it is the person's depth and the
wall behind is hidden. It can be read at up to 64 of the window's points
on the processor, a frame or two late and never the whole texture
(`StageView::ask_depths`, `gui/backdrop/splats/depth.rs`).

Where the GPU has the story's models, every song of the queue gets its
story made in the background as a step of its preparation, like its
analysis and its lyrics, wherever the player is (`work::story::worker`):
each once its lyrics are settled, in the queue's order from the song
playing, on a thread of its own in rounds by model, each turn a job of
the GPU's stages (`work::stages`, where the story's models take turns
with the others): Gemma plans every song wanted (`story.<hash>.txt` in its folder, a plan kept
is not asked again), then Qwen3-4B encodes their pictures' prompts, then
FLUX.2 [klein] draws them (`work::story::draw`) in the house style (the
felt-and-clay LoRA, merged into its transformer as it loads), then Depth
Anything 3 Small finds the scenes' depth, then SHARP and InfiniSplat make
each scene's 3D Gaussians, each in its own turn, and their limits are
measured; the story is made only after the last; a song no longer wanted
(out of the queue) is given up before its turns and between its
pictures. Before its first picture the picture model checks its fast
attention on the graphics card; where the driver computes it wrongly,
pictures use the slower attention and the status line says once that
updating the graphics driver fixes it.

The plan is two plain steps, each a chat of its own with Gemma 4 E4B,
thinking first (`core::story::ask`, in the owner's words): the song's
sung lines, numbered, split into scenes, one a verse (each scene's first
line), then a prompt for a diffusion model for each scene given its
lines. Each answer's JSON is read forgivingly (`core::story::repair`:
fences, words around it, a comma too many or missing, quotes left out),
then checked: step 1 fails where there are no scenes, a first line is
out of range or not after the one before, or there are more than 16;
step 2 where there are not as many prompts as scenes; an answer cut off
fails too. A failed try is asked again with another seed (Gemma draws
its tokens at a temperature of 0.6, `jodel_gpu::llm::Sampling`), three
tries in all; a step whose tries all fail leaves the song with no story,
said why. Each scene spans from its first line's start (the first from
the song's start) to the next scene's. Every try's words, seed, thought
and answer, and every picture's prompt and seed, are kept in the song's
model log beside its plan (`story.model.txt`, the one before
kept once as `.model-previous.txt`). A song with no timed sung line has
no story (it cannot be sung).

Every picture is FLUX.2 [klein] 4B's, 1344 × 768, its prompt the house
style's word (`jdfelt.`) and Gemma's prompt, nothing else. Each
picture's seed is the song's key's and the scene's (a song whose scenes
were drawn before songs had folders of their own keeps the key they were
drawn under, in `scenes/seeds.txt`), and its file is named by
what made it (the drawing's version, the seed, the size and its prompt),
and its `scenes.txt` by what it holds (`made HASH`): an unchanged plan
draws nothing again, a new one draws only what it changed. Each scene's
depth, heads and layers are derived once and kept
(`<picture>.parts` beside the picture, with its bytes' hash; a cache,
forgotten with the others, while the songs' scenes never are). The queue's caption, the
preparation view (the story built on the cover, each try's end and the
prompts told as they come) and the Karaoke tab and mode say each step as
it goes; the story icon lights once its plan is written, the pictures
icon once the scenes are taken apart. A round
plans no more songs than it can draw before the next (the song wanted
first is made first); a model that fails, or a file not read now, leaves
the song's story "not made now", said why, and tried again a minute
later. As a song plays, its scenes are made ready for the game's
backdrop from what was kept, on the processor alone, only while that
backdrop shows (at once if the story is finished while the song plays).
`--example story_scenes SONG FOLDER` puts a folder of scenes made
elsewhere in its song's place, takes them apart and makes them ready,
prints each scene's split and timings, and shows the song playing's
story held as when it plays. `--example story_make OUT --models DIR
--data PARENT SONG_FILE...` makes songs' stories as the player does (the
plans with their model logs, then every picture), into `OUT`, with
`OUT/sheet.json` for a contact sheet.

The voice plays at its level (as on the tab). Going in stops the song and
holds it at its start (with shift, it goes on where it is). Each song
waits for Next (`enter`, `space`, or a click on the gold Next button, an
arrow pointing right on it, at the right edge a little above the middle,
always above where the pointer brings the controls up; there whenever a song
waits, from the moment the mode opens, and beside a song's result with
the song it plays named under the diploma; the only Next there is to
click): "3", "2", "1" are counted a second each, numbers over the
lines that shrink and fade, and "1" ends as the first word is sung.
While a song waits, and for 2 s after Next, its title and artist show
alone, then fade out over a second; the first line then shows alone
until it is sung, the lines after it coming up with it. A song with an
intro plays at once, the title over its start and the count over the
rest; where the singing starts sooner than the title and the count need
(6 s), the music waits that much in silence. Until its words are timed,
a song is counted in before its start, its title staying. The count
follows what is heard, so it lands whatever the output's latency. It
comes again whatever started the song (shift into the mode, `N`, a
seek): before the first sung line as large, and after a break of 8 s or
more without singing, half as large in the same place at the top, apart
from the lines and never moving with them. A lyric line that only marks
a break (a note, an empty timed line, `[Instrumental]`, `(Guitar solo)`,
`*Interlude*` and the like) is kept as a break, several in a row as one,
and written as `♪` in our timing file; it is not sung, and the mode
shows one `♪` through each long pause. Only whole: heard from less than
three seconds before the words (the mode entered there, a seek), there
is none. A song's end holds the next one for Next; `N` skips to the
next one, held the same way; `space` pauses, and a song paused in the
game goes on after the same count-in. A song paused in Edit Mode (entering it neither
pauses nor plays it), one paused before Edit Mode came on, and one sought or
scrubbed while paused go on at once, for quick listening. The
words light up a little before they are sung, `karaoke_lead` in the
settings file (200 ms by default), so they can be read first; lines move
up into their places as the song goes on. The controls (a band of felt
along the bottom of the picture: previous, pause and
next, the time heard, the seek bar and the length as on the other
screens, the voice slider, the way out, and the keys under them) come up
over the bottom of the picture, never moving the lines or Next: only while the
pointer is near the bottom (the bottom 15 % of the screen, never less
than the bar and two lines) and while a slider or the seek bar is held
(no key brings them up), fading in and out over 0.2 s, and going 1.5 s
after the pointer leaves the bottom (or the window). The song's progress
along the bottom gives way to them: it sinks and fades in the first half
of their fade, and they come in the second (their seek bar and times
stand for it), so the two never show at once. The pointer hides as in a
video player: after 2.5 s without a move, the controls up or not; any
move shows it at once, and leaving the mode does too. It hides only over
the window, on Windows, macOS and Linux alike (iced's hidden pointer).
The seek bar does nothing
while a song is held for Next or counting in. `esc` is the only way
out: back to the tab, fullscreen ends, the voice still at its level,
playback where it is (a count-in under way is called off).

| Key | Karaoke mode |
|---|---|
| `enter` / `space` / a click on Next | Next (`space` pauses a song playing) |
| `N` `P` | skip to the song after or before, held for Next |
| `↑` `↓` | the voice 1 dB up, down (`shift`: 1 % of its travel) |
| hold `←` / `→` (`shift` too) | scrub: the song backwards / forward at twice the speed, heard as a record spun by hand (the speed eased over 0.3 s from where it was, through zero, and back when let go); let go, it plays on from where it got to, or stays paused there. Not while a song is held for Next or counts in (as the seek bar), nor for a song whose stems are not kept; the singing is scored as across a seek from where the scrub started to where it ended. In Edit Mode too (it stays on, the song paused where the scrub leaves it) |
| `i` / `r` | the next microphone / record 30 s for the echo canceller |
| hold `p` | the demo sings: a perfect singer in place of the microphone, to show the game off ("AUTO" in the corner); that song's score is no best and its singing is not kept |
| `b` | switch the story scenes between SHARP's and InfiniSplat's 3D Gaussians |
| `E` (or `home`) | Edit Mode: the song playing or paused as it was, its lyrics fixed with the mouse (above) |
| `esc` | back to the tab |

The browser lists folders and files ending in `.flac`, `.wav`, `.aif`,
`.aiff`, `.aifc`, `.caf`, `.m4a`, `.mp4`, `.mp3`, `.mp2`, `.mp1`, `.ogg` and
`.oga`. Each file's row shows a format chip, read from the file's headers
without decoding audio: `FLAC 44.1`,
`ALAC 96`, `WAV 48`, `AIFF 96`, `CAF 192`, and for lossy files the codec
and bit rate, `MP3 320k` (a VBR file's average), `AAC 256k`, `VORBIS 160k`. An M4A file
holding HE-AAC is listed with `?` and the reason (only AAC-LC plays).

### The Mixer tab

The Mixer tab (`tab` to it, the fifth of the ten) shows the mixer as a desk,
the whole width: a channel strip for the player, a narrower one for each
of its stems beside it (DRUMS, BASS, VOCALS, OTHER), one for the preview,
one for the karaoke game's sound effects (EFFECTS, where the window is
wide enough to take it without narrowing the others), the microphone's
strip, and the master at the right. The tall sections
line up as on a desk. Where the window is narrow the strips narrow (the
stems' to 56 points, VOCALS as VOX; the preview's without a scale of its
own), then the microphone's strip goes first, then the preview's, then
the stems'; in a window 640 points wide all but the microphone's show.
The arrow keys go through the strips drawn.

- **EFFECTS**: the karaoke game's sounds (a bubble's pop climbing a
  ladder in the song's key, the streak up a rung or lost, the rescue
  shot and the word it saves, a phrase's tier and the top's jackpot), played live by the
  player's own synth in the song's tempo and key, each started on the
  frame of the song its event is seen on (a rung's, a phrase's on the
  next beat, the jackpot on a downbeat clear of the singing); and the
  result's (its paper, pen, stamps and tunes, its count-up, gems and
  points, by the same synth). Each event plays a jingle, data: the theme
  says which (`events.toml`), the jingle is a file of the jingles'
  library (`player/jingles/`, built in, and yours: `docs/jingles.md`,
  made on the Sequencer tab), its instruments the instrument library's
  (the Synth tab's) as the theme swaps them (`swaps.toml`); the sound
  conductor (`sfx::conductor`) plays it, keeping where a jingle may land
  and what the streak holds. With the notes hidden (no bubbles shown) the
  game's own are not played, the result's are. They support the song and
  never overtake it: they follow the music's loudness one for one, so
  they keep the same distance under it in a quiet verse as in a loud
  chorus, never louder than their full level (below). Its fader is the
  user's own on top, 0 dB as set; it and the mute are kept in the
  settings (`karaoke_effects`, `karaoke_effects_mute`); down to −∞ or
  muted, none is played. While one sounds, the output is mixed; the
  microphone's echo canceller hears them as it hears the song.
  - *The music's loudness* is what the karaoke plays of the song (its
    stems with the voice at the Karaoke tab's default, the
    instrumental), integrated over the whole song as ITU-R BS.1770 has
    it (K-weighted, gated at −70 LUFS and 10 LU under the rest) and over
    time: its short-term loudness (EBU Tech 3341, 3 s windows every 100
    ms). It is measured as the song is prepared, in the step that takes
    it apart (as its stems are separated, the stems icon's step), and
    kept in the song's folder (`loudness.txt`); a song is ready to sing
    only once it is. A song whose stems were kept before (by an older
    player) owes that step again for its loudness alone: the stems kept
    are read through for it, never separated again; so does one whose
    voice default changed.
  - *The rule*: music at −11 LUFS short-term or louder takes the sounds
    at their full level (a word's pop peaking about −11.5 dBFS), never
    higher; quieter music takes them as many dB down as it is LU
    quieter, down to −20 dB (music at −31 LUFS or quieter, and
    silence). So a word's pop (about −21.9 LUFS momentary at full
    level) sits about 11 LU under the music wherever it is under −11
    LUFS, and further under where it is louder; the big moments (about
    −15.4 LUFS) about 4 LU under. The reference was set from the songs
    whose sounds sat right (pop and dance masters, about −11.5 LUFS
    short-term as played: their pops 10 LU under). The level lands in
    full on every sound: the synth's compressor hears each sound as at
    its full level, as if the level came after it.
  - *Where a sound is heard*: each sound (a pop, a jingle, a call) takes
    its level once, as it starts, from the quietest of the 3 s windows
    ending from where the song is heard then to 3 s later (so the 3 s
    before it and the 3 s after it both count: a sound at a drop into a
    quiet bridge is already down; seeks included), and keeps it while it
    sounds: no sound's level ever changes while it plays, and the
    synth's bus is not moved for it. The result after a song and a
    preparation's sound take the song's whole level (its integrated
    loudness by the same rule). While a song's loudness is not read in
    yet, the sounds are at −20 dB.
- **PLAYER** and **PREVIEW**: the name on a scribble strip (lit when
  selected), what the strip carries (the format; the player's LEAD row,
  lit while the track on air is heard, and while a transition mixes, or
  the track it left plays out what it holds, a NEXT row for the other
  one, each with the gain the transition's fade puts on it now; the key
  the song on air plays in, beside LEAD, while it is not its own; how full
  the ring is, and `↓` with the frames the next track dropped where it
  fell behind; the preview's two
  players A and B with the gain of each in dB, so a crossfade can be
  watched, `—` while there are none), a fader beside an L/R meter, the
  level, and `[M]` mute and `[S]` solo (while a strip is soloed, the
  others are silent). The fader is tapered to what is heard: +6 dB at the
  top, 0 dB at four fifths of the way up, then −6, −12, −20 and −30 dB,
  each 0.15 of the travel below the one before, −45 dB near the bottom and
  −∞ at the bottom, so most of the travel is where a change is heard
  (below −30 dB a stem is masked by the rest and a whole mix is faint, so
  −30 dB to −∞ gets only the last fifth). The meter beside it is on
  the same ruler, so the fader's marks read it in dBFS; above 0 dBFS (only
  with the fader above 0 dB) it is red: the overs. A level other than 0 dB
  shows in orange: the strip adds gain, or takes it away. Every change is
  a 20 ms ramp in the mixer, so nothing clicks.
- **DRUMS**, **BASS**, **VOCALS**, **OTHER**: the song's stems, strips
  inside the player's (its fader and mute act on them as on the file; a
  stem soloed silences the other stems, the preview and a sync's clicks,
  and the file once the stems are heard in its place: while the file
  stands for them, with none there yet or in a transition, it plays on;
  soloing PLAYER keeps them all). Each shows `muted`, or the Karaoke
  voice's gain on its lane, where that adds to its fader beside its meter
  on the player's ruler and its `[M]` `[S]` (`M S` where it is narrow). A bracket over them says how the stems
  stand: `● STEMS heard` (the desk plays them in place of the file: a
  stem's strip is touched), `○ STEMS ready` (made, the file heard),
  `separating…`, `loading…` (kept, being read) or `no stems`. With every
  stem's strip as it starts the file is heard as it is; the stem keys
  (above) are these strips' mutes.
- **MIC**: listened to, never played: no fader (`LISTEN ONLY`), but its
  meters as captured (IN) and with the singer isolated (VOICE), its port
  (hearing what the device plays, waiting for an output, or why it cannot
  hear), the echo canceller as an insert (`[ECHO]`, lit while on; a click
  or `e` turns it on or off: `karaoke_echo`, saved), how much echo it removes,
  how late the echo comes and whether it has learnt its way, and the
  clock bridge's drift (ppm), fill and dropouts. The lamps PITCH and REC
  are the game and the keeping of the singing (`karaoke_game`,
  `karaoke_keep`): yellow while set, green while they hear (in Karaoke
  mode). The microphone is open while this strip is selected (`←` `→`
  to it, or a click), and closed again when another is; until then the
  strip says it is closed. Without one it says so.
- **MAIN**: the device, its backend (shared, as every one is) and format,
  the LIMIT lamp (the limiter turned the gain down, held lit for a
  second), the samples clipped and the desk's clock, a big L/R meter, and
  VOLUME: the player's own volume (the master's gain over every strip, 0
  dB at most; `↑` `↓` and the wheel move it, as `alt+↑` `alt+↓` do
  anywhere; this run only). The master never adds gain above unity.

The meters are peak meters, the microphone's and the master's over −60
to 0 dBFS: green below −18, yellow to −6, red above; they rise at once and fall 20 dB a second, a tick
holds each peak for 1.5 s, and a lamp over each lights for 1.5 s when a
peak reaches full scale. They move by themselves while the tab shows, so
the window keeps drawing.

The file as it is stays the default: the desk adds no gain until a fader is
moved, and nothing of it is kept: every start is at 0 dB, unmuted, nothing
soloed. A new mixer (another device, an engine restarted) gets the faders
as they were set this run.

The tab is drawn in the window's own widgets (iced, [The
window](#the-window)): brushed panels, backlit scribble strips, buttons
that glow when on, LED-segment meters with their peak ticks, the caps
gliding to a level set by a key. With the mouse, a fader's cap follows
the pointer up and down while held, to the pixel (the pointer may leave
the track; a cap taken off its middle does not jump); a press elsewhere
on the track brings the cap there; within 5 pixels of 0 dB it is at
exactly 0 dB, as in a desk's detent (a key step across 0 dB stops there
too); a double click is 0 dB;
the wheel over a strip moves its fader by 1 dB (over the master, the
player's volume); a click selects a strip, and `[M]`, `[S]` and `[ECHO]`
are buttons.

| Key | Mixer tab |
|---|---|
| `←` `→` | the strip to the left, to the right (player, its stems, preview, effects, microphone, master) |
| `↑` `↓` | the fader 1 dB up, down (at −45 dB or below: off; from off: −45 dB; on the master, the player's volume, never above 0 dB) |
| `pgup` `pgdn` | the fader 6 dB up, down |
| `home` | the fader to 0 dB: nothing added |
| `end` | the fader off (−∞) |
| `m` | mute the strip, or not |
| `s` | solo the strip, or not |
| `e` | the microphone's echo canceller on or off |
| `i` | the next microphone |
| `-` `+` (or `=`) `0` | the key a semitone down, up, the song's own (shown on the PLAYER strip) |

The capitals keep their commands here (`M` the beat pulse, `S` stop);
`esc` does nothing on the tab.

### The Synth tab

The Synth tab (`tab` to it, after the Mixer) is a synth and nothing else:
it knows nothing of themes or the game, it makes **instruments**, each
saved by name: one to eight sounds struck together, its **layers**, each
a patch of the synth held in the instrument's own file (a plain one is
an instrument of one layer). On the left the instrument library, one
list: the built-in instruments, then your own (marked "yours"), a
built-in one you edited marked "edited", one of several layers marked
"layered", one with edits not saved with a dot, each with a ▶ that plays
it once. `/` (or a click on the field over it) searches it by name. A
click or the arrows load an instrument into the editor in the middle:
its layers, and the one shown's engine (a segmented choice of the
synth's ten), its envelope (its curve beside its four sliders) and its
parameters in their groups, each a slider over its range, a choice or a
switch, a value off the layer beneath (as built; your own: as saved) in
the accent. Each layer is edited on its own; one not as saved is marked.

Under the layers their actions, each faded where it does nothing, and a
▶ that plays the layer shown alone (`core::synth_tab::layers`). They
work on every instrument, built in or your own:

- **Add layer** (`+`) opens a list over the patch, searched as you type:
  **New layer** (a patch on the engine shown at its defaults, labelled
  after its engine) and every other instrument of the library. Another
  instrument's layers are **copied** in as they are now (a plain one's
  labelled after it, the brass's as its own two; a label taken is
  numbered, `Chime 2`), each linked to its original (below). The first
  one added is shown. An instrument has 8 layers at most
  (as many as the keyboard plays at once): one that would take it past
  that is refused, and why is said.
- **Swap** (`L`) puts another choice of the same list in the place of the
  layer shown (renaming the instrument itself stays the header's Rename).
- **Take out** (`-`) takes the layer shown out; the last layer stays, and
  an instrument taken down to one is plain again.

The layers all sound together, so they are kept in order by label, easy
to find. Each action is an edit of the instrument, one step of the
tab's history, saved, set back and dropped with its other edits: Save
writes the instrument whole (`instruments/Brass.txt` over the built-in
one, a section a layer); As built takes a built-in instrument back as
built; Discard edits drops them. No instrument is ever made for a layer,
and no instrument names another. The keyboard and the ▶ play the layers
as edited; the game plays them as saved.

**Copies stay linked.** Every sound (layer) has an id of its own, kept
in its instrument's file and never changed (renaming the instrument or
the layer keeps it). A copied layer remembers the sound it was copied
from, always an original: a copy of a copy links to the first one's
original, so links are one step deep. Beside the layers a tag says where
the one shown comes from: "copy of Chime · Chime" (its original's label
and instrument), "own, copied from Chime", "original of 2 copies". A
copy's edits stay its own until it is saved, and so do the original's;
then Save asks first, one question for all of the instrument's layers:

- Saving a sound whose copies elsewhere it changes: **Update copies**
  (`enter`) writes each copy's patch into its instrument (its label and
  id kept), **Only this one** (`shift+enter`) leaves them as they are.
- Saving a copy whose original is still there: **Update original**
  writes the original and the original's other copies, **Keep as own**
  keeps the copy as this instrument's own (the link stays in its file,
  but no sync touches it again, and a copy of it links to it).
- Both at once: **Update all**, or **Only this one** (its copies kept as
  its own).

A sync goes one hop and stops, and writes every instrument at most once,
all of them or none (one change through the library's journal). An
instrument with edits not saved yet is passed over, and the notice after
the save says so; a built-in instrument it reaches is written as your
file over it, as its own Save would. Two layers copying one original,
edited apart, withhold the update: the instrument is saved alone, and the
notice says why.
An older file's sounds get their ids written in once, the first time the
player reads it (its remarks kept), so a rename never loses a link. A copy whose original was deleted
stands alone and asks nothing. Save as makes every layer a copy linked
to its original; New and New layer make sounds of their own.

The header names the instrument and holds its actions, each faded where
it does nothing to it: **New** (an instrument on the engine shown, at
its defaults), **Save** (a built-in instrument's edit is kept as your
file over it, `instruments/<instrument>.txt` in the data folder, read
over the built-in one at every start; your own is written again),
**Save as** (the instrument as it is now, every layer, as a new one of
your own; its edits not saved go with the copy),
**As built** (lit whenever a built-in instrument is not as built: its
edits not saved dropped and your file over it taken away, the question
saying which of them goes; `ctrl+z` brings the edits back), **Discard
edits** (what is not saved dropped; `ctrl+z` brings it back), **Rename**
(your own instruments only; the jingles and the themes' swaps naming it
follow it) and **Delete** (your own instruments only, and not one a
jingle or a theme's swap plays). A name is asked
in the header and checked as you write it (a name another instrument
has, case aside, or one a file cannot have, is refused, and why is
said); Delete and As built ask first. The Sequencer tab's header is the
same. See `docs/themes.md` for the files.

At the foot a keyboard of two octaves from C4 plays the instrument
selected, as edited (every layer of it): a press holds the
key under the pointer (sliding from key to key), and the computer's keys
play it too, each note held as long as its key, the letters written on
the keys they play.

| Key | Synth tab |
|---|---|
| `↑` `↓` | the instrument above, below |
| `pgup` `pgdn` | ten instruments up, down |
| `home` `end` | the first, the last instrument |
| `enter` | play the instrument once (middle C) |
| `/` | search the instruments by name (`enter` keeps it, `esc` clears it) |
| `←` `→` | the instrument's layer before, after |
| `+` (or `=`) | add a layer (a list opens: type to search it, `enter` chooses, `esc` clears the search, then closes it) |
| `L` | swap the layer shown for another (the list opens) |
| `-` | take the layer shown out |
| `a` `s` `d` `f` `g` `h` `j` `k` `l` `;` `'` | the keyboard's white keys (held as long as the key) |
| `w` `e` `t` `y` `u` `o` `p` | its black keys |
| `z` `x` | the computer's keys an octave down, up |
| `C` | a new instrument (its name asked) |
| `K` | save the instrument's edits (asked first where it would update copies or an original: `enter` updates them, `shift+enter` saves it alone, `esc` leaves it) |
| `A` | save the instrument as a new one (its name asked) |
| `E` | rename your own instrument |
| `U` | discard the edits not saved |
| `del` (or `backspace`) | delete your own instrument, or set a built-in one that is not as built back (asked first) |
| `ctrl+z`, `ctrl+shift+z` (`ctrl+y`) | undo the tab's last change, redo it (`cmd` on a Mac) |

### The Sequencer tab

The Sequencer tab (`tab` to it, after the Synth tab) makes **jingles**:
short tunes of tracks, each track playing one instrument of the Synth
tab's library, its notes placed on a step grid and in a piano roll. Like
the instruments, the jingles are one library (`player/jingles/` built
in, `jingles/` in the data folder yours, over them; `docs/jingles.md`);
nothing of the game is in them (a theme says which jingle each event
plays: the Themes tab).

On the left the jingles' library, built in first, then yours, marked as
the Synth tab marks instruments, each with a ▶ that plays it; `/`
searches it. The header is the Synth tab's: New (one empty track of
notes), Save, Save as (the copy sounds as the original did: its seed
kept), As built, Discard edits, Rename and Delete (your own jingles only;
not while another jingle plays it inside it, nor deleted while a theme's
event plays it; a rename takes the themes' lines along).

In the middle, across the top, what is heard and how: **Play**, the
**transpose** an event would pass (only the tracks marked "follows
transpose" follow it), the theme whose swaps the instruments are heard
through ("heard in", the game's theme at first), and with no song's key
known "key: C major (no song)": every preview, the jingle and a note,
is heard in the song's key, else in C major; at its right a track added
(**+ Track**) and the one chosen taken away. Under it the tracks, a row
each, scrolled where they do not fit: its instrument and name, its `M`
(mute) and `S` (solo) for the previews (never saved; a silent track's
notes faded, the head saying how many are silent and why), its level,
its notes on the grid, every row's steps under the same bar numbers. A
press on an empty step adds a note at the track's pitch, on a note puts
the cursor there, and either takes the keys; a track's name chooses it:
its row **unfolds** in its place (its felt stretching, the rows below
sliding down, the track unfolded before folding back; its name again
folds it). Its head keeps its name, `M`, `S` and level, and beside them
its instrument a step either way (and what it plays in the theme heard
through), Rename (the keys write its name), **Alone** (the track by
itself) and **From cursor** (the jingle from the cursor's step on);
under it its piano roll on the same columns as the other rows (a note
dragged moves it, its end held makes it longer) and the note's panel
(fixed or a range, held or one-shot, in ticks or bars, its velocity,
pan, detune and voice). A track of notes timed by seconds (the reels
running down, a register's mechanism) unfolds into a piano roll on its
own columns: its seconds from its start in steps of 5 ms, a ruler in
tenths of a second, everything else as on the grid (From cursor plays
every track from the cursor's instant: in a seconds' roll, its
milliseconds). Then every track's lines and settings: whatever its file
can say is set there. Lines for what changes more than one setting or is
a list: a track's timing (the grid or seconds), degrees or a drum, its
scale and "follows transpose", a shower's bars or beats, a coin's
instruments and degrees, keyless notes and the jingle a jingle inside
plays (never one that plays this one); then its settings two a line
(when it plays, its start, register, the drum's note, spread, echo,
level by size, brightness, what calls it off, whether the jingle lasts
to it; a coin's clink, a shower, the glitter, the payout's climb, the
announcer and a jingle inside each their own). A track changed from the
grid to seconds, or back, is retimed as at 120 beats a minute: it sounds
as before at that tempo only, and a length in bars comes back in ticks.
A note pressed or placed sounds once on its track's instrument at its
pitch, and again at each new pitch it is dragged to.
| Key | Sequencer tab |
|---|---|
| `↑` `↓` | the jingle above, below |
| `pgup` `pgdn` `home` `end` | ten jingles up, down, the first, the last |
| `enter` | the keys to the grid |
| `/` | search the jingles (`enter` keeps it, `esc` clears it) |
| `h` | play the jingle (its muted tracks left out, its soloed alone) |
| `H` | play the track chosen alone |
| `m` `s` | mute, solo the track chosen in the previews |
| `[` `]` | the previews' transpose a step down, up |
| `C` `K` `A` `E` `U` | new, save, save as, rename, discard edits (as on the Synth tab) |
| `del` (or `backspace`) | delete your own jingle, or set a built-in one that is not as built back (asked first) |
| `ctrl+z`, `ctrl+shift+z` (`ctrl+y`) | undo the tab's last change (the jingle selected), redo it (`cmd` on a Mac) |

| Key | the grid (after `enter`, or a press on it) |
|---|---|
| `←` `→` | the cursor a step back, on |
| `↑` `↓` | the track above, below (the roll: the row above, below; off its top or bottom row the track above, below; into the roll by the edge you come in by) |
| `enter` | a note added there (heard), or taken away |
| `shift+↑` `shift+↓` | the note a degree up, down (heard) |
| `+` `-` (`shift+→` `shift+←`) | the note a step longer, shorter |
| `alt+←` `alt+→` | the note a step earlier, later |
| `del` (or `backspace`) | the note taken away |
| `r` | the cursor's track unfolded into its roll, or folded |
| `p` | play from the cursor on |
| `esc` | the track unfolded folded, else the keys back to the list |

### The Themes tab

The Themes tab (`tab` to it, after the Sequencer) is the one place that
knows the game. The themes are listed on the left (built in and yours,
each on its base); the one selected (the game's theme at first) shows
one of its two tables, each read through its bases, a row saying where
its value comes from (the theme's own line, a base's, or the default)
with **Set back** where it is a line of yours:

- **Events**: every event of the game (a word, a rung reached, a
  phrase's tier, the jackpot, the diploma's count …), each with the
  jingle it plays in the theme (by default the jingle named like the
  event; none such: silent). ▶ plays it as the theme plays it (its swaps
  applied, in the previews' key).
- **Swaps**: every instrument the theme swaps for another (Winter: the
  Chime for the Winter Chime), so the jingles keep their notes and only
  the timbre changes; the last row adds one. ▶ plays the instrument, then
  what it is swapped for.

A row's value is chosen from a list floating over the table (the
jingles; the instruments of the swapped one's kind), searched as it is
typed. What is chosen, and a row set back, is written to your theme in
the data folder (`themes/<theme>/events.toml`, `swaps.toml`;
`docs/themes.md`).

| Key | Themes tab |
|---|---|
| `↑` `↓` `pgup` `pgdn` `home` `end` | the rows |
| `[` `]` | the theme before, after |
| `m` | the events or the swaps |
| `enter` | the row's list (the add row: a new swap) |
| `h` | hear the row |
| `del` (or `backspace`) | set the row back (your line taken away) |

In an open list, the arrows move, typing searches it (`backspace` a
character back), `enter` chooses and `esc` clears the search or closes
it.

### The Shader tab

The Shader tab (`tab` to it, after the Themes tab, the ninth of the ten)
is a workbench for Karaoke mode's looks ([`jodel-looks`](../looks),
`docs/looks.md`). On the right the playing song's pictures are drawn
(its story's scenes as Karaoke mode draws them, whether the game is on
or off; without a story its cover, sharp and still; with no cover
either a built-in picture), the stage and its lyrics over
them, through the tab's look, moved by the song as in the game. On the
left a browser of every look: the presets by family (yours first), then
every pass as a look of its own under its pass family, searched as `/`
is typed; one picked is the stack edited in the middle: its passes (a click selects
one; `↑` `↓` `✕` beside it), the selected pass's knobs on sliders (their
ranges, units and meanings from the pass) and under each its driver
(`‹ ›` round the drivers, or still) and how far it moves it, and the
passes to add, by family. Under the picture what the guards measure:
the most flashes in a second lately, the lyrics' contrast, the stack's
cost against the budget (and what it dropped), the frame's exposure and
the strength the look draws at to keep it. An edit is the look's own:
it stays while you pick another (the list marks it `•`), each edit a step
`ctrl+z` undoes (the look and the pass it changed selected again). The
looks are kept as the Synth tab keeps instruments. Keep writes the
look's edits to `looks` in the data folder under its id: a preset's as
your edit over it (the preset is then shown kept), one of your own in
its file (the looks you kept as `my-…` copies before stay yours).
Discard edits drops what is not kept (`ctrl+z` brings it back). `del`
asks first: on a preset that is not as built it is As built (your edit
over it deleted and its edits dropped; `ctrl+z` brings the edits back,
the file stays gone until you keep it again), on one of your own it is
Delete (its file deleted, the next look selected; it cannot be undone).
A keep that cannot be written is said and stays an edit.

| Key | Shader tab |
|---|---|
| `↑` `↓` | the look above, below (drawn at once) |
| `pgup` `pgdn` | the family before, after |
| `home` `end` | the first, the last preset |
| `/` | search the presets (`enter` keeps it, `esc` clears it) |
| `[` `]` | the stack's pass before, after |
| `,` `.` | move the pass earlier, later |
| `backspace` | take the pass out |
| `K` | keep the look's edits (a preset's as your edit over it) |
| `U` | discard the look's edits not kept |
| `del` | a preset as built, or your own look deleted (asked first: `enter` does it, `esc` leaves it) |
| `ctrl+z`, `ctrl+shift+z` (`ctrl+y`) | undo the tab's last change (the look selected), redo it (`cmd` on a Mac) |
### The Story tab

The Story tab (`tab` to it, after the Shader tab, the last of the ten) is
a workbench for the karaoke's generated stories. It shows the song the
queue is about, or another queued song whose story is made (`pgup`
`pgdn`), and only reads its files. On the left its scenes as a strip of
thumbnails, the first at the top: a click (or `↑` `↓`) selects one. On
the right, above, the scene's span, the lyric lines it covers, the story
model's prompt for it and the picture's prompt as FLUX.2 klein was given
it. Below, its views as tabs: the FLUX.2 klein picture, its depth (as the
scene's job made it), then each maker's Gaussians (SHARP,
InfiniSplat: a maker added is a tab more), then the song's moods. A maker's view is the karaoke
backdrop's own scene drawing with its camera in your hands: drag to turn
it about the scene's middle depth, right-drag to move it across, the
wheel to move it in and out, `0` for the picture's own camera, `-` `=`
for the game's widest turn (±5°, the most the game turns either side).
It is never held to it; under the viewer the turn shows against it,
green within it. `h` shows the Gaussians' holes in magenta; the viewer says how
many Gaussians there are, how long they took to read and the time
between frames.

The moods view shows the whole song as CLAP2-S heard it: its energy (in
the accent) and brightness over time with its sections' starts marked
and the scene selected lit, each section's best three words, and a wheel
of the song's eight best words with the best in its middle. A song whose
story is not made shows its moods alone.

| Key | Story tab |
|---|---|
| `↑` `↓`, `home` `end` | the scene above, below; the first, the last |
| `pgup` `pgdn` | the queued song before, after whose story is made |
| `[` `]` | the view before, after (picture, depth, each maker's Gaussians, moods) |
| `0` | the viewer's camera back at the picture's own |
| `-` `=` | the camera at the game's widest turn, left or right |
| `h` | the Gaussians' holes shown in magenta |

## Code

| Module | |
|---|---|
| `core` | state, `Action`, `update(state, action) -> effects` (its concerns in `core::browse`, `core::queue`, `core::settings`, `core::work` and `core::help`), keymap; no geometry: what the window's size does to the keys and the pointer comes in as `core::Fit`; the Transition tab (`core::transition::tab`, the lanes it shares with Karaoke in `core::lanes`, the view of a stretch of time in `core::timeview`), the grid fixes (`core::grid`), the transitions' presets and plans (`core::transition`), the Karaoke tab and mode (`core::karaoke`, its sliders in `core::sliders`), the key the song plays in (`core::key`), the single prepare-before-play gate (`core::play_gate`), the Mixer tab's desk (`core::desk`: its strips, settings, the fader's taper, the meters' ballistics, the actions its widgets send) and the stems on it (`core::stems`: the stem keys as strip mutes on a bar of the head on air, when the engine reads kept stems, the Karaoke voice's lanes on both heads), a song's preparation as its workers tell it (`core::prep`: the key, the stems so far, the beat, the words, the story as it is planned, written and drawn: `Heard::Story`; the step each job is at, one source for every screen: `core::prep::doing`, `core::job_words`), the songs whose stories are made (`core::stories_wanted`: the queue's, once their lyrics are settled). Pure. |
| `view` | the presentation models the window draws (the list, the info, a song's preparation (`view::prep`: the queue's captions, the right column's view, its story slot), the bottom bar with the spectrum's plot, the Transition tab with `view::lanes`, which the Karaoke tab shares, the Karaoke tab and Karaoke mode's picture, the settings, the help, Now playing) |
| `app` | the running player: the engine and its desk, background workers, the spectrum (the mixer's monitor), cover; carries out the effects (`app::effects`), answers the window's frames (`app::frame`); the microphone and the singing heard through it (`app::mic`) |
| `desk_wiring` | the desk the engine plays on: a mixer that holds the device (`jodel_output::mixer`), the player's strip with its stems' strips inside it, the preview's, the engine on two lane inputs of them (its two heads: a transition's next track plays on the other); the Mixer tab's settings made on it, its look for a frame |
| `preview` | the preview's players, guests on the mixer (one per file, two at most): only the latest file loaded, crossfades on the mixer's clock, the song ducked and back |
| `browser` | folder listing, file details read lazily for the rows on screen (cached for the session), recursive search, folder walk |
| `config`, `cli` | the settings file and the command line |
| `spectrum` | FFT of the tapped output |
| `work` | the background workers and what they are built of (a queue their threads wait on, the lanes of what is wanted now and ahead, a job with a retry), their results coming back to the app through `work::outbox` |
| `work::rhythm` | the beat analysis in the background (decode, mono, resample to 22.05 kHz, [`jodel-rhythm`](../rhythm)), the waveforms, and their cache |
| `work::lyrics` | the tracks' lyrics in the background: from the file's tag, an `.lrc` beside it, the cache or LRCLIB, timed word by word, and kept (`lyrics.*` in the song's folder; the edits by hand in `lyric-edits.txt` beside them) |
| `work::scenes` | a song's story scenes, the game's backdrop: found where the drawing step leaves them (`scenes/` in the song's folder), each picture's depth on the GPU (`work::scenes::GpuNets`, Depth Anything 3 Small, the story's last step in the song's preparation), its heads held flat by the faces found (YuNet, built in), its nearness derived once and kept (`<picture>.parts` beside each picture; those an older player kept with layers read as they are); the song playing's made ready from what is kept on a thread of its own (`work::scenes::PlayingStory`); `gui::backdrop::scenes` draws them |
| `work::moods` | a song's moods over time by CLAP2-S's audio tower on the GPU (`jodel_gpu::clap`), the first step of the story's rounds: windows of 10 s every 5 s scored against the mood words' table (`words.txt`, made by `examples/clap_words.rs`), kept in the song's folder (`moods.<hash>.txt`); `work::moods::panel` for the Story tab |
| `work::look_strengths` | precomputed theme look strengths (`jodel_looks::guard::strength`) measured in background preparation and kept in `look-strengths.txt` in the song's folder so Karaoke playback only loads and draws |
| `work::picture` | the picture tools the story scenes are taken apart with: float planes, masks, depth as nearness, the palette, and their codecs |
| `work::art` | cover decoding and fitting |
| `work::loudness` | each song's loudness as the karaoke plays it (ITU-R BS.1770, `jodel_rhythm::loudness`): measured from its stems as they are separated (or the stems kept read through, where only it is owed), kept (`loudness.<hash>.txt` in the song's folder), and read in as the song is sung, for the game's sounds to follow (`sfx::conductor::calibration`) |
| `work::shine` | the original singer's phrases (the shine's yardstick): measured from the kept stems' vocals and kept as a song is prepared (`prepare`, on the lyrics' worker's thread for them: `work::lyrics::shining`), only read in as it is sung in Karaoke mode (`reader`); `shine.<hash>.txt` in the song's folder |
| `work::download` | the files the setup fetches, checked against their length and SHA-256 before they are put in place |
| `work::story` | the karaoke story's plan: a unit of work for the language model (Gemma 4 E4B, its thinking on, each token drawn with a seed at a temperature of 0.6) from a song's timed lyrics in two steps, each a chat of its own (`core::story::ask`: the lines split into scenes, then a picture's prompt a scene), each answer read forgivingly (`core::story::repair`) and checked (`core::story::read_split`, `read_board`), a failed try asked again with another seed, three tries in all, else no story; every try kept in the song's model log beside its plan (`work::story::log`), the plan kept (`story.<hash>.txt` in the song's folder), the model behind a `Writer` (`StoryModel` in `work::story::talk`, or a fake in the tests); `core::story` the plan's types, the two steps' words and JSON, the answers' checks and the scenes' times; `work::story::draw` the image model's two units of work (the prompts encoded, then the pictures painted, each kept by what made it, and the scenes described), `work::story::worker` the story's step of every queued song's preparation: the thread that runs the four in rounds by model over the songs wanted (the plan, the prompts, the pictures, the scenes taken apart), each turn a job of the GPU's stages (`Stage::StoryPlan`, `Stage::StoryEncode`, `Stage::StoryDraw`, `Stage::Scenes`) told to the app as `Job::Story`, the models held in `Kept`s registered there |
| `store` | what is kept on disk between runs: the two folders (`store::dirs`), a song's folder named by its bytes' hash and the index of the songs known (`store::song`), content-addressed piece manifests (`store::pieces`, `docs/song-pieces.md`), a move of the data folder (`store::mover`), the session and the queues saved (`store::session`), the singer's delays (`store::delays`), the best scores (`store::scores`), the singing kept (`store::keep`); the thread a store writes its files on, in order (`store::writer`) |
| `store::cache` | the schemas of what is kept on disk between runs, and their versions |
| `store::grids` | the beat grids fixed by hand, kept in each song's folder |
| `themes` | the themes as data (`docs/themes.md`): a folder a theme, the built-in ones embedded from `player/themes/` and the user's in `themes/` in the data folder over them a file at a time, each on its base; its two tables read through the layers (`themes::table`): `themes::events` the jingle each event plays, `themes::swaps` the instruments it swaps; `themes::catalog` every theme with its tables and the libraries' lists as the tabs list them; `themes::migrate` the older layouts taken in once (`core::themes_tab` the Themes tab, `view::themes` its model, `gui::screens::themes` its widgets) |
| `library` | a library of named things the user makes on top of the built-in ones, one set of rules for both (`library::Collection` read, `library::Library` written whole or not at all, `library::Shelf` as the window lists it): `instruments` (built in from `player/instruments/`, each one to eight layers, every one a patch as the synth writes it as text, in one file) and `jingle` (built in from `player/jingles/`); the writes and the themes' tables on one thread in `store::library`; `core::book` each as edited and kept; `core::header` the Synth and Sequencer tabs' header (New, Save, Save as, As built, Discard edits, Rename, Delete), one flow for both; `core::history` undo and redo, one history with a timeline per tab, each edit noted where the books keep it (the queue's where every change to it passes, `core::queue::edit`, and put back by an arrangement the engine answers, `core::queue::undo`; Karaoke mode's Edit Mode's where every change of a song's lyrics passes, `core::karaoke::edit`, and put back by Edit Mode on that song, a draft) |
| `store::looks` | the looks kept on the Shader tab (`looks/` in the data folder), a JSON file each (`core::shader_tab` the tab, `gui::screens::shader` its widgets, `gui::backdrop::song_look` the look over the backdrop on the GPU) |
| `work::story::inspect` | a song's story read whole for the Story tab, only read: each scene's span, lines and prompts, its picture, depth and Gaussians (`core::story_tab` the tab, `gui::screens::story` its widgets, `gui::backdrop::viewer` its viewer, the backdrop's scene drawing with the tab's camera) |
| `store::stems` | the tracks' stems kept (`stems.<hash>.bin` in the song's folder): their files, the store the engine reads them from, pruning to 30 GB |
| `gui` | the window, an iced application (`gui::window`); every screen but Karaoke mode in iced's widgets (`gui::screens`, the main screen laid out from the measures in `gui::metrics`; the Mixer tab `gui::mixer`; the covers `gui::widgets::cover`, the lanes `gui::lanes`); Karaoke mode in the window's own widgets too (`gui::screens::karaoke::mode`), its stage a widget of its own on the GPU (`gui::stage_view`, `gui::present`, `gui::stage`, `gui::stage::gpu`, a pipeline a group of shapes, `gui::stage::shapes` the shapes of its shader; what keeps it fast, held by tests, in PERFORMANCE.md) and its effects (`gui::fx`: an effect a module, registered by one line, its strength eased from the singing and moved by the music on a board, drawing at its points of the stage, its shaders held to its maths) |
| `tiers` | the phrase tiers, one table: a row a tier, all it takes and shows (its bars, colours, glow, sounds, sticker and the effects it lists) |
| `jingle` | the jingles as data (`docs/jingles.md`): a file a jingle, read through serde into the one model the conductor plays and the Sequencer tab edits (`jingle::edit`, `jingle::cursor`), checked (no two notes of a track on one pitch at once, in time order); `core::sequencer` the Sequencer tab (its grid, its previews: `core::sequencer::preview`), `view::sequencer` its model, `gui::screens::sequencer` and `gui::widgets::sequencer` its widgets; `events` the game's events, one table |

The window's font is Sarasa Fixed J (Iosevka's Latin with Source Han Sans
for Japanese, Chinese and Korean, each of those exactly two cells wide),
with Noto Emoji for emoji (monochrome, in the text colour), and Atkinson
Hyperlegible Next SemiBold for lyrics where they are drawn large (the
Karaoke tab's voice lane, Karaoke mode: a font made to be read at a
glance, proportional, set by its own spacing); all SIL Open Font License
1.1. They are built into `jodeldiplom` (about 16 MB), so
it is one file. They are in
`fonts`, with their licences and where they come from
([fonts/README.md](fonts/README.md)); `build.rs` takes them from there (or
from the folder `JODELDIPLOM_FONTS` names). Built
without them, the window uses the embedded Cascadia Mono
(`assets/CascadiaMono-OFL.txt`); `jodeldiplom --help` says which.
Characters none of these fonts has come from the system's fonts (Yu
Gothic, Microsoft YaHei, Malgun Gothic … on Windows, Hiragino and the
like on macOS, Noto CJK or whatever fontconfig picks on Linux). The size
follows the window's scale factor.

### The window

The window is an iced application (`gui::window`, iced's development
version pinned to a commit on the same wgpu as the rest of the player, so
there is one GPU stack): `core::State` is its state, keys go through
`core::keymap`, and the frames come at every refresh of the display for
input and while something moves smoothly, 60 a second on the Shader tab,
30 a second while only the spectrum and the clock move, four a second at
rest; while background GPU work runs, what moves by itself outside the
game (Karaoke mode, the Transition tab while music plays, a lane following
the playhead) at 30 a second (`gui::paint::cap`); the player's threads
wake it. The menus' felt and clay are drawn on the GPU
(`gui::widgets::plate`: one primitive a widget, one instanced draw of one
pipeline over two small swatches of wool and clay, `docs/look.md`), every
screen's, the Mixer's strips, meters (columns of clay LEDs) and faders
(knobs of clay) too; Karaoke mode's own pieces (the multiplier's clay
disc and its name's felt, the score's and the count-in's felt, Next's
clay) in the same felt and clay, by the stage's shader: the player needs
a GPU, and without one it says so and does not start. Each theme has a
felt of its own (Classic, and Plain under it, a deep warm burgundy;
Halloween purple, Winter a frosty blue-grey, Spring a soft dark sage,
Summer a deep teal, Fall a warm dark brown).

The words of Karaoke mode are strings of dough
(`docs/felt-plan.md`): a word over several notes is one flattened string of clay bent
along its notes (`gui::stage::shapes::dough`), into which the singing
pushes a second dough from the word's start, kneaded only at the front
where the two meet, by a compute pass on the GPU worked step by step as
the word is sung (`gui::stage::gpu::knead`: a mass-keeping push felt only
in a short zone at the front, at most two folds, the colours mixed as
pigments in absorbance, the string swelling where it is pushed and
keeping part of it, the leftover streaks of the old dough by how well the
word is sung). Sparkles and confetti are carried in with the pushed dough
and frozen with it; each glyph of a word's label is inked dark or light
by the dough under it, crossing over as the front passes, on a soft halo
in the other ink. Each song takes one pair of doughs from its
theme's (`dough.toml`, `docs/themes.md`), by its picture's colours or its
id. `examples/dough_words.rs` draws words in every theme, pushed part of
the way and sung through.

Karaoke mode makes it fullscreen.

Every screen but Karaoke mode is drawn in iced's own widgets
(`gui::screens`, what shows chosen there; `gui::pacer` around it all ticks
at the display's refresh from inside each redraw). The main screen is laid
out by iced in rows and columns from a few named measures in points
(`gui::metrics`): the tabs' header, the side pane (Browser, Queue,
Transition, Karaoke, Mixer, Synth, Sequencer, Themes, Shader, Story) with
the right column beside it (or the track's summary under it in a narrow
window), the Karaoke tab's voice lane, and the bottom bar; what the
window's size does to the keys (the list's page, the help's, the desk's
strips, the lanes' letters) is reported to the core from the same measures
(`core::Fit`). The covers are iced's own images in the places the screens
make for them (`gui::widgets::cover`: the art is scaled to the pixels it
shows at once for each art and size); the lanes are a widget in their part
of the screen (`gui::lanes`).

Karaoke mode is the window's own too (`gui::screens::karaoke::mode`): a
widget of its own fills the window (`gui::stage_view`, iced's shader
widget: the backdrop as the ground and the stage over it, `gui::stage`:
the lane, the lyrics, the count-in, the score, Next, the result; Next's
button takes the press), the controls' bar in iced's widgets over it.

The lanes draw on the processor only what they must: their columns sit on
a grid of whole pixels from the track's start (the view's start snapped to
it, within a pixel), so a view that scrolled is shifted by whole columns,
and only the columns new to it or whose marks changed (the playhead, the
cursor, a selection, a fade's curve) are painted, each in one pass; the
bar numbers are painted again only when they moved. A lane that follows
the playhead scrolls on the GPU, so most frames of a playing Karaoke tab
send nothing but where it stands. `cargo run --release -p jodeldiplom
--example frames -- [WIDTH HEIGHT SCALE] [FRAMES]` times what the window's
frames do beside iced's view headless, per screen: what the window's size
does to the keys and the lanes (default 3024 × 1890 at scale 2, a 16-inch
MacBook Pro's window maximised). The tests check that lanes framed one
after another give the pixels each would have painted afresh, on the
Transition tab through scrolling, seeking, a held view, a selection, a
transition's curves and a zoom, and, on a GPU, that the lanes and Karaoke
mode's frames drawn through the window's path off screen and read back are
those painted on the processor.

The icon (a dotted spectrum rolling off from one colour to another) is drawn by `src/icon.rs`: the window sets it at run time (on
macOS the Dock icon), on Windows `build.rs` builds `assets/jodeldiplom.ico`
into `jodeldiplom.exe` with `windres` (the target's
`*-w64-mingw32-windres` when cross compiling, or `WINDRES`), and the macOS
app carries `assets/jodeldiplom.icns` (the square on Apple's icon grid,
with a shadow). After changing the drawing, rewrite both files with
`cargo run -p jodeldiplom --example icon [PREVIEW_DIR]`; tests check they
match.

`macos/make-app.sh` builds the app (`Info.plist`, the binary, the icon and
the fonts' licences) and signs it ad hoc; `scripts/bundle.sh` calls it for
the macOS bundle. The app is not notarised: after the first attempt to open it,
allow it under System Settings, Privacy & Security (Open Anyway).

### What is kept on disk

Each kind of file the player keeps between runs has a schema with a
version, in `src/store/cache.rs`; where they are kept in the data folder
(a folder a song, `src/store/song.rs`) is a schema too, `layout`, and the
index of the songs another (`song-index`):

- analyses and waveforms (`beats.<hash>.txt`, `beats.<hash>.wave` in the
  song's folder; see `docs/song-pieces.md`);
- the tracks' stems (`stems.<hash>.bin` in the song's folder), written by
  background preparation so a track is separated once: everything that
  plays stems (the stems read beside the file for the desk, from any
  frame: a seek, a jump; a transition; Karaoke) and the lyrics timing
  reads them back (stems are never separated live during playback). About
  26–28 MB a minute of music (16 bits with a scale per block, coded
  losslessly; `jodel_playback::stem_file`), kept under 30 GB, the least
  recently played going first;
- lyrics as found, "none found" records, timed lyrics and lyrics as
  edited, timed (`lyrics.<hash>.lrc`, `lyrics.none`,
  `lyrics.timed.<hash>.lrc`, `lyrics.edited.<hash>.lrc` in the song's
  folder);
- lyrics edited by hand (`lyric-edits.txt`, beside them);
- grids fixed by hand (`grid.txt` in the song's folder);
- precomputed theme look strengths (`look-strengths.txt` in the song's
  folder);
- a song's moods (`moods.<hash>.txt` in the song's folder).

A text file starts with a header naming its schema, its version and the
player that wrote it (`jodeldiplom-cache analysis 1 by jodeldiplom 0.1.0`).
The waveforms and the stems carry their version in their own first
bytes.

The contract:

- A cache file is read only in the schema version this player writes.
  Any other is made again; the player's own version plays no part.
- A change to what a schema's files hold, or how, raises that version.
  `tests/suite/schemas.rs` holds every version's sample in `tests/schemas/`,
  byte for byte, and fails on any change to what is written. The fix is
  to raise the version, then run the tests with `UPDATE_SCHEMAS=1`; that
  adds the new version's sample and never touches an old one.
- While a version stays, every player reads the files of it, whoever
  wrote them.
- Files from before there were headers count as version 1 for the
  user's own files (beat grids, scores, delays, lyric edits); a cache
  without a header counts as missing and is made again.
- Grids, scores and lyric edits are the user's work, so a new version of
  any still reads all the older ones (the scores' versions 1 and 2 and the
  grids' version 1, which named a song by its path, through the start-up
  take-over).

How a file's contents were made is versioned apart from its schema:

- an analysis by `jodel_rhythm::VERSION`, which is in its file's name, so a
  new analysis is made afresh;
- timed lyrics by their aligner, which the file names; lyrics as edited,
  timed, by their aligner too and by the edits they were made with (a
  hash of their words and times set by hand).

## Finding what holds it up

With `JODELDIPLOM_TRACE=FILE` set, the player writes a timing trace to
`FILE`: the window's start (iced's, the app's), and every update or frame
that took longer than 30 ms, with what it was. Slow work belongs on a
thread of its own; the trace says which. Every 5 s it also writes a line
on the window's frames: how many, how many came late (the frame before
the last was not through the GPU by the next one, or its tick missed a
refresh), the longest gap, how long drawing and handing the changes to
the GPU took, and how background GPU work gave way (refreshes missed
while it was on the GPU, how many of them found the window starved, its
rests, the share of the GPU it keeps to now and the size of its pieces).

The window comes first on the GPU: every network runs in submissions of
about 5 ms (`jodel_gpu::pace`). Background work (the analyses, the lyrics'
timing, the queue got ready, the stories) keeps one piece's worth on the
GPU at most while something on screen moves (submissions of half a piece),
and otherwise runs flat out; while the window is starved of the GPU (two
refreshes missed within a second while it was on the GPU, as while the
Mac's `nextDrawable` waits behind other work) its pieces shrink, down to
1.5 ms, and only then it rests, to a share of the time no less than half
(a tenth in the game: Karaoke mode, the Transition tab while music plays,
a lane following the playhead); five seconds after, a step a second comes
back. Karaoke mode takes the card (`work::stages`): while it holds it, no
background GPU job starts — not even for the song sung (what it needs was
prepared before) — any running job stops at its next submission and is
queued again in its old place, and every model not at work is let go;
leaving the mode, the work goes on in its order, the models loaded again.

`--diag` prints the build, the system, the settings, the output devices,
the microphones (and two seconds of what comes in from karaoke's one), the
speech model, the GPU, and the last analyses.

## Testing

`cargo test -p jodeldiplom` needs no device and no window: the core
(update, keymap, the window's size as the core hears it at several
sizes), the screens' models as text outlines compared with
`tests/snapshots/` (rewrite them with `UPDATE_SNAPSHOTS=1` after an
intended change), the screens in iced's simulator, the browser on a temporary
folder tree, the whole app playing the PCM fixtures (`tests/fixtures/pcm`) into a null
output, and the window's pixels drawn headless.

`cargo run --release -p jodeldiplom --example stems_kept -- FILE [OUT.stems]`
keeps a track's stems as the queue does and reports what it costs: the
time, the file's size, how fast it reads back, and how far it is from
separating the track again live.

`cargo run --release -p jodeldiplom --example shots -- OUT_DIR` renders every
screen to `gui-*.png` as the window draws it (`Gui::view` through iced's
headless renderer: iced's widgets, and in Karaoke mode the stage
the GPU draws), at 1280 × 800 at scale 1 and as
`gui-*-hidpi.png` at 1512 × 982 at scale 2, and the outline of its models
to `gui-*.txt`, with a fixture track playing into the null output.

`cargo run --release -p jodeldiplom --example view_cost -- [FRAMES] [--budget MEDIAN_MS WORST_MS]`
times what building the window's view costs a frame (`Gui::view`, laid out
and drawn headless at 1512 × 982 at scale 2), for the screens drawn by
iced's widgets: the main screen (also on a folder of 2,000 files: only
the rows in view are made), the queue and the Mixer tab.

`cargo run --release -p jodeldiplom --example beats -- [--methods flux,network] [--beats] [--levels] [--presence] [--clicks OUT.wav] FILE...`
analyses files as the player does (with the methods given, default both).
For each file it prints the tempo, the
confidence, the regions where the beat is unclear, the bars found, the
grid chosen and how the beats group it (`×⅓`: a beat every three of its
beats), and every candidate's tempo and agreement. `--beats` lists the
beats with their local tempo (`|` marks the first beat of a bar).
`--no-stems` makes the cues listen to the mix; `--stems DIR` writes each
file's four stems to DIR as WAV, to hear the separation.
`--levels` prints what each cue of the meter said about each grouping.
`--presence` shows every 10 seconds how present the drum and bass stems
are and how much the drum stem's candidate has a say there; `--wave`
prints every 10 seconds each lane's peak level, as the Transition tab draws it.
`--clicks` writes the last file as WAV with a click on every beat,
higher on the first beat of a bar, so the beats can be checked by ear.

`... --example beats -- --truth LIST [--fit | --compare]` compares the
tempi of a list of tracks with ones a listener tapped (a tempo, a tab and
a path per line; `?125` for a believed tempo, `-` to only report) and,
with `--fit`, searches the meter's weights for the most right ones.
`--compare` scores the list without and with the drum stem's candidate
and lists the tracks whose result changes.

`cargo run --release -p jodeldiplom --example transition -- FROM INTO OUT.wav [--preset fade|drums|bass|vocals] [--stretch] [--bars N] [--rate HZ]`
plays a transition from one track into another into a memory output in
real time (no device) and writes it to a 24-bit WAV file, from twelve
seconds before the window to ten after the next track is back at its own
tempo. The window is `--bars` bars (default 8) about half a minute before
FROM's end; INTO comes in at its first bar. It then analyses the file and
says how far its beats are from where they belong: before the window
(FROM alone: how close the analysis itself gets), in the window (FROM's
beats) and after it (INTO's, along the time map).

`cargo run --release -p jodeldiplom --example stems_at -- FILE [--from SECONDS]`
plays a stereo FILE from `--from` (default 60 s) through a desk (the
player's strip with its stems' strips inside it) into a memory output in
real time (at the file's rate), its stems made on the GPU beside it; 4 s
in it mutes the drums' strip on the first bar at least 0.1 s on (the
stem keys' way) and unmutes it on the first bar a second after that, and
says how far from those bars the changes were heard (found in what was
played less the file).

`cargo run --release -p jodeldiplom --example voice_set -- LIST OUT` makes
the training material of the karaoke meter's voice isolator
(`jodel_output::isolate`): for each song in LIST (one path a line), its voice
and its band (the mix less the voice), separated on the GPU, mono at
16 kHz, 16-bit, as `OUT/{id}-voice.wav` and `OUT/{id}-band.wav`, with a line
of `OUT/index.tsv` each; a run stopped goes on where it was. The network is
trained from them outside the repo.
