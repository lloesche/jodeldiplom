# Later

Work agreed on but not started, roughly in the order it was raised.

## Karaoke

- **The song's objects in the game, not in the story:** a few objects
  per song (motifs the plan would be asked for; its art and motifs
  were dropped on 2026-11-29, nothing read them) replacing the game's generic
  graphics where it already puts things: the coin out of a word hit,
  the rungs' fountain and Diva's rain, the marquee's bulbs, the
  diploma's border and seal, a burst at a scene's cut. Never drifting
  over the picture (tried: it looks pasted on). Never a square or boxy
  object that looks cut out of something: drawn as one isolated object
  (no background, card, frame or label), glowing ones on black and added
  as light, and refused when its outline is box-like (straight runs
  along its edge, its box mostly filled).
- **The Synth tab's layers:** the layers a tier or rung switches on are
  shown over the sound, not edited there (they are the tier table's
  rows); if they should be tried out on the tab too, a row's layers
  become user data the way the patches are.

- **A theme as one file** (the owner, 2026-11-27): rework theming so a
  theme is a single file (YAML or similar) holding everything, loaded
  from disk instead of compiled in: its assets, its sounds' patches (in
  the Synth tab's patch text), its colours, fire, bulbs, coins, grade
  and effects. Also instructions for the story's language model, so a
  theme can have stories of its own, and its shaders' settings over
  every story (Halloween's foggier, say).
  Today the theme's sounds are already swapped by atom
  (`Theme::sounds`) and the Synth tab's patch files are read over them,
  but the built-in themes are Rust constants and the conductor's
  patterns (when a sound lands, the arpeggios) are code.
- **Reading the stanza breaks** (`jodel_lyrics::Line::stanza`, kept since
  2026-12-02 from the text's blank lines; nothing reads them yet), for
  the story's scene cuts or the karaoke: the first reader must carry the
  flag through the edits (`LYRIC_EDITS`, the user's own data: a version
  bump that still reads version 1), decide what happens when a stanza's
  first line is deleted in the lyrics editor (the next line starts it, or
  the stanza joins the one before), and know that the found and timed
  lyrics kept before the breaks (`lyrics` 3, `lyrics-timed` 5, read as
  current) cannot tell "no stanzas" from "written before stanzas" until
  the song's lyrics are fetched or timed again.

## Data folder

- **A size limit and eviction for the songs' folders** (the owner,
  2026-11-29): at 160k queued songs the heavy work (stems, stories) must
  stay on demand, with a size limit and eviction over the songs' folders
  (today only the stems are kept under 30 GB), and the index of the songs
  (`songs/index.txt`, written whole) kept small enough.

## Themes

- **Fall's diploma on the Mac** (2026-11-29, M4 Max, 4a91bf5): 12 of 1024
  diploma frames over 4 ms and p99 4.04 ms (Spring 3, Summer 5, Classic
  2-3; their p99 3.88-3.93). The worst frame (0.58 s into the reveal) has
  only 22 shapes, so look at the leaves' backdrop shader and the wreath
  trim in the per-pass table (`frame_cost --theme fall`).

## Looks

- **Embroidered titles and lyric pills** (2026-11-29, from the felt-and-
  clay research; the menus and the stage's own pieces are felt and clay
  since 2026-11-30): embroidered text only as whole words baked once
  (32 px and up), never per glyph; the lyrics stay plain, on a soft felt
  pill where they lie over a busy picture.
## Faster inference on Apple's GPUs (jodel-gpu)

Measured on the owner's M4 Max (Metal, the f32 path), 2026-11-28:

- **Gemma's step, past its one-row matrix multiplies**: those reached the
  70 to 101 tok/s others get on the same chip (74.2 where it was 50.4,
  shaped as llama.cpp's Metal kernels). What is left: the residual steps
  (1.39 s of a 512-token answer, three single-workgroup dispatches a
  layer) and the cost of each of the 564 dispatches a step.
- **Gemma's prompt** on Apple's 8x8 matrices, as klein's multiply and
  attention already are (339 tokens a second at 12K today).

klein is within what others measure on the same chip (about 24 s a
picture; 18 to 27 s at about 1 MP), so nothing is open there.

- **klein's first picture still bursts on the 5080** (2026-11-28, the
  frames probe): five or so frames of 24 ms in a row, once a first
  picture, in 6 of 8 runs with submissions sized by their costs and 1 of
  5 before. Traced in one run to single dispatches on their first use
  running 7 to 17 times their estimate (one slice estimated at 10 ms took
  120 ms, at the decoder's start): no pace sizes one dispatch. Find what
  the first use waits for (the decoder's buffers made resident, a
  pipeline compiled late) and whether its first submissions can touch it
  first. The Mac's frames were clean (klein's first picture 13.2 ms at
  most).
- **Gemma's prompt cut by the pace's correction** (2026-11-28): its
  multiplies and attention are cut at their path's measured rate
  (`llm::plan::cost`), so on a GPU slower than the one measured each
  slice is as much longer, and no pace can split it. A prompt is planned
  for each prompt: cut at the rate over what the prompt's pace has
  learned (its estimates of the arithmetic over their time, one at most),
  with slack in the room (`ContextPlan::peak_bytes`) for the dispatches
  that adds.

## klein's decoder in bands (jodel-gpu)

The drawer's least memory (2026-12-01, `gpu/src/image/bands.rs`): on a
card whose room does not hold a picture's whole plan, the decoder's last
two stages run in bands, in a pass for each group norm. Same pictures,
4.46 GiB at the peak, but 4.90 s a picture on the 5080 where it takes 3.62
s whole (39 TFLOP more: each stage made again for every norm).

- **Checkpoints instead of taller bands:** where the room has bytes to
  spare past the least memory (an 8 GB card's stages have 5.7 to 6.0 GiB,
  the least memory takes 4.46), keep a stage's resnet outputs whole as
  checkpoints (at 1344 × 768 a full-size one is 504 MiB, a half-size one
  252), so each norm's pass works out its bands only from the latest one
  rather than from the stage's input. Spend a room's spare bytes on
  checkpoints, never on taller bands: the passes, not the bands' overlap,
  are the cost (one checkpoint after the last stage's first resnet would
  save about 11 TFLOP). The drawer then plans by its room again: the least
  memory, plus checkpoints while they fit.
- **One description of the decoder's tail:** `bands::Stage` describes the
  last two stages' convolutions and norms again beside `vae::Planner`'s
  resnets and the end of `Vae::plan_decode`, and the bands are hooked in
  by the block's index. Make `Stage` the one description, the whole plan
  its degenerate schedule (one band, each norm's statistics right after
  the step that makes its map, the output written in place). Not done:
  the whole plan reuses a stage's input buffer for its resnets once the
  upsampling has read it (the three buffers rotating), which the stage's
  roles (its input held for every pass) do not express, so the whole plan
  would grow (126 MiB at 1344 × 768: the middle attention's slot taking a
  half-size map) and gain two copies; it needs a role for the input that
  frees after the first step, then the same PNGs and 3.62 s a picture
  checked.

## From the whole-codebase review

Refactors, roughly in the order they unblock each other.

- **Settings as one table** (parse, print and merge from it), embedded
  covers keyed by all their bytes, folder listing out of `app.rs`.
- **One atomic writer** for downloads, the mover and setup; the mover's
  "still to move" figure.
- **Output structure:** the mixer's run split, inputs publishing their
  own clock, one backend bootstrap.
- **Targets offer a format, not a set**, then float audio end to end
  (dither and the pack modes gone).
- **The player crate split**, starting with a pure `jodel-karaoke`
  (singing, shine, bubbles, the tier data); pitch tracking off the UI
  thread.
- **Layout, view and the iced port's last items (W-L):** `Pane`, the
  view's module split, module grouping; after the Karaoke clean-up.
- **A nightly GPU run** (`shader_check`, `frame_cost` budgets) on the
  owner's machine.
- **The rest of the tests on the wall clock** onto the test's time
  (`SimClock::Manual`, `AppClock::stepped`): the sync's measured delay
  (`player/tests/sync.rs`, a microphone in real time too), the transition
  and stem mutes through the whole player (`app.rs`, `desk.rs`), the
  mixer's own tests in real time (`output/tests/mixer.rs`, `lanes.rs`,
  `link.rs`). A seek's flush first: it waits for the device to take what
  is mixed, which a device on the test's time does only as the test moves.
