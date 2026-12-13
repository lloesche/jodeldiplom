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

- **The rest of the theme as data** (the owner, 2026-12-02): instruments,
  jingles, events and swaps are data since 2026-12-03 (`docs/themes.md`);
  left are the colours, grade, effects, the story's instructions, assets
  and a theme's own look settings.
- **The diploma's sheet, pen and call sounds as events** (2026-12-03):
  they are played in code on instruments of their own, with the theme's
  swaps (`sfx/conductor/sheet.rs`, `pen.rs`, `call.rs`); make them events,
  each playing a jingle a theme maps, as the game's are.
- **The text the lyrics edits were made from, in the edits file**
  (undo stage 4's re-review, 2026-12-04): whether a song's lyrics are as
  found (no edits written on Save in Edit Mode) needs the text as found,
  which the worker takes from the cache (`lyrics.txt`, tags, a sidecar).
  Where it is outdated or missing Edit Mode treats the song as
  edited and keeps writing its edits, so nothing is lost, but it cannot
  tell. Keep the base text inside `lyric-edits.txt` (a version bump of
  `LYRIC_EDITS`, the record's, that still reads every older version) so it never depends on the
  cache.
- **Reading the stanza breaks** (`jodel_lyrics::Line::stanza`, kept since
  2026-12-02 from the text's blank lines; nothing reads them yet), for
  the story's scene cuts or the karaoke: the first reader must carry the
  flag through the edits (`LYRIC_EDITS`, the user's own data: a version
  bump of the record that still reads every older version), decide what happens when a stanza's
  first line is deleted in Edit Mode (the next line starts it, or
  the stanza joins the one before), and know that the found and timed
  lyrics kept before the breaks (`lyrics` 3, `lyrics-timed` 5, read as
  current) cannot tell "no stanzas" from "written before stanzas" until
  the song's lyrics are fetched or timed again.

## Lyrics timing

- **Voice without words** (the owner's evidence, from 2026-12-10): where
  the voice stem sings and no word is placed, the timing or the text is
  wrong. Cases to fix, then keep as checks (bars as the Transition tab
  numbers them):
  - *My Immortal* (Evanescence): "still · have" (bars 26–27), "have"
    starts at bar 27, not right after "still" (the speech model hears
    "have" surely two seconds early, and nothing in the voice marks bar 27
    but its level rising; the notes step then gives "all" what the owner
    hears as "have"); "all · of" (bar 23), "of" starts on the note after
    the held "aaall" (about 65.3 s), not after the dip at 65.45 s where the
    model hears its "v".
  - *Here Comes the Rain Again* (Eurythmics): "Walk with me" (bars
    70–71), "Walk" put on the backing vocals' "shuwap" before the line.
- **A consonant's dip in loud singing ends a word** (found 2026-12-10):
  in *My Immortal*'s "alone all along" (about 183–186 s) the "l" of
  "alone" dips 13 dB for two frames, just past `notes::DIP`; "alone" stops
  there and its held "lone" is left between the words. A dip that ends a
  word might need to be longer than a consonant's (three frames or more),
  measured on the research sets.
- **Lines put in where they were heard** (`jodel_lyrics::repeats`,
  2026-12-10), what is left:
  - *Taken out, then the text as found in a later session*: the edits keep
    no marks, so Edit Mode begun on them cannot tell a line put in from
    the text's; an edit that leaves exactly the text as found writes no
    edits, and timed as found the lines come back (taken out again they
    stay out). The worker could send the lines the found timing put in
    (its timing file keeps them) for Edit Mode to compare with.
  - *Marks go with the first edit*: an edited song is timed as its edits
    say, without marks, so the marks are gone once the first edit's
    timing comes back (nothing shows them since the lyrics editor went,
    2026-12-10).
  - *A line pulled into a mark*: Juli's "Kurz vor der Sonne" has its rap
    (121.5–148.5 s) rightly marked as words missing, but "Ganz schön
    einsam ist" moved into it (128.2 s).
  - *A repeat in the fade-out*: Diddy's "Can't Nobody Hold Me Down" gets
    its last chorus line put in at 226.5 s over a fading voice.
  - *At most eight times in a row* (`repeats::TIMES`): Yuksek's "Off The
    Wall" uses all eight.
- **Two fixes to the joint choice of each word's times**
  (`lyrics/src/decoder.rs`, tried 2026-12-13, not landed): they moved no
  word of the 20 Jamendo songs, so they wait for the next maker that
  changes something, as a policy choice with the version before frozen.
  - *An attack cut that costs less the deeper it goes*: the penalty
    (`CLIPPED_ATTACK`) applies only while the cut is still before the
    letters the path heard; past them it drops away (fitted 1.0–2.0, letters
    1.3–1.9, confidence 0.6: a cut to 1.2 costs 1.2, to 1.4 costs 0.5).
    Charge it whenever the letters start after the proposal's start.
  - *A heard word left out when every span is refused over silence*: the
    skip edge is then the only step. Offer the spans refused only for
    silence, at a cost, but always push the omission too and price the
    rescued spans against it (one can cost about 7 against omission's 5,
    and it can squeeze a sung neighbour).
- **Lyrics with under a quarter of their words spellable lose the CTC path**
  (`ctc::align_path`, the 25 % guard): English lines in such a song are
  spread, not aligned. Dropping the guard gives the spelt words a raw span,
  and `phrases::multilingual` then refuses every glimpse run with such a
  word in it, so mixed-script lines would lose the recogniser's timing;
  that needs changing too, measured on songs the Jamendo set does not have.

## Story scenes in 3D

- **The backdrop's Gaussians on the Mac** (2026-12-07): `make test` on the
  M4 Max runs the backdrop's splat tests (the radix sort's `scatter` with
  its barriers in a fixed loop); then make a story's scenes there and look
  at the Story tab.
- **SHARP on the Mac.** `make test` on the M4 Max runs the vision tests
  (the shared `fold256` reduction changed for every kernel set) and
  `gpu/tests/sharp.rs`, SHARP whole on the generated scene (a 1.2 GB
  binding, a 1.4 GB weight network in one binding, conv row tiles up to
  36,864 workgroups along y); then make a story's scenes there.
- **InfiniSplat on the Mac.** `make test` on the M4 Max runs
  `gpu/tests/infinisplat.rs` (the generated scene made into Gaussians and
  seen in 3D) and the vision tests: the new `gather` and `blend`
  kernels, the sigmoid flag of the convolution, the rope table with prefix
  tokens, Depth Pro's head made in bands; then
  `examples/scene_gaussians.rs` on a copied song for its time a scene.
- **Vision on Apple's 8 × 8 tiles** (2026-12-08): the vision networks now
  run their multiplies and attention on the shared tensor-core kernels.
  On the M4 Max run `make test`: the kernels validated for Metal 2.3–4.0,
  convolution and attention on both precisions (`attention8` with 64-wide
  heads has never run on real 8 × 8 tiles), and new since then the
  weights in f16 (`unpack2x16float`), the sums stored transposed
  (`coopStoreT`) and `gemm_coop_rows`' overridable constant; and
  klein's picture whole and in bands (`tests/klein_bands.rs`: its
  attention kernels now take their layout as numbers).
- **InfiniSplat's look.** On a real scene (2026-12-08) its turn shows a
  faint copy of a near figure on the background just behind it, and the
  figure moves more against the background than in SHARP's (the same
  geometry as its authors' code makes: checked stage by stage). Likely
  the points at a figure's edge, whose depth is between the two; compare
  across songs and judge whether to drop or fade the Gaussians there.
- **SHARP in 8 GB.** It takes 1.31 GB of weights (f16 on tensor cores;
  2.62 GB in f32) and 4.47 GB working (5.78 GB), tight on an 8 GB card. Pack its weights to
  8 bits on the user's machine (as Qwen3-ASR's are packed to 5), keep the
  full-precision run to measure what 8 bits cost.
- **SHARP's and InfiniSplat's colours** are kept as sRGB bytes and
  blended so; their own renderers blend in linear light. Compare on real
  scenes whether their edges look darker than their own renderers', and keep
  linear colours if they do.
- **The Gaussians' cover.** They stop at the picture's edge. Since
  2026-12-09 a scene's move shrinks rather than zoom in past 1.3×, and only
  a scene whose still camera already needs more is zoomed in further (up
  to `COVER_MOST`, 4). A wider SHARP input or a ring (the picture's edge
  repeated) would leave more room for the move.
- **The framed cover still builds on the window thread:**
  `ground::framed` takes 65 ms at 1440p and 148 ms at 4K (RTX 5080,
  2026-12-08) on plain Start's wait and a song's end. Make it on a
  thread like the stage's painter, or on the GPU.
- **SHARP's principal point** (its camera's) is moved to the picture's
  middle by sliding each Gaussian's centre; its spread is not
  sheared with it (a fraction of a pixel near the edges). Shear the
  covariance too if it shows.
- **The 3D Ken Burns on real songs:** each scene now turns up to 10° about
  its subjects' depth (a far sky slides a median 13 % of the width behind
  the subject over a move, 2026-12-09, was 7 % at 5°), its look going from
  one subject to the next, paced in glides of two bars
  (`gui/backdrop/glide.rs`), and the beat and the kick's thump move the
  camera in rather than zoom, so the near pops against a still far. Watch
  on real songs whether that reads in bass-heavy songs, how the fill
  behind people holds at the move's ends (a soft smear at ±5°), and
  whether the deeper cover (median 1.155×, was 1.08×) costs detail. Long
  scenes still drift slowly (a median third of a per cent of the width a
  second); if that stays unseen, the turn could follow the scene's length.
- **The camera limits against the owner's eye** (2026-12-10,
  `gui/backdrop/splats/quality.rs`): the measure holds most of the owner's
  verdicts, two not yet. *Gettin' Jiggy wit It*'s third picture (counted
  from 1, as the Story tab numbers its scenes) measures a turn of ±1.6,
  where even ±1.0 looks horrible; and the beach picnic's tip down stays
  at −6.2°, where past about −2° the ground in front becomes a dotted
  sheet of splats (Safe's whole-frame check does refuse the −7.3° shot
  the owner saw). Find what the score misses on those two.
- **The moods steer the backdrop** (agreed 2026-12-09): a per-bar
  intensity curve from what the analysis keeps (loudness against the
  song, the drums' hits, density, brightness), with CLAP2-S's energy and
  brightness per section (`work/moods`), sets the camera move's size and
  pace, the beat's push and the kick's thump, and later the lights' pace
  and colour.
- **The moods to the story's language model** (agreed 2026-12-09, after the
  above): a few lines per section (energy, brightness, top words) beside
  the lyrics in the story plan's prompt, so its scenes and a per-section
  direction fit the sound; the numbers still drive the frames.
- **Lights behind the foreground** (agreed 2026-12-08): placed in the scene
  through `SceneCamera` (`gui/backdrop/splats/view.rs`), lighting what is
  behind people by the splats' depth (`splats/depth.rs`). Faint Gaussian
  fringes pull the depth forward: leave very faint ones out if the light's
  edges look soft.
- **Theme items in the scene** (agreed 2026-12-08): beach balls and the
  like as billboards landing on surfaces read through the depth probe,
  hidden behind what is nearer.
- **CLAP2-S's brightness and upbeat pop:** brightness stays near 0 for some
  happy songs and "aggressive" tops loud happy pop (2026-12-09, 47 songs).
  Try other prompts or priors from more songs. Moods are heard only for
  songs that reach the story rounds.

## Data folder

- **A size limit and eviction for the songs' folders** (the owner,
  2026-11-29): at 160k queued songs the heavy work (stems, stories) must
  stay on demand, with a size limit and eviction over the songs' folders
  (today only the stems are kept under 30 GB), and the index of the songs
  (`songs/index.txt`, written whole) kept small enough.
- **A stray copy left by a failed rename** (layers review, 2026-12-05):
  `Library::rename` writes the new name's file, then moves the themes'
  tables and the jingles to it; when that fails it returns before the new
  file goes, so the item keeps its old name but a copy stays under the
  new one. Remove the new file when the move fails (or put the rename
  through the library's journal where it can be).

## Themes

- **The Themes tab, next** (the owner, 2026-12-03; the tab has its Events
  and Swaps tables): making, duplicating and deleting the user's own
  themes there (the catalog lists them already; nothing writes a
  `theme.toml` yet).

- **Fall's diploma on the Mac** (2026-11-29, M4 Max, 4a91bf5): 12 of 1024
  diploma frames over 4 ms and p99 4.04 ms (Spring 3, Summer 5, Classic
  2-3; their p99 3.88-3.93). The worst frame (0.58 s into the reveal) has
  only 22 shapes, so look at the leaves' backdrop shader and the wreath
  trim in the per-pass table (`frame_cost --theme fall`).

## Looks

- **Felt and clay on the Mac** (2026-12-05, after the four stages of
  docs/felt-plan.md landed): run the dough tests, the `dough_words` and
  `theme_sprites` examples and `frame_cost` (every theme, normal and Diva
  peak) on the M4 Max. Check that the dye buffer bound twice in one bind
  group (strips plain, grids atomic, two ranges) holds on Metal. If the
  felt drawn every frame costs there what the paper did (2.25 ms), bake
  the lane and the lyrics pill like the certificate sheet.
- **The Shader tab on the shared header** (2026-12-04, undo stage 2):
  the tab has its own Keep, Discard edits, As built and Delete buttons and
  its own confirmation, behaving as the Synth and Sequencer tabs' do, but
  not the shared `Desk` header (`core/header.rs`). That header is built on
  the file library (`Library`/`Collection`: files named by the item's
  name and checked as names, built-in items embedded as files, the
  library's writer and its Save as and Rename jobs); the looks are keyed
  by id, their files escaped (`store::looks`), their presets compiled in
  `jodel-looks`. Moving them onto it means a look `Item`, a naming that
  reads the files kept so far, and New, Save as and Rename for looks.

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

- **Gemma's prompt cut by the pace's correction** (2026-11-28): its
  multiplies and attention are cut at their path's measured rate
  (`llm::plan::cost`), so on a GPU slower than the one measured each
  slice is as much longer, and no pace can split it. A prompt is planned
  for each prompt: cut at the rate over what the prompt's pace has
  learned (its estimates of the arithmetic over their time, one at most),
  with slack in the room (`ContextPlan::peak_bytes`) for the dispatches
  that adds.

## klein's slowdown on the 5080 (jodel-gpu)

Found by the frames probe 2026-11-28 (five or so frames of 24 ms in a
row in a first picture), traced 2026-12-02 (driver 621.40). It is not a
first use: for about 1.2 s, some 5 s into steady work, a dozen single
dispatches estimated at 1 to 10 ms take 40 to 190 ms. The times are the
same in every run (about 100, 180, 130, 75, 140 ms, ...), and the
timestamps put that time on the GPU.

- **Not tied to a picture:** it comes in the first picture or the
  second, at whatever dispatch runs then (transformer or decoder).
- **Ruled out:** the pipelines (made when the device opens: 2 s with a
  cold driver cache, 10 ms warm), the buffers made resident (idling 10 s
  after the plan's buffers are made, or before the first picture, does
  not take it), the window's device and frames, the pace's half pieces
  and the foreground pace, keeping the text encoder (not freed).
- **When it came:** only after about 5 s of steady load; it did not come
  with each dispatch waited for, or with a GPU that started cool. On the
  5080 the f32 path showed smaller ones (42 to 82 ms); a plain arithmetic
  kernel run back to back for 15 s showed none.
- **What was seen meanwhile:** no other process on the GPU's engines;
  core clocks at P0, power 250 to 330 W (memory temperature not read).
- **Next:** read the memory temperature through it; a steady warm-up
  load before the first picture; does it recur later in a long run; a
  bandwidth-heavy synthetic load; another driver; the Linux boxes' RX
  9060 XT. If it is the steady load, short gaps (each submission waited
  for) may avoid it, at the picture's cost.
- **Probe:** `--example frames_under_load -- MODELS --klein [--game --told]` (it
  reports the most frames missed in a row). The Mac's frames were clean
  (klein's first picture 13.2 ms at most).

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

## Tests on CI

- **The GPU gate can still be gone round:** `common::simulator(&Gui)`
  and about 11 `Simulator::with_size` calls in `player/tests/screens.rs`
  take any window, one made without its turn at the GPU too; let them
  take a `&Window` (and a sized variant for `screens.rs`).

## Queue

- **The playing track's row after an answer:** `engine_changed` never
  sets `playing.track.index` again, so a wrong copy of a duplicate
  picked by `queue::started_row` (or an old index landing on a row
  holding the same path) stays until the next `TrackStarted`; when the
  answer is taken and the engine's `current` row holds the track's
  path, set `track.index = current`.
- **`parts_failed` retained by the engine's index, read by the row**
  (`update.rs` retains by `start.index`, `gui/mixer/said.rs` checks
  `t.index`): retain by the row.
- **Undoing `shift+enter` while the new song plays leaves the queue as
  it is** (the songs it skipped sit before the heard one, so they count
  as played): document it in INTERACTIONS, or record the skip so an
  undo puts them back as upcoming.

## Mixer

- **The karaoke replay and stem loops** as players of their own on the
  desk, made of a link and automation as transitions are (a loop of the
  vocals is a second deck on the same song reading its stem file).
- **The key on both heads of a transition** (harmonic mixing): the next
  track's map in its own key, the playing one's glide on top of its key.
- **Headphones**: the preview's cue bus to a second output, through a
  clock bridge (a resampler that follows the drift). The bridge is the
  hard piece: drift found without audible wobble.
- **`Msg::refuse` has a catch-all arm:** list the message types that carry
  no reply, so a new one with a reply fails to compile until it is told
  how to be refused at the end of `run`.
- **`first_wait` has no test:** a mixer busy from its first turn until a
  first idle wait mid-run, its allocations counted.
- **Risks to keep in mind:** a plug-in system is the temptation to resist
  (few node types, no decoding in the desk); with several decks and
  stems, GPU separation of uncached files is the bottleneck, not the desk.

## Playback engine

- **A queue whose every track is refused never ends:** with no route for
  any track (e.g. a 16-bit-only device), the engine skips them all and
  sends no `QueueEnded`; a frontend waiting for it waits forever.
- **`jodel-gpu`'s `pace` test `..._starve` fails under GPU load:** it
  failed once in a full gate while another worktree's tests used the GPU,
  and passed three times alone; make it robust to a busy GPU, or say why
  it must run alone.
