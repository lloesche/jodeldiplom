# Song pieces: one system that knows when to make things again

Status: being built in stages; the owner's decisions taken in (2026-12-06,
"Decisions" below); stages 1 to 5 done (see "Stage N as built"). A temporary build plan: each stage gets a "Stage N as
built" section when it lands, as in `undo-plan.md`.
The lasting description of the pieces is generated from the code
(`docs/song-pieces.md`, below), not this file.

## What the owner asked for

- One generic system that knows, for every derived piece of a song, when
  to make it again and when not to. A re-timing of the lyrics must never
  throw away a story or its pictures: impossible by construction.
- Every write atomic.
- The registry of pieces lives in code, one declarative table; any table
  for people is generated from it and a test fails when the checked-in one
  is stale.
- Manifests and headers plain, documented and versioned, so they could
  later be published as a format spec for outside tools (not now).

## 1. Inventory: what a song has today

All in the song's folder `songs/ab/cd/<key>/`, the key being the XXH3-128
of the file's bytes (`store/song.rs`). Schemas in `store/cache.rs`; each
text file starts `jodeldiplom-cache <schema> <version> by <player>`.

| Piece today | Files | Stale today when | True inputs (the slice read) |
|---|---|---|---|
| Stems | `stems.bin` (written under a temp name, `StemWriter`) | not whole; else never checked (the separator's name is in its header, never compared). **Also rewritten whenever the analysis is made again** (`work/rhythm.rs`: the decode pass always separates when the recipe asks for stems) | audio bytes; separator model weights; rate |
| Analysis | `beats.txt` (`ANALYSIS` 2) | schema; `jodel_rhythm::VERSION`; recipe (`cache_key`: methods, `+stems`) | audio; stems (when `+stems`); recipe |
| Outlines (waveforms, melody) | `beats.wave` (`JDLW`, `waveform::FORMAT`) | made with the analysis, never alone: any analysis change makes it again | audio; stems; the vocal stem's pitch for the melody |
| Lyrics found | `lyrics.lrc` (`LYRICS_TEXT` 4, reads 3), `lyrics.none` (`LYRICS_NONE` 1, with a date) | schema (outdated: fetched again); "none" after 30 days | LRCLIB's answer, the tags asked with (a download, not made here) |
| Word timing | `lyrics.timed.lrc` (`LYRICS_TIMED` 6, reads 5) | schema (an old one is **deleted** on read); its `source` differs from the text found; its maker (`jodel_lyrics::VERSION` 9 and the speech model's `maker()` 2) differs from the timer's while the timer is ready | text found (words, lines, stanzas, synced line times as scaffold); audio (its own voice separation); aligner and speech model. Its output also carries the **text as sung**, which the fit check may swap for another LRCLIB text and the recogniser may add repeats to |
| Word timing of edits | `lyrics.edited.lrc` (`LYRICS_EDITED` 1) | schema; the edits' stamp; maker as above | `lyric-edits.txt` (text, pins); scaffold of the text found; audio; aligner |
| Story plan | `story.txt` (`STORY_PLAN` 9) and its model logs `story.model.txt`, `-previous`, `-unfinished` | schema; `story::VERSION` 9; the "asked" hash: FNV of TRIES, TEMPERATURE, MOST_SCENES, MOST_THOUGHT, MOST_ANSWER, **step 1's words with the song's lines** and step 2's words | title, artist; the sung lines' text and line breaks. Not times. |
| Pictures | `scenes/scene-NN-<fnv>.png`, named by draw `VERSION` 3, seed, size, prompt | missing file; a picture not named by the current plan is **deleted** by `Drawing::keep` | the scene's prompt; seed key (folder name or `scenes/seeds.txt`); size; image models |
| Scene spans | `scenes/scenes.txt` (`STORY_SCENES` 3): `made` hash, then `scene START END PICTURE` | `made` = FNV of draw VERSION, each span and picture name | plan's first lines; the sung lines' start times; song length; picture names |
| Scene layers | `scenes/<picture>.parts` (`JDLS`, `SCENE_PARTS` 1) | `scenes::VERSION` string or the picture's FNV differ | picture bytes; depth and face models |
| Shine | `shine.txt` (`SHINE` 2) | schema; `for` line: FNV of the sung words as timed (text, times, letters, backing) and the melody; `reference::VERSION` | word timing (sung words); melody from the outlines; vocal stem |
| Loudness | `loudness.txt` (`LOUDNESS` 1) | schema; measured from the file but stems now kept; voice level differs | stems (or audio when none); the Karaoke tab's default voice level |
| Not pieces | `info.txt` (read by nothing), `songs/index.txt` (global), `lyric-edits.txt`, `grid.txt` (the user's own: inputs, never made) | | |

Writes: every file goes through `durable::write_atomic` one by one. No
multi-file piece has a commit point: the analysis writes `beats.wave`
then `beats.txt`; the drawing writes pictures, then `scenes.txt`, then
deletes the pictures no longer named.

### How the re-timing threw the stories away

1. The aligner went to version 9. `finder::still_current` now rejects every
   kept `lyrics.timed.lrc` (maker differs, timer ready), so
   `lyrics::settled` hands the story worker the **text as found** instead
   (`timed.unwrap_or(lyrics)`).
2. `core::story::lines_of` keeps only lines **with a time**. A plain
   (unsynced) text has none: zero lines. A synced one has lines, but not
   the timed text's (the fit check's chosen text, the repeats the
   recogniser put in).
3. The plan's "asked" hash covers `ask::split(&song)`, those lines. It
   differs, so `StoryJob::kept` returns `None` and the song is planned
   again: with zero lines `Failure::NoStory(NO_LINES)` is **written over
   `story.txt`** as a song with no story "for good"; else a new plan with
   new random seeds is written over it.
4. Once re-timed, the lines differ from the step-3 plan's again: planned a
   third time. Gemma's new prompts give new picture names, and
   `Drawing::keep` **deletes every picture not named** by the new plan
   (and its `.parts`).

The root faults: the plan's input is derived through the timing (its time
filter, its text), not from the text; a stale upstream is replaced by a
provisional one and built on; and one piece's rebuild deletes another's
outputs.

## 2. Pieces that must split

- **Story plan / pictures / scene spans / scene layers.** The plan reads
  only title, artist and sung-line text. Pictures read only their own
  prompt (not the first lines). Spans read the plan's first lines and the
  timing. Layers read one picture's bytes. Today spans and picture names
  share one `made` hash, and the plan's input passes through the timing.
- **Lyrics text / word timing.** The text found (or edited) is the source;
  the timing is times only. The plan reads the sung lines' text, never
  their times. Lyrics swapped (another LRCLIB text, a new timing) keep the
  story and its pictures while they are roughly the same song's: the
  share of their word pairs in common at least `SAME_SONG` (0.5, in
  `core/story/same.rs`); the plan's scenes are then carried onto the new
  lines. Another song's lyrics purge the story, its pictures and their
  parts, and it is planned again.
- **Stems / analysis / outlines.** A beat-analysis bump must not
  re-separate stems (minutes of GPU) nor redraw the outlines. The decode
  pass reads kept stems when the stems piece is current, and commits each
  of the three on its own.
- **Melody** is read from the outlines by a view of its own, so shine is
  not made again for a change to the mix lanes.

## 3. The design

### The registry (`player/src/store/pieces/`)

`mod.rs` holds the table, `view.rs` the views, `manifest.rs` the format,
`check.rs` the checker, `commit.rs` the protocol and the sweep. Signatures
only:

```rust
/// A piece's name: lower-case, `-`-joined; its manifest's file name.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PieceId(pub &'static str);

/// What made a piece: its name and version, and a fingerprint of the
/// maker's fixed parameters (prompts, tries, temperatures, recipes).
pub struct Maker {
    pub name: &'static str,
    pub version: u32,
    pub params: fn() -> Vec<u8>, // canonical bytes, hashed into the manifest
}

/// Where an input comes from.
pub enum Source {
    Piece(PieceId),        // a committed piece's outputs
    Song,                  // its key, tags, length (read from the file)
    UserFile(&'static str),// lyric-edits.txt, grid.txt (no manifest)
    Setting(&'static str), // e.g. "karaoke_voice_db"
    Model(&'static str),   // a downloaded model, by its pinned SHA-256
}

/// The slice of an input a piece reads, as canonical bytes.
pub struct View {
    pub name: &'static str, // e.g. "sung-lines"
    pub version: u32,       // raised when the encoding changes
    pub encode: fn(&Loaded) -> Result<Vec<u8>, ViewError>,
}

pub struct Input { pub from: Source, pub view: &'static View, pub optional: bool }

pub enum Outputs {
    /// Fixed outputs, by stem and extension: `story` + `txt`.
    Files(&'static [(&'static str, &'static str)]),
    /// A set decided by the build (pictures, layers): listed in the manifest.
    Set { dir: &'static str, ext: &'static str },
}

pub enum Kind {
    /// Made by a builder from its inputs.
    Derived { cost: Cost },
    /// Fetched (lyrics found): never made again by the checker, only
    /// verified; its inputs are what it was asked with.
    Fetched,
}
pub enum Cost { Cheap, Cpu, Gpu }

pub struct Piece {
    pub id: PieceId,
    pub format: crate::store::cache::Schema, // the existing schema version
    pub maker: Maker,
    pub inputs: &'static [Input],
    pub outputs: Outputs,
    pub kind: Kind,
    /// Takes a legacy file on disk into a manifest (migration), else none.
    pub adopt: Option<fn(&SongDir, &Loaded) -> Adopted>,
}

/// Every piece, upstream first (the order the checker walks).
pub static PIECES: &[Piece] = &[ /* stems, analysis, outlines, lyrics-text,
    word-timing, story-plan, pictures, scene-spans, scene-layers, shine,
    loudness */ ];

/// The Markdown table of the pieces (docs/song-pieces.md is its output).
pub fn table() -> String;
```

The table, with views (each `name/version`):

| Piece | Inputs (view) | Maker |
|---|---|---|
| `stems` | Song (`audio-key/1`: the key); Model separator (`sha256`) | separator name, 1 |
| `analysis` | Song (`audio-key/1`); `stems` (`stems-bytes/1`, optional: recipe without stems); Setting recipe (`rhythm-recipe/1`) | `jodel-rhythm` `VERSION` |
| `outlines` | Song (`audio-key/1`); `stems` (`stems-bytes/1`, optional) | `waveform` `FORMAT` + a new `LANES` version |
| `lyrics-text` (Fetched) | Song (`track-query/1`: title, artist, album, length as asked) | `lrclib`, 1 |
| `word-timing` | `lyrics-text` (`text-scaffold/1`: words, line and stanza breaks, synced line times) or UserFile edits (`edits/1`: text, pins); Song (`audio-key/1`); Models speech, recogniser | `jodel_lyrics::VERSION` + speech `maker()` |
| `story-plan` | Song (`title-artist/1`); `lyrics-text` or edits (`sung-lines/1`: the sung lines' text and line breaks, no times); Model Gemma | `story::VERSION`; params: SPLIT, BOARD, TRIES, TEMPERATURE, MOST_* |
| `pictures` | `story-plan` (`prompts/1`: the prompts in order); Song (`seed-key/1`); Models encoder, image, LoRA | `draw::VERSION`; params: size, steps |
| `scene-spans` | `story-plan` (`first-lines/1`); `word-timing` (`line-starts/1`: each sung line's start, ms, and its source line); Song (`length/1`); `pictures` (`names/1`) | spans, 1 |
| `scene-layers` | `pictures` (`picture-hashes/1`); Models depth, faces | `scenes::VERSION` |
| `scene-splats` | `pictures` (`picture-hashes/1`); Models unidepth, flash3d | `scenes::splats::VERSION` |
| `shine` | `word-timing` (`sung-words/1`: text, times, letters, backing); `outlines` (`melody/1`); `stems` (`vocal-bytes/1`, optional) | `reference::VERSION` |
| `loudness` | `stems` (`stems-bytes/1`, optional) or Song (`audio-key/1`); Setting voice level (`voice-db/1`) | loudness, 1 |

A view's canonical bytes: the line `view <name> <version>` first, then
one field a line, `<field> <value>`, in a fixed order; text as UTF-8 NFC
with `\` and newline escaped (`\\`, `\n`); times as whole milliseconds;
numbers in decimal, no float formatting; lists as a count line then an
item a line. A view never reads a field it does not declare: `sung-lines`
reads `Line::text()` and the break and backing flags, never a time. A
big binary input (`stems-bytes`) is viewed by its manifest's recorded
output hash, not re-read. A model is viewed by its pinned SHA-256 from
the setup manifest. Each view is hashed with XXH3-128.

### The manifest

One per piece per song: `<song>/pieces/<piece>.txt`, written last.

```
jodeldiplom-piece 1
piece story-plan
format story-plan 9
maker story 9 params=<xxh3 hex>
input song title-artist/1 xxh3=<32 hex>
input lyrics-text sung-lines/1 xxh3=<32 hex>
model gemma-4-e4b sha256=<64 hex>
output story.3f9c…e1.txt xxh3=<32 hex> bytes=2817
side story.model.txt
adopted 2026-12-07 from story.txt
end xxh3=<hash of every line above>
```

- Lines in this order; unknown line kinds are an error (a newer manifest
  version is not read, as with schemas). `side` files (model logs) belong
  to the piece but are not verified. `adopted` only on a migrated piece.
- **Outputs are named by their hash** (`<stem>.<first 16 hex>.<ext>`,
  pictures as today plus the hash), so a new version never overwrites the
  committed one. Each output keeps its own schema header as today.
- Trust: a reader reads the manifest, then each output, checking size and
  XXH3-128; hashes checked once per run per (file, size, mtime). Any
  mismatch: the piece is Missing.

### The checker

```rust
pub enum State { Current, Stale(Vec<Why>), Missing, Waiting(PieceId) }
pub enum Why { Format, Maker, Input(PieceId, &'static str), Model(&'static str) }

/// Every piece's state for a song, upstream first. A piece whose input
/// is not Current is `Waiting` on it (never built on a provisional one).
pub fn check(song: &SongDir, at: &Context) -> Vec<(PieceId, State)>;

/// The pieces to build now, in order: Stale or Missing, all inputs Current.
pub fn due(states: &[(PieceId, State)]) -> Vec<PieceId>;

/// What a reader may show: the committed outputs of a piece, Current or
/// Stale (old spans until the timing is made again), never Missing.
pub fn committed(song: &SongDir, piece: PieceId) -> Option<Manifest>;
```

The check recomputes each input view from the committed upstream (and the
song, settings, models) and compares with the manifest: equal views,
format and maker mean Current. Early cutoff falls out: an upstream rebuilt
to the same view bytes changes nothing downstream. A Fetched piece is only
verified. The checker decides; the existing workers (rhythm, lyrics,
story, shine, loudness) still build, each asking `due` for its pieces and
committing through `commit`.

### The commit protocol

```rust
pub struct Staging { /* the piece, its song, the inputs' view hashes read at start */ }
pub fn begin(song: &SongDir, piece: PieceId, inputs: &Inputs) -> io::Result<Staging>;
impl Staging {
    pub fn write(&mut self, stem: &str, ext: &str, bytes: &[u8]) -> io::Result<PathBuf>;
    pub fn adopt(&mut self, existing: &Path) -> io::Result<()>; // keep a member (a picture drawn before)
    pub fn commit(self) -> io::Result<Manifest>;
}
pub fn sweep(song: &SongDir) -> usize;
```

1. `begin` reads the inputs from committed manifests only and records
   their view hashes. *Crash:* nothing written.
2. `write` writes each output through `durable::write_atomic` (stems:
   streamed under a temporary name, then renamed to their hash name; the
   threads that wait for them wait for the commit) under its hash name. *Crash:* new files exist, no
   manifest names them; readers see the old manifest and its old files.
3. `commit` re-checks that the inputs' views are unchanged (else drops the
   staging: built from what is no longer current), then writes the
   manifest through `durable::write_atomic` (temp, fsync, rename, folder
   fsync). This rename is the commit point. *Crash before it:* old piece;
   *after:* new piece, its files already durable.
4. Then the outputs the old manifest named and the new one does not are
   removed. *Crash:* they are leftovers.
5. `sweep` (at start, and before a build) removes from the song's folder
   every file of a piece's naming pattern that no committed manifest
   names and that is older than `durable::STALE`, plus durable's
   temporaries. Never user files, never `side` files of a committed piece.

One build per piece per song at a time (a lock in the checker's process
table). The data-folder mover moves `pieces/` last per song; readers go
through `mover::locate` as now. No piece's build ever deletes another
piece's files: `Drawing::keep`'s deletion goes.

## 4. Migration

Lazy, per piece, the first time the checker meets a song folder with no
manifest for it: the piece's `adopt` runs, reading the legacy file with
today's reader and today's rule.

- **Still valid by today's rule:** the manifest is derived without making
  anything: format from the file's header; maker from its stamps
  (`jodel-rhythm`/recipe line, timing's `by`, `made story` and `asked`,
  `scenes::VERSION` in `.parts`, separator name in the stems' header);
  input views computed from the current inputs (they matched, by today's
  rule); output hash from the bytes. The file is renamed to its hash name
  and the manifest committed. One rename and one hash per file.
- **Not valid:** no manifest; the checker makes it as Missing.
- Pictures: every `.png` named by the adopted plan's prompts is adopted
  into `pictures`; spans adopted from `scenes.txt` when its `made`
  matches; layers from `.parts` whose picture hash and version match.
- Stems: a whole `stems.bin` is adopted whatever the analysis says
  (today's rule for stems is "whole").

**Stories the re-timing marked stale (still on disk).** No rescue: a
`story.txt` that does not stand by today's rule is planned again, and
nothing is read back from the model logs (`StoryJob::kept_before`, landed
on main in e3828f2, goes in stage 1). Pictures no plan names are deleted,
as `Drawing::keep` does now.
`cache::LAYOUT` goes to 8 (`pieces/`, hash-named outputs). `--clean-cache`
and `song::is_cache` take their list from the registry (every output and
manifest of a Derived piece; pictures stay, as now).

## 5. Stages

Each lands alone, with the full gate, `check-rules.sh` and real songs.

**Stage 1: core and the story plan.** `store/pieces/` with the whole table
declared, views, manifest read/write, checker, commit, sweep; generated
`docs/song-pieces.md` and its staleness test (in `player/tests/pieces.rs`,
as `interactions.rs` does for INTERACTIONS.md); `story-plan` committed
through it with the `sung-lines` view (no time filter), its adoption by
today's rule and the same-song rule; the log rescue removed. Tests:
- `manifest_reads_back_as_written` and `manifest_of_another_version_is_not_read`;
- `view_bytes_are_canonical` (escapes, ms, order; same value, same bytes);
- `commit_crash_at_each_step_leaves_old_or_new` (a fault injected after
  each step; the reader sees the old piece or the new one, never a mix);
- `output_hash_mismatch_makes_the_piece_missing`;
- `sweep_removes_only_unnamed_leftovers`;
- `aligner_bump_rebuilds_only_timing_and_spans` (required): the real
  table, stub builders recording what they build, every piece committed;
  raise the `word-timing` maker: built are `word-timing`, `scene-spans`,
  and `shine` only where the sung-words view changed; never `story-plan`,
  `pictures`, `scene-layers`;
- `unchanged_output_stops_downstream` (early cutoff);
- `downstream_waits_for_a_stale_input` (no build on provisional input);
- one test per input (the table below), on the real table with stubs;
- `plan_ignores_times_and_untimed_lines` (`sung-lines` of a plain text and
  of its timed version are equal);
- `stale_story_is_adopted_not_planned_again`;
- `a_retimed_or_respelt_song_is_the_same_another_is_not` and
  `a_story_stays_for_its_song_and_goes_for_another` (the same-song rule);
- `pieces_table_is_current`.

**Stage 2: pictures, spans, layers.** `pictures`, `scene-spans`,
`scene-layers` as pieces; `Drawing::keep`'s deletion removed; spans map
plan lines to timed lines by their source line (in order where the timer
changed the text). Tests: `prompt_change_redraws_only_its_picture`,
`retiming_rewrites_spans_keeps_pictures`,
`spans_follow_inserted_repeats`, adoption of pictures and `.parts`.

**Stage 3: lyrics.** `lyrics-text` (Fetched) and `word-timing` (found and
edited); `LYRICS_TIMED`'s delete-on-read goes; an outdated timing stays
committed (Stale, shown) until made again. Tests:
`aligner_bump_end_to_end` on a real short song (word timing and spans
remade, plan and pictures byte-identical), `refetch_same_text_changes_nothing`,
`edit_pin_retimes_without_replanning`.

**Stage 4: stems, analysis, outlines.** Three pieces; the decode pass
reads kept stems when `stems` is Current and commits each piece apart.
Tests: `rhythm_bump_keeps_stems_and_outlines`,
`separator_change_rebuilds_stems_analysis_outlines_loudness`,
`stems_adopted_whole`.

**Stage 5: shine, loudness, clean-up.** Both as pieces; `--clean-cache`
and `is_cache` from the registry; `LAYOUT` 8 sample; old stamp lines kept
only in the `adopt` readers. Tests: `voice_level_remeasures_only_loudness`,
`clean_cache_forgets_derived_outputs_only`.

### What rebuilds when an input changes (one test each)

| Input changed | Rebuilt | Never |
|---|---|---|
| audio bytes | a new song key, so a new folder: everything. Within one folder (the key's view): stems, analysis, waveforms, stem-outlines, word-timing, scene-spans, shine, loudness | story-plan, pictures, layers |
| title or artist | story-plan, pictures, scene-layers, scene-spans | stems, analysis, waveforms, timing, shine, loudness |
| song length | scene-spans | all else |
| seed key | pictures, scene-layers, scene-spans | story-plan |
| lyrics found or edited (other words) | word-timing, story-plan (carried where the same song's), pictures, scene-layers, scene-spans, shine | stems, analysis, waveforms, loudness |
| lyrics found, same words | nothing | |
| lyric edits, pins only (same sung lines) | word-timing, scene-spans, shine | story-plan, pictures, layers |
| aligner, speech model or recogniser | word-timing, scene-spans, shine | story-plan, pictures, layers, stems, analysis, waveforms |
| separator model | stems, analysis, waveforms, stem-outlines, loudness, shine | timing, story, pictures |
| rhythm version or recipe | analysis | stems, waveforms, shine, story |
| Gemma or the story's prompts | story-plan, pictures, scene-layers, scene-spans | timing, stems |
| image or style models, draw version | pictures, scene-layers, scene-spans | story-plan |
| depth or face models, layers' version | scene-layers | pictures |
| voice level setting, loudness version | loudness | all else |
## Stage 1 as built

Landed on `parts-plan` (2026-12-06). Where it differs from section 3:

- `player/src/store/pieces/`: `mod.rs` (types, `table()`), `registry.rs`
  (the table), `view.rs` (`ViewBytes`, `Hash`, `Digest`), `manifest.rs`,
  `check.rs` (`judge`, `check`, `due`, the `World` trait), `commit.rs`
  (`begin`, `Staging::{write, publish, commit}`, `tidy`, `remove`,
  `sweep`, `read`), `tests.rs` (the registry on a stand-in song).
- A `Piece` has no `adopt` function: taking a legacy file over lives with
  the piece's own code (`work/story/kept.rs::take_over`). It carries
  `committed` (kept through manifests yet: only `story-plan`), `sides`
  and `about` (for the table). A `View` is a name and a version; each
  piece's code writes its bytes with `ViewBytes`.
- The registry has `waveforms` (`beats.wave`) and `stem-outlines` (main's
  `stems.outlines.txt`, landed meanwhile) where section 3 said
  "outlines". `lyrics-text` has no edits input: an edit commits it anew,
  as a fetch does.
- No input re-check at commit: the manifest records the views as read at
  `begin`, so a change meanwhile shows as stale at the next check.
- The story's plan: `story.<hash>.txt` (`story-plan` 10: its sung lines,
  then the plan or why none), manifest `pieces/story-plan.txt`; maker
  `story` 9 with the tries, temperature, the most scenes, prompt, thought
  and answer, and both steps' words as its parameters. `kept::read`
  judges it; where only `sung-lines` changed it is carried
  (`same::carry`: each scene's first line at the first new line at least
  `SAME_LINE` alike, else at its share of the way) or, for another
  song's lyrics, purged (`kept::purge`: manifest, plan, pictures, parts,
  `scenes.txt`; `seeds.txt` stays). `kept_before`, `lines_among` and
  `lines_of_split` are gone.
- `cache::LAYOUT` 9; `--clean-cache` forgets `pieces/` too; the start-up
  sweep also runs `pieces::commit::sweep` over every song's folder.
- At run time only the story's plan is judged; the whole-song walk
  (`check::check`, `due`) is exercised by the registry tests until stages
  2 to 5 move the other pieces onto it.
- Tests: `view_bytes_are_canonical`, `digests_read_back`,
  `manifest_reads_back_as_written`, `manifest_of_another_version_is_not_read`,
  `commit_crash_at_each_step_leaves_old_or_new`,
  `output_hash_mismatch_makes_the_piece_missing`,
  `sweep_removes_only_unnamed_leftovers`, `the_registry_reads_upstream_only`,
  `aligner_bump_rebuilds_only_timing_and_spans`,
  `unchanged_output_stops_downstream`, `downstream_waits_for_a_stale_input`,
  `each_input_rebuilds_what_reads_it` (every row of the table below),
  `a_retimed_or_respelt_song_is_the_same_another_is_not`,
  `a_plan_s_scenes_are_carried_onto_the_new_lines`,
  `what_is_kept_reads_back_with_its_lines`,
  `plan_ignores_times_and_untimed_lines`,
  `a_story_stays_for_its_song_and_goes_for_another`,
  `stale_story_is_adopted_not_planned_again`, `pieces_table_is_current`;
  the worker's tests now give another song's lyrics where they meant a
  new plan.
### After the first review (2026-12-06)

- Reading never loses data: `commit::found` tells a manifest not there,
  read, not read by this player (newer, not whole) and not read now
  (`Failed`) apart. `commit::read` and the plan's output read return
  `io::Result`; an error is the worker's `StoryFact::NotNow`, never a
  reason to plan again or purge.
- The sweep leaves every file of a piece whose manifest it does not read,
  reads the manifest again before each removal, and looks in each
  output's folder (`Output { dir, stem, ext }`, and `Outputs::Set`). An
  output taken again by a commit is marked new (its time), so it is no
  leftover.
- The same-song rule: the share of the shorter text's distinct word pairs
  found in the other; purged only below `OTHER_SONG` (0.2), a note in the
  trace below `DOUBTFUL` (0.5). A chorus written once or six times, one
  text holding the other, ad-libs and a short song respelt stay the same
  song; two songs sharing stock phrases stay apart. Lines are matched for
  carrying by their own pairs' likeness.
- Reading is apart from doing: `kept::judge` only reads (`Judged`:
  current, carry, purge, take over, plan), `kept::apply` acts; the
  worker's `stands_of` alone applies, the queue's icons (`said_of`) show
  only a plan that stands. Applying removes a `story.txt` left beside a
  manifest, and says in the trace how many pictures go for a song with
  pictures and no plan kept.
- Each view carries what makes its fingerprint (`View::of`, in
  `pieces/views.rs`); `views::SongWorld` is the checker's `World` in the
  player, and the story takes its digests from `check::digests`.
  `Manifest::of` builds a manifest for staging and the tests alike;
  `begin`, `judge` and `Manifest::of` check a digest is given for each
  input. `Why::Input(Source, View)` is typed, `Why::Dropped` names an
  input the registry no longer declares.
- `work/story/worker.rs` split: where a song's story stands, its job and
  its icons' words moved to `worker/stand.rs`.
## Stage 2 as built

- `pictures` (a set, `scenes/*.png`, named as before by what draws them),
  `scene-spans` (`scenes/scenes.<hash>.txt`, `STORY_SCENES` 3 as before)
  and `scene-layers` (a set, `scenes/*.parts`) are committed pieces. Each
  picture is committed as it lands (`draw/kept.rs`), the spans last
  (`Drawing::keep`), the parts after each picture taken apart
  (`scenes/kept.rs`). Which members stand stays each file's to say (a
  picture's name, a part's own stamp); the manifest says which files are
  the piece's. `Drawing::keep` deletes nothing: an old plan's pictures go
  with the commit that leaves them unnamed (`tidy`) or with the sweep.
- Views with producers: `prompts`, `seed-key` (none while `seeds.txt`
  cannot be read), `first-lines`, `line-starts`, `names` and
  `picture-hashes` (from the pictures' manifest), and `weights` for every
  model the story reads (several files: the XXH3 of their pins; the face
  detector: its built-in bytes). `SongWorld` carries the plan.
- Spans map the plan's first lines onto the timed lines by their words,
  in order (`same::place`, `story::spans_onto`); the same lines map as by
  number.
- Taken over in the worker's apply step (`Drawing::adopt`, from
  `stands_of`), piece by piece where its manifest is not there: the
  plan's pictures that are there, `scenes.txt` where its `made` is as the
  plan describes it now, the `.parts` that stand. `Scenes::read` reads the
  spans' manifest, else `scenes.txt` (read only).
- Safety, generic: `commit::read` is an error for a manifest this player
  does not read; `Staging::publish` never writes over one (nor over one
  not read now). `Staging::take` commits a file the build wrote itself.
  `kept::purge` removes the downstream manifests first.
- Tests: `spans_follow_inserted_repeats`, `prompt_change_redraws_only_its_picture`,
  `retiming_rewrites_spans_keeps_pictures`,
  `pictures_and_parts_drawn_before_manifests_are_taken_over`,
  `pre_manifest_files_survive_the_first_sweep`, rows for the text encoder
  and faces in `each_input_rebuilds_what_reads_it`.

## Stage 3 as built

- `lyrics-text` (fetched: `lyrics.<hash>.lrc`) and `word-timing`
  (`lyrics.timed.<hash>.lrc` of a text found; the edits' timing,
  `lyrics.edited.<hash>.lrc`, is `edited-timing` since review 3) are committed pieces,
  read and written through `pieces::single` (one file of those declared;
  where there is no manifest yet, the file under its old name, read only).
  `lyrics.none` stays a record of its own.
- Views: `text-scaffold` (the text timed as its file writes it, scaffold
  included, and the edits' stamp; never word times) and `track-query`
  (optional: a text heard or swapped by the fit is kept without).
- No delete-on-read: `store::timing` gives a timing kept of this very text
  and whether it stands for the timer (format, inputs, and its `by` stamp
  as before); made by another aligner it is given, not standing.
  `lyrics::settled` (the story's lyrics) then takes the timing kept, never
  the text as found: the story waits on the words timed again. A timing
  of other words is not given (timed again), and stays on disk.
- A read error is not now: `Kept::NotNow`, `Answer::Failed`, the timing
  thread skips the job; nothing is fetched or timed again for it.
- Taken over by the lyrics worker after each look-up (`store::adopt`):
  `lyrics.lrc` of this version, and the timing of the text looked up where
  it stands by the rule it was kept by. One by another aligner stays as it
  is until timed again.
- The story still reads its sung lines from the lyrics as settled (the
  timing's text as sung); with the timing kept while it waits, an aligner
  bump keeps its lines.
- Tests: `aligner_bump_end_to_end` (the lyrics store and `settled` with a
  stand-in aligner, the story on stand-in models: nothing made while the
  timing waits; timed anew, timing and spans committed again, plan,
  pictures and parts byte for byte), `refetch_same_text_changes_nothing`,
  `edit_pin_retimes_without_replanning`,
  `lyrics_kept_before_manifests_are_taken_over`; the schema tests read the
  committed files and the old names.

## Stage 4 as built

- `stems` (`stems.<hash>.bin`), `analysis` (`beats.<hash>.txt`),
  `waveforms` (`beats.<hash>.wave`) and `stem-outlines`
  (`stems.outlines.<hash>.txt`) are committed pieces. The stems are
  written under `stems.0000000000000000.bin` (the piece's shape: a crash's
  is a leftover), hashed once as they are committed and renamed to their
  hash's name; their manifest is read for their name (`stems::file_in`),
  never their 100 MB hashed again: a stems file is checked whole as it
  opens.
- The decode pass reads the stems kept where they stand
  (`stems::standing`: song, separator weights, format) through
  `Feeding::kept`, no GPU, nothing written; else it separates and keeps
  them. A beat analysis made again never separates again, and the
  waveforms are committed only where they do not stand already. A stems
  manifest not read now is not analysed now.
- Views: `stems-bytes` (the stems' manifest's output hash; none for a
  recipe without stems), `rhythm-recipe` (methods, stems), `stem-levels`
  (the waveforms' output hash), `weights` of the separator (its built-in
  weights, hashed once a run: `jodel_rhythm::stems::weights`).
  `stem-outlines` reads `stem-levels` optionally (from the stems
  themselves where the waveforms keep no levels).
- Taken over by the analysis's threads (`rhythm::adopt`, before each
  read): `stems.bin` whole (one rename, one hash), `beats.wave` that
  reads, `beats.txt` made by the recipe; `stems.outlines.txt` as
  `outlines::of` reads it. Stems not whole are left as they were.
- `stems::prune` (the disk budget) forgets committed stems through their
  manifest.
- Tests: `rhythm_bump_keeps_stems_and_outlines`,
  `separator_change_rebuilds_stems_analysis_outlines`, `stems_adopted_whole`
  (all on stems written for a short song: no GPU).

## Stage 5 as built

- `shine` (`shine.<hash>.txt`) and `loudness` (`loudness.<hash>.txt`) are
  committed pieces; every piece of the registry now is. The yardstick's
  inputs are optional views of the upstream manifests' output hashes
  (`sung-words`, `melody`, `vocal-bytes`: words timed elsewhere have no
  word timing of ours); what it was measured for stays in its file and is
  its rule. The loudness reads `voice-db` (the karaoke's default voice
  level) and stands by its manifest and its own stamp. A file not read
  now is not measured again. Taken over where it stands, by the thread
  that reads it.
- `Piece::before` names the files each piece was kept in before
  manifests; the generated table shows them. `song::is_cache` (and so
  `--clean-cache`) takes its list from the registry: each derived piece's
  outputs, manifest, side files and old files. The user's own files, the
  lyrics found, the pictures (and their manifest), `info.txt` and
  `lyrics.none` stay; `scenes.txt` now goes with the spans.
- `cache::LAYOUT` 10: every piece under its hash; its sample pinned.
- Tests: `voice_level_remeasures_only_loudness`,
  `loudness_kept_before_manifests_is_taken_over`,
  `shine_kept_before_manifests_is_taken_over`,
  `clean_cache_forgets_derived_outputs_only`; the first-start sweep test
  covers every piece's old files.

### After review 3 (2026-12-06)

- Stems: checked against their inputs before their rename, marked new
  before they take the piece's name; a whole stems file no manifest names
  is taken over again (a taking over or separation cut short); each
  separation writes under a name of its own (`stems::writing`).
- A drawing reads `seeds.txt` once (`seed_key_now`), for its pictures'
  names and the `seed-key` view alike; not read now, the song is not now.
- An optional input gone (stems pruned for room) is no change: the
  analysis, waveforms and loudness stand. A view is `Some`, absent or not
  now (`io::Result<Option<Digest>>`); not now makes its reader wait.
- `Found::Newer` (hands off, never removed) and `Found::Damaged` (taken as
  none, set aside as `<piece>.txt.damaged` by the next commit).
- `stems::is_kept` only reads. `.parts` not read now are not left out of
  their manifest; a picture's commit is tried once more.
- `edited-timing` is a piece of its own: timing the edits never lets the
  found timing go; before manifests, both files stay reachable.
- Spans are set by `spans_onto` from the plan's own lines
  (`kept::plan_lines`).
- The story's inputs keep their labels; `a_stage_one_story_manifest_still_stands`
  pins a stage-1 manifest as current.
- A set's members are made again by their names and stamps, its inputs
  re-commit it (said in the table and at `Outputs::Set`).
- `LAYOUT` 10 reads a mover's plan written under 9.
- Shared helpers: `commit::absent`, `single::adopt`, `single::standing`,
  one output view producer, `registry::piece`; `rhythm/feeding.rs`.
- Tests: `a_taking_over_cut_short_keeps_the_stems`,
  `unreadable_seeds_draw_nothing_and_lose_nothing`,
  `pruned_stems_keep_the_analysis_waveforms_and_loudness`,
  `a_damaged_manifest_is_set_aside_and_its_stems_taken_over`,
  `timing_the_edits_keeps_the_found_timing`,
  `a_stage_one_story_manifest_still_stands`.

## 6. Decisions (the owner, 2026-12-06)

1. **No recovery from the model logs.** Stories that do not stand by
   today's rule are planned again; the log-based rescue on main goes.
2. **Pictures no plan names are deleted**, not moved aside.
3. **Lyrics swapped** (another LRCLIB text, a new timing): the story and
   its pictures stay while the lyrics are roughly the same song's
   (`same_song`: word-pair likeness at least `SAME_SONG`), its scenes
   carried onto the new lines; another song's lyrics purge the story, its
   pictures and everything after them. Tested: the same song re-timed or
   lightly respelt is kept, another song is purged.