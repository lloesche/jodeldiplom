# Undo and redo: one system, a timeline per tab

Status: approved by the owner (2026-12-04), with both open questions
taken as proposed: the button becomes "Discard edits", and an undo
selects the item it reaches. Being built in stages: stage 1 done
(2026-12-04: `core/history.rs`, the Synth and Sequencer tabs); stage 2
done (2026-12-04: looks on a `LookBook`, undo on the Shader tab, see
"Stage 2 as built" below); stage 3 done (2026-12-04: undo on the queue,
see "Stage 3 as built" below); stage 4 done (2026-12-04: the lyrics
editor on the shared history, see "Stage 4 as built" below). All stages
are done.

## What the owner asked for

- Ctrl+Z undoes the last change, Cmd+Z on macOS; redo with Ctrl+Shift+Z or
  Ctrl+Y (Cmd+Shift+Z on macOS).
- Undo is **per tab**. Each tab keeps one timeline of what was done on it,
  in order, across all the items it edits. Example: change Bell, then
  Pluck, then press Ctrl+Z twice. The first press undoes Pluck; the second
  selects Bell and undoes it.
- **One implementation for the whole app.** No tab has its own undo code.
  A tab only says what its scope covers.
- First scopes:
  - the Synth tab (instruments);
  - the Sequencer tab (jingles);
  - the Shader tab (looks);
  - the Queue (moving, adding and removing songs).
- "As built" lights up as soon as a built-in item differs from stock in any
  way, unsaved or saved, and sets it back to stock.

## How undo is usually built, and the choice here

There are three common ways:

- **Commands with an inverse.** Each change knows how to undo itself.
  Every new kind of edit needs a hand-written inverse, and those inverses
  are where the bugs are.
- **Snapshots.** Keep the value before the change and put it back on undo.
  This needs no inverses. Our values are small (a patch, a jingle and a
  look are each a few KB; a queue is a list of paths), and `Arc` sharing
  makes them cheaper still.
- **Replay** of recorded actions from a checkpoint. It is more machinery
  than undo needs, and replaying must not re-trigger sounds or writes.

**Choice: snapshots**, plus the practices most editors share:

- **Linear history.** A new edit after an undo drops the redo path.
- **One gesture is one step.** A slider drag, a note drag or resize, or a
  held arrow key each make a single step.
- **Only what is edited is recorded.** Selection, cursor and scroll are
  restored with a step but are never steps of their own.
- **Saving does not clear history.** "Unsaved" is a comparison with what
  is kept.
- **Bounded memory:** at most 200 steps per tab.

## What the code already gives us (checked 2026-12-04)

The player is one `State`, changed only by `core::update(state, Action)`,
which returns `Effect`s for everything outside it. Edits already pass
through one place each:

- **Instruments:** every patch edit goes through `state.patches.edit(..)`
  in `core/synth_tab.rs:154` (`Book<Patch>`).
- **Jingles:** every jingle edit goes through `state.jingles.set(..)` in
  `core/sequencer/grid.rs:83` (`Book<Jingle>`).
- **Undo edits / As built:** these already use `Book::undo` (which drops
  the draft; to be renamed `discard`) and `Book::revert` in the two tabs'
  `library.rs`.
- **Looks:** the Shader tab edits `ShaderTab::look: Option<Look>` directly,
  with its own kept list (`ShaderTab::kept`). Looks are **not** a `Book`
  yet.
- **The queue:** `QueueState::paths` mirrors the engine's queue. Edits are
  sent to the engine (`Command::Enqueue`, `Remove`, `Move`), and the
  engine's queue comes back. Playback moves `current`.
- **Sound and picture already follow:** the book's revision tells the game
  and the preview that an item changed, so a restored value is heard or
  drawn like any edit.

## The design

### One history, in `core/history.rs`

```rust
/// Which timeline a step belongs to: the tab it was made on.
enum Scope { Synth, Sequencer, Shader, Queue }

/// What a step changed, before and after: a snapshot of one thing.
enum Snapshot {
    Instrument { name: String, value: Option<Arc<Patch>> },  // the draft
    Jingle     { name: String, value: Option<Arc<Jingle>> },
    Look       { name: String, value: Option<Arc<Look>> },
    Queue      { paths: Arc<Vec<PathBuf>> },
}

struct Step { before: Snapshot, after: Snapshot, gesture: Option<GestureId>, at_ms: u64 }

struct History { timelines: HashMap<Scope, Timeline> }   // Timeline: Vec<Step> + position
```

- `History::record(scope, before, after, gesture)` adds a step, or merges
  it into the last step if it carries the same gesture.
- `History::undo(scope)` and `History::redo(scope)` return the snapshot to
  put back.
- One function, `restore(state, snapshot, fx)`, puts a snapshot back:
  - `Instrument`, `Jingle` and `Look` set the book's draft, select the
    item (and its tab's cursor) so the change is visible, and let the
    revision carry it to the sound and picture;
  - `Queue` sends one engine command (below).
- The snapshot kinds are the only per-tab knowledge, and they live in this
  one file. A future tab that edits through a `Book` adds one variant and
  needs no new mechanism.

### Recording at the choke points, not in the tabs

- **`Book::edit`, `Book::set`, `Book::discard` and `Book::revert` record.**
  The book takes the history and the scope, or returns the before/after
  that the caller hands to the history; whichever is cleaner. Saving, Undo
  edits and As built are therefore ordinary steps and can be undone too.
- **Looks become a `Book<Look>`** (`LookBook`), the built-in presets
  beneath and the user's kept ones over them. The Shader tab's `look` and
  `kept` fields become a selected name into that book. This is the one
  real refactor: afterwards all three editing tabs share one store and
  one recording point.
- **Queue edits record in one function** that every queue change from the
  user passes through (enqueue, remove, move, drag end, clear, playlist
  load). Playback's own changes (track started, track finished, `current`)
  never record.

### Gestures

- As built (stage 1): the window sends `Action::Gesture(Press)` on every
  press of the main button and `Gesture(Release)` on its release; a
  widget whose press edits at once (a slider's grab, a sequencer canvas)
  sends `Press` itself first, as iced delivers the widget's message before
  the window hears the press. Keys: `Gesture(KeyDown)` on every key press
  (repeats too), `Gesture(KeyUp)` on every release; unfocus ends both.
- Every edit of the user's input inside one gesture merges into one step.
  What is not input (the library's writer answering) is a step of its own
  that nothing joins. There is no time-based merge: key repeats arrive
  inside their key's gesture.

### Keys

- `Op::Undo` and `Op::Redo` live in `core/keymap`, bound to Ctrl+Z,
  Ctrl+Shift+Z and Ctrl+Y, with Cmd instead of Ctrl on macOS. The keymap
  already handles modifiers (Ctrl+S saves the queue).
- They act on the scope of the tab shown. On a tab with no scope (Browser,
  Karaoke, Mixer, Themes, Settings) they do nothing, with a short notice.
- While a text field has the keys (search, a name prompt), Ctrl+Z stays
  the field's own.
- They go into the key-shadowing test, the help and the README.

### The queue: undo without disturbing playback

- A queue snapshot is the list of paths in order.
- Undo restores the order with **one new engine command**,
  `Command::Arrange(Vec<PathBuf>)`. It replaces the upcoming queue while
  the song playing keeps playing at its position. The engine finds the
  playing song in the new list, or keeps it as the current song if the
  undo removed it.
- The list sent is built by the frontend from the snapshot and the queue
  now. Songs already played stay before the playing song. A song that was
  upcoming in the snapshot stays upcoming, even if songs around it have
  played since; it goes right after the playing song if its old place is
  now behind it. This way an undone removal is heard, not skipped.
- The frontend shows the list it asked for at once (the list always
  holds the playing song where it is heard, so the engine keeps it as it
  is), counts the command in `pending`, as for Move and Remove, and takes
  the one `QueueChanged` the engine answers with: the answer is still the
  truth. (Changed in stage 3's review: the rows first waited for the
  answer, which needed edits to be refused meanwhile.)
- Playback is never undone: it never pauses, seeks or skips.

### "As built" always works

- It is enabled for a built-in item whenever its status is not `AsBuilt`
  (an unsaved edit, a kept copy, or both). It drops the draft and deletes
  a kept copy if there is one.
- The prompt says what goes: "your unsaved edits", "your saved changes",
  or both.
- Since it is a step in the history, Ctrl+Z brings the edits back. Only
  the draft comes back; a deleted file stays deleted until Save.

## Out of scope at first

- Deleting and renaming files (the library's Delete, Rename, Save as).
  These stay confirmed actions, not undo steps.
- Settings, the mixer, the Themes tab's maps, and browsing. Each can
  become a scope later through the same `Scope` and `Snapshot`.
- Undo surviving a restart. History lives in memory only.

## Open questions for the owner

1. **Naming.** The header's "Undo edits" button will sit beside a Ctrl+Z
   "undo". Rename the button "Discard edits" (key `u` unchanged)?
2. **Switching items.** If an undo reaches an item that is not selected,
   it selects it first, so you see what changed. Is that right, or should
   it undo without moving you?

## Stages (each reviewed until approved, full gate, signed, landed)

1. `core/history.rs`, recording in `Book`, the gestures, the keys, and undo
   on the Synth and Sequencer tabs. "As built" always enabled.
2. Looks onto `Book<Look>`, and undo on the Shader tab.
3. The queue: `Command::Arrange` in the engine, recording queue edits, and
   undo on the Queue tab.
4. The lyrics editor, which has its own undo stack (`Edit::Undo`/`Redo`),
   moves onto the shared history as a scope, so the app has one undo
   system.

## Stage 2 as built

- `LookBook = Book<Look>` in `core/book.rs`, by look id: every preset
  and every pass-as-a-look beneath, the looks kept in `looks/` over them
  (one of a preset's id: the user's edit of it) or their own. Every book
  is made by `Book::of` (built and kept values; `Book::load` gives it a
  `Collection`'s), so pages are assembled in one place. The kept files
  are read as they are (`store::looks::load_all`): no migration; the
  `my-…` copies kept before stay the user's own looks.
- What is stored changes one way, as for the libraries: the tab asks
  the looks' writer (`Effect::Look(LookJob)`: Keep, Revert, Delete), the
  writer answers with the folder read again (`Action::LooksChanged`),
  and `State::take_looks` reads the book over it (`LookBook::reloaded`,
  `carried_onto`: a keep that did not land is an edit again) and has the
  history follow it (`History::follow`, over a `Written` answer: the
  library's and the looks'; a look deleted is forgotten once its file
  is gone).
- `ShaderTab` holds the selected id (`selected`), not a copy of the look;
  the list's cursor is that look's row (`cursor`), and a search that
  would hide it is cleared. Every edit is `Book::edit`. As the Synth tab:
  Keep is `Book::keep` under the look's id (a preset's as the user's edit
  over it), Discard edits is `Book::discard` (a step), As built on a
  preset is `Book::revert` (a step) and the file over it deleted, Delete
  of the user's own look deletes its file. As built and Delete are asked
  first (the shared prompt's view, `Context::ShaderConfirm`).
- An edit stays with its look while another is picked (it is the book's
  draft), marked `•` in the list. `enter` is no longer the tab's. The
  user's own looks are listed by id.
- History: `Scope::Shader`, `Item::Look`, `Snapshot::Look`, `Recorded`
  for `Look`, and `shader_tab::reveal` (the look selected, the list's
  cursor on it, the first pass that changed). Knob drags were already one
  gesture (`Gesture::Hold` from `PointerState::grab`); the pass buttons
  (↑ ↓ ✕, add) and the driver steps are clicks, one press each. There is
  no drag-and-drop of passes.
- The header: the Shader tab has its own buttons, not the shared `Desk`
  header, which is built on `Library`/`Collection` (files named by item
  name, embedded built-in files, rename and save-as jobs); moving the
  looks onto it is in `docs/todo.md`.
## Stage 3 as built

- `Command::Arrange` was already in the engine (landed before this
  stage); `playback/` is not changed.
- History: `Scope::Queue`, `Item::Queue` ("the queue" in the status
  line), `Snapshot::Queue { paths: Arc<Vec<PathBuf>>, current }`.
  **Deviation:** the snapshot keeps the row heard then (`current`, none
  while nothing plays) beside the paths. Without it "a song that was
  upcoming in the snapshot" cannot be told from one that was played then
  (a played song taken out and put back must go back among the played
  ones; an upcoming one whose place was played since must go right after
  the song heard). A step's end has the row the edit hears next (as the
  engine plays it), whether or not anything plays yet: a Load's the row it
  plays from (also from stopped), a Remove of the song heard the next
  song's at its row. A song the engine starts while changes are pending
  is placed by its path, nearest the engine's row (`queue::started_row`).
  Consecutive steps share the songs where one ends and the next begins
  (`QueueState::shared`, reused while the rows are the same).
- `History::undo` and `redo` give `Turn { to, from }`: the snapshot put
  back and the other end of the step, which `restore` hands on. The
  queue needs it to tell the songs played since the step from those the
  step put before the song heard (a folder played in place of the queue
  from its 5th file: the first four were never heard).
- Recording: one function, `core::queue::edit(state, Edit, fx)`, with
  `Edit::{Enqueue, Load { paths, start }, Remove, Move}` in
  `core/queue/edit.rs` (`apply`, `row_after`, `heard_after`, `command`). Every user path goes through it:
  remove (`del`), move (`K`/`J`, `shift+↑↓`, the row's drag), enqueue from
  the browser (right click, `enter`, `shift+enter`, a folder once walked,
  a playlist once read), and the queue replaced (`alt+enter`, a file
  played with its folder, a playlist with `alt+enter`). There is no
  "clear" in the player. It makes the change on the mirror at once (Enqueue and Load too now, so the
  rows here always hold every edit sent, and the next edit's "before" is
  right; `shift+enter` plays the row the song lands on), counts it in
  `pending`, notes the queue before and after, and sends the command.
  What closes the step is `update`'s usual `History::close`: a drag (the
  row's grab already sends `Gesture::Hold`, its release `Release`) and a
  key held are one step; a folder walked or a playlist read (not input)
  a step of its own. The engine's `QueueChanged`, `TrackStarted` and the
  rest never pass through it, so they record nothing.
- The mirror and the engine: a new engine loads the rows
  (`key::for_new_engine`, which takes the load from
  `queue::for_new_engine`, counted in `pending`), so nothing
  sent is lost; a command lost with a failed engine is not sent again
  when it changes the queue (Enqueue, Load, Remove, Move, Arrange: the
  rows hold it and the new engine loaded them; `App::engine_lost`). At
  the start the session's queue is the rows at once, its load counted
  (`queue::session`), so an edit before its answer starts from it.
- Restoring: `history::restore` hands the turn to `queue::put_back`,
  which builds the list with the pure `core::queue::undo::put_back(was,
  from, now)` (each an `Order`: songs and the row heard), puts it in the
  rows at once (the song heard's row, the cursor on the first row that
  changes), counts it in `pending` and sends `Command::Arrange(list)`; the
  engine's answer is taken as the queue when `pending` comes to 0. No
  edit is ever refused.
- The list rule (`put_back`): nothing heard now gives the snapshot as it
  was. Else the songs played since the step (before the song heard now
  but not before the song heard in `from`; that one too once another is
  heard, unless the step itself went from it to the song heard now, as a
  queue replaced, redone) stay just before the song heard; the song heard
  stays (also when the snapshot lacks it); the snapshot's songs up to its
  song heard come before them, its others after the song heard in its
  order, but for those played since. So what was to come is to come,
  right after the song heard where its place was played since; a song
  the step put before the song heard that the snapshot lacks goes (undoing
  `alt+enter` on a folder's 5th file drops the first four). Nothing played
  since and the song heard where the snapshot heard it gives the snapshot
  as it was. Copies of a path: the songs played since are taken for the
  snapshot's from its song heard on, the song heard for the snapshot's
  song heard while it is still the one heard then, else one to come.
- Scope: `Scope::shown` gives `Queue` on the Queue tab and the Browser
  (one pane, `tab` switches; the browser's enqueues are queue edits). An
  undo from the browser stays on the browser; the queue's cursor moves to
  the first row that changes either way.
- Gestures: nothing new was needed: the queue row's grab sends
  `Gesture::Hold` (undo waits while a row is held), keys their
  `KeyDown`/`KeyUp`.

## Stage 4 as built

(Since 2026-12-10 the lyrics editor's screen is gone: Karaoke mode's Edit
Mode keeps this history, its edits a draft until Save, in
`core::karaoke::edit`; the model is still `core::lyric_edit`.)

- The editor's own stack is gone (`LyricEditor`'s `undo`/`redo`,
  `Edit::Undo`/`Redo`, `can_undo`/`can_redo`, `dragged`, and the ops
  `LyricsUndo`/`LyricsRedo`).
- History: `Scope::Lyrics` (shown while the editor's screen is),
  `Item::Lyrics(PathBuf)` by the song's path (what the editor keys its
  song by), `Snapshot::Lyrics { path, lyrics: Arc<Lyrics> }`: the whole
  lyrics, as the old stack kept them. `Item::label(state)` gives a
  `Cow<str>`: the books' names and "the queue" borrowed, "the lyrics of
  <title>" through `shown_title`. Nothing else was added to `History`.
- The choke point: `lyric_edit::changed(state, before, fx)`, where every
  change of the editor's lyrics passes to be shown and kept (`kept`): an
  `Edit::Change` that changed them (`LyricEditor::apply` gives the
  lyrics before only then), a word's drag at its drop (the drag's moves
  stay out of the history until then, as before), and Revert. It notes
  the song's lyrics before and after (`History::note`); `update`'s
  `History::close` makes the step. A step's start shares the last step's
  end (`LyricEditor::noted`, as the queue's `shared`): one `Arc` where
  they are the same.
- Grouping: by the gestures only, no time rule. The editor never changed
  the lyrics per keystroke: a word's or a line's text is typed in a
  field (a draft, the field's own, with its own `ctrl+z`) and is one
  change when kept with enter (or a press on the lane), so a run of
  typing is one step. A key held is one step (its repeats: the old stack
  made a step a repeat; this follows the app's rule, Z3), a drag one
  once let go of, any other key or click one.
- Keys: the editor's rows bind `ctrl+z` to `Op::Undo` and
  `ctrl+shift+z`, `ctrl+y` to `Op::Redo` in its own context (the screen
  takes no anywhere's keys); its screen passes them on to
  `history::undo`/`redo`. While the field has the keys
  (`Context::LyricsText`) they are the field's, as everywhere. The
  header's undo and redo buttons send the same ops, lit by the scope's
  depth and only while no text is written, so an undo never comes while
  one is (`put_back` asserts it); `history::step` names no scope.
- Restoring: `history::restore` matches the turn's two ends together and
  hands both to `lyric_edit::put_back`: the editor on the snapshot's song
  (opened on the step's other end, `from`, where it shows another song:
  one timeline across songs, as a tab's across its items), the lyrics
  put in (`LyricEditor::put`: the first word whose text or marks differ
  selected, times alone are the aligner's and do not count; else the
  selection kept), brought into view, the Revert question dropped, then
  shown and kept as any change. A song whose lyrics are not at hand
  (karaoke no longer about it, so its answers would be dropped) is never
  reopened: the step is passed over as gone, "the lyrics of … are not
  loaded now" (`Scope::gone`; also while they are asked for again).
- Saving: there is nothing unsaved in the editor; every change is written
  as it is made (`Effect::SaveLyricEdits`). No edits (`None`: the
  edits forgotten) are written only where the lyrics are known to be as
  found: the text as found at hand, the same text, no word set by hand or
  marked (`lyric_edit::as_found`). Unknown is never a guess: without the
  text as found (no `Found` entry while the song is asked for again, or
  a kept text outdated or missing) the edits are written, and the header
  says "edited". **Deviation** from the other scopes: an
  undo after a save does not leave an unsaved document; it is written at
  once and timed again, as a change is.
- "Edited by hand" (the header's chip, and whether edits are written) is
  a fact of the lyrics (`lyric_edit::edited`, the opposite of
  `as_found`). For that the lyrics worker delivers the text as found:
  `Answer::Found`'s `found`, the text itself for a text found, the text
  found here that a song's edits were made from, none where it has none.
  `SongLyrics::Found` keeps it apart (`found`) from the text answered
  (`lyrics`). The job to time is built from the answer (`Job::of`), its
  text as found going with the edits to the timed answer. A later fix: keep
  the text the edits were made from in the edits file itself
  (`docs/todo.md`).
- An answer for edits since changed or undone (a timing under way) is not
  shown, the editor open or not: `kept` notes the write in flight of
  each song (`KaraokeState::written`: `Written::Edits`, or
  `Written::AsFound` for no edits), and an answer with other words (text
  and marks, `lyric_edit::same_words`; for `AsFound`, any answer that is
  not the user's edits) keeps what the song showed. The answer for the
  write lands it (the entry goes), so later answers, a better fitting text
  found among them, are taken; `want_lyrics` drops it with the song.
  The editor takes an answer of its words timed again by the same rule
  (`timed_again`), whatever its lines or source. Pins are kept to the
  microsecond as they are set (`Word::pin_to`, `jodel_lyrics::PIN_STEP`),
  the precision the edits file writes, so the edits read back by the worker
  are the ones written; `same_words` allows that step on pins as a guard.
- Revert is an ordinary step (`lyric_edit::revert`): the text as found in
  place of the editor's lyrics, written as no edits, the editor closed;
  undone in the editor, the edits come back and are written again. Until
  it is timed again the song shows the text as found untimed (the step's
  end is untimed too). Without the text as found at hand it writes no
  edits and closes, noting nothing, says so without promising an undo, and
  forgets the song's steps (`History::forgot`, `pub(crate)`: what follows
  the library's deletes, and this), so no undo puts the edits back over the
  lyrics found again; the question is cleared either way.
- The song timed again with its edits (`timed_again`) changes times only
  and records nothing.
- Tests (`core::lyric_edit::screen` unless said):
  - the old stack's test ported to the state:
    `every_change_is_undone_and_redone_until_a_new_one`;
  - one step per edit, text kept or key held:
    `a_held_key_a_drag_and_a_text_written_are_a_step_each`;
  - undo written: `an_undo_is_written_as_a_change_is`;
  - the chip, after a restart, around an undone edit's answer and by
    hand: `edited_by_hand_is_the_lyrics_against_the_text_found`;
  - a stale answer: `an_answer_for_an_undone_edit_is_not_shown`;
  - Revert: `revert_is_a_step_undone_as_any`;
  - a text written: `undo_is_the_fields_while_a_text_is_written`;
  - unknown found text: `edits_are_kept_while_the_found_text_is_not_at_hand`,
    `edits_are_kept_where_the_kept_text_is_outdated`,
    `revert_without_the_found_text_writes_no_edits_and_closes`;
  - answers: `only_answers_for_other_words_are_kept_out`,
    `a_write_landed_lets_later_answers_through`,
    `edits_read_back_from_the_file_land`;
  - across songs: `an_undo_of_another_songs_change_goes_to_that_song`,
    `an_undo_of_a_song_no_longer_at_hand_is_passed_over`;
  - sharing: `neighbouring_steps_share_their_lyrics`;
  - the selection rule: `lyrics_put_back_select_the_word_they_change`
    (`core::lyric_edit`);
  - window: `a_word_written_in_the_lyrics_editor_is_undone_and_redone`.
## Verification

- **Unit:** `History` (record, merge by gesture and by time, undo, redo,
  dropped redo, the 200-step bound); each choke point records exactly one
  step per edit; restoring a snapshot reselects the item.
- **Window tests:** in each scope, an edit followed by Ctrl+Z puts it
  back, and Ctrl+Shift+Z redoes it. A slider drag is one step. Typing in
  the search does not undo.
- **Engine:** `Arrange` keeps the playing song, its position and the
  output untouched; checked with real files at the device's rates.
- **By hand:** in the rebuilt exe, Bell then Pluck then Ctrl+Z twice; a
  queue move undone while a song plays without a click or a gap.
