# Jingles

What the karaoke game plays at each **event** (a word's pop, a rung
reached, a phrase rated, the payout, a streak lost, the rescue shot and
the word it saves, the
diploma's count-up) is a **jingle**: a short tune of **tracks**, each an
**instrument**'s part (an instrument of the Synth tab's library). A theme
says which jingle each event plays and which instruments it swaps for
others (`docs/themes.md`); nothing of the game is in a jingle: no tier,
no ladder, no count. An event passes it a **transpose** (scale steps),
which only the tracks marked to follow one follow, and how big it is (a
word's size).

The jingles are one library, shared by every theme, as the instruments
are (`player/src/library/`): the built-in ones in `player/jingles/`
(compiled in), the user's in `Jodeldiplom Data/jingles/` over them, a TOML
file a jingle named as it is (`<jingle>.toml`). A user's file named like a
built-in jingle is the user's edit of it and stands in its place;
removed, the jingle is as built again. One with a name of its own is the
user's own. A file that does not read is noted and as if it were not
there. Names differing in case alone are one jingle's.

The file is the model (`player/src/jingle/`, `Jingle`: serde derived on
it), played by the sound conductor (`player/src/sfx/conductor/`) and
edited on the Sequencer tab (`core::sequencer`, its edits `jingle::edit`,
each checked as a file is; every key of a track there, a test holding it
so: `jingle::reach`). Save writes it through its writer
(`Jingle::to_toml`); a rename keeps the file's remarks.

## A jingle, as a person writes one

```toml
# A rung of the multiplier reached.
lands = "beat"     # now | beat | downbeat | payout
length = 480       # ticks from the hit it lasts at least
tail = 480         # ticks after its last lasting note
seed = "rung-x4"   # what its variations are drawn by (none: its name)

# The hit on the tonic.
[[track]]
kind = "notes"
instrument = "Pluck"
level = 0.84
notes = [
  { degree = 1 },
]

# The arpeggio, following the event's transpose.
[[track]]
kind = "notes"
instrument = "Pluck"
transposes = true
lasts = true
notes = [
  { step = 240, degree = 3, vel = 0.8, pan = -0.23 },
  { step = 480, degree = 5, vel = 0.8, pan = -0.12 },
]

# A drum: one row.
[[track]]
kind = "notes"
instrument = "Thud"
at_secs = 0.06
drum = 43
notes = [
  { vel = 0.8 },
]

# Another jingle played inside this one.
[[track]]
kind = "jingle"
jingle = "stinger-x4"
```

- **`lands`**: where it lands (every file says), by one of the
  conductor's rules (which stay in code): at once on the event's frame;
  on the next beat; on a bar's first beat with room before the next sung
  line; or the payout's (a bar's first beat with room for its two bars,
  its lead-in's beat clear of the singing). Its **hit** is where it lands.
- **`length`**, **`tail`**: where it ends: at least `length` ticks after
  the hit, or `tail` after the last note of its tracks marked `lasts`.
- **`seed`**: what its notes' variations are drawn by: any string,
  hashed, naming nothing (none: the jingle's name). A jingle copied (Save
  as) or renamed keeps the one it had, or its old name becomes its seed,
  so it sounds as it did.
- **tracks**, played in their order (64 at most; a preview can play any
  of them alone).

## Time

A **tick** is a 240th of a sixteenth (`jingle::TICKS`): a thirty-second
is 120, a sixteenth 240, a beat 960. Steps, lengths and a track's start
are counted in ticks (its start also in bars, `at_bars`, and seconds,
`at_secs`), each counted in frames by itself and then added. A track of
sounds that are not music (the register's mechanism, the reels running
down) is timed by seconds instead (`time = "secs"`): its notes have
`secs` and `hold`, not `step` and `len`.

A track's start may be before the hit (`at < 0`): a lead-in, played only
where it starts at or after the event and the landing found room for it.
A track counted from the event instead of the hit (`anchor = "event"`)
plays only where the hit comes 80 ms after the event at least.

## A track of notes

| key | |
|---|---|
| `kind` | `"notes"` (the other kinds below) |
| `name` | the track's name (shown on the Sequencer tab; part of its variations' key) |
| `when` | `"keyless"`: only with no key known (in place of what a key would pitch) |
| `instrument` | its instrument, by name (each of its layers struck; a theme may swap it for another) |
| `level` | 0 to 1, its notes' velocities taken by it (1) |
| `anchor` | `"hit"` (the default) or `"event"` |
| `at_bars`, `at`, `at_secs` | where it starts: bars, ticks, seconds |
| `time` | `"grid"` (the default) or `"secs"` |
| `scale` | `"diatonic"` (the default), `"pentatonic"` or `"chord"` |
| `register` | the lowest MIDI note the key's tonic is put at (60) |
| `drum` | a MIDI note: its notes have no degree, the drum is their single row |
| `keyless` | what its notes play with no key known: `"none"` (silent, the default), a MIDI note, `[a, b, …]` a note each in turn, or `"chord"` (the high notes 96 103 108 115 in turn up the chord from the track's tonic) |
| `transposes` | its degrees follow the event's transpose: so many scale steps up (a word's step up the streak's ladder, a count's tick) |
| `size_level` | `[at none, at full]`: its level by how big the event is (0 to 1) |
| `bright` | following the transpose with no key: `[a, b, c]`, its level `(a + b × transpose) × (1 + c × size)` in place of its size's |
| `spread` | a pan drawn at random within it for each note |
| `echo` | `{ secs, semitones, vel }`: a bounce after each note |
| `tag` | `payout`, `streak`, `riser` or `shimmer`: what its notes are called off and let go with |
| `lasts` | the jingle lasts until its last note |
| `notes` | its notes, in time order |

## A note

| key | |
|---|---|
| `step` | ticks from the track's start (0) |
| `degree` | its row: a degree of the key in the track's scale, 1 its tonic; or `[low, high]`, one drawn at random. None on a drum's track |
| `len` | held so many ticks, or `{ bars = 2 }` (none: as its patch holds it) |
| `vel` | 0 to 1 (1); a note whose velocity comes to 0 is not played |
| `pan` | -1 to 1, added to the event's |
| `detune` | semitones added to its pitch, a hair |
| `line` | its mono patch's voice |
| `secs`, `hold` | on a track timed by seconds, in place of `step` and `len` |

### Rows: scales and degrees

| scale | rows | an octave |
|---|---|---|
| `diatonic` | 1 to 15: the key's own seven (major, or natural minor), 1 the tonic, 3 the third, 5 the fifth, 8 the octave | 7 |
| `pentatonic` | 1 to 15: the key's pentatonic, 1 the tonic, 6 the octave | 5 |
| `chord` | 1 to 8: the tonic triad stacked, 1 the tonic, 2 the third, 3 the fifth, 4 the octave | 3 |

The pentatonic's steps are diatonic degrees by the key's mode (in major
1 2 3 5 6, in minor 1 3 4 5 7), which is why a track says its scale.

### No overlap, in order

The notes of a track are in time order (by step, or seconds, then
degree). No two of them on the same row sound at once. A file that
breaks either is refused, naming the track and the notes; so is an edit
on the Sequencer tab that would.

## Kinds of track off the grid

- **`clink`**: a coin on each event: `instruments`, `degrees` and
  `keyless` each taken in turn by the clink's count, at `level`, at
  `thick` within `within` seconds of the last.
- **`shower`**: coins pouring `per_beat` a beat for `beats` (or `bars`),
  each drawn at random from the same lists, at `vel` thinning by `thin`
  to the end, a share `jitter` of it drawn, its pan within `spread`.
- **`trail`**: glitter: a grain on each of the grid's next `count`
  sixteenths, each by `chance`, its degree drawn from `degree = [low,
  high]`, its pan within `spread`.
- **`climb`**: the payout's count: bells up the chord (`scale` and
  `keyless` `"chord"`), an eighth each until two beats before the bar
  ends, then `sixteenths` in sixteenths.
- **`call`**: the announcer calling out `says` (one of its words:
  `"diva"`, `"times 32"`, …; `sfx/conductor/call.rs`).
- **`jingle`**: another jingle (`jingle = "name"`) played inside this one,
  from the event (it lands by its own rule; its end is this one's) or
  from `from = "end"`, where what was played before ends. A jingle played
  inside another cannot be renamed or deleted while it is.

## Events

The events are fine-grained and defined in code (`player/src/events.rs`),
one jingle each; by default the jingle named like the event plays it
(none such: silent), and a theme's `events.toml` maps any event to
another jingle. Where the game's sound differs by the streak's rung
(`-x2` … `-x32`; none: under the first) or by a tier (`-good` …
`-diva`), each is an event of its own; where the game plays several at
once it fires several (a word: its pop, the rung it reaches or the riser
into the next, the glitter after it, the shimmer).

| event | when |
|---|---|
| `word`, `word-x2` … | a word's bubble popped |
| `rung-x2` … | a word reaching a new rung (its stinger, call and at the top its payout inside it) |
| `riser-x2` … | rising into a rung |
| `trail`, `trail-x2` … | glitter after a word that reaches no new rung |
| `shimmer`, `shimmer-x2` … | a rung held |
| `zap` | the rescue shot fired |
| `saved` | the rescue shot landed: the word missed saved (between the zap and the word's pop) |
| `lost-x2` … | the streak lost |
| `phrase-good` … `phrase-diva` | a phrase rated |
| `jackpot` | the top tier's jackpot |
| `payout` | the top rung's encore |
| `tick` | the diploma's count-up (transposed by the count) |
| `gem`, `gem-good` … | the diploma's gems |
| `points`, `points-good` … | the diploma's points |
| `best-x2` … | the diploma's best streak |
| `found` | a step of a song's preparation found something |

Events that sound alike share one jingle, mapped in Plain's
`events.toml` (`riser-x32 = "riser-x16"`; the diploma's points play the
phrases' chimes, `points-good = "chime-good"`); an event whose jingle
there is none of plays nothing (the riser under `-x16`). The Themes tab
lists every event with the jingle it plays and where that comes from.

## Variations

A note's variations (its seed on the synth, and what it draws at random)
come from a seed of its own, a hash of the event's count, the jingle's
key (its `seed`, else its name), its track's key and the note's place in
its track. A track's key is its kind, its name and its instruments (and,
among tracks alike in all three, which of them it is). So a note sounds
the same whatever else is played, and a track added, taken out or moved
leaves every other track's notes as they were.

## What stays in code

Where a jingle may land (the grid's rule and the conductor's); which
events the game fires and what it passes them (the transpose, the size);
what the streak holds (the rung reached, the riser sounding, when clinks
are quiet); the held sounds let go; the announcer's words and singing;
the ladder's steps; and the diploma's sheet's own sounds (its paper, pen,
stamps and tunes: code-played instruments, with the theme's swaps).

## Pinned

`player/tests/moments.rs` plays every event (every tier and rung, runs of
words up past the top, the payout, the jackpot, the calls, the diploma's
sounds, a preparation's results) in five keys and none, on four clocks,
at 48 and 44.1 kHz, and digests every command it sends the synth to the
bit, and for many what the synth renders, every sample
(`tests/snapshots/moments.txt`; `UPDATE_SNAPSHOTS=1` rewrites them after
a change meant to be heard).
