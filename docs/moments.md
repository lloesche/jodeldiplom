# The game's moments

What the karaoke game plays at each event (a word's pop, a rung reached,
a phrase's chime, the payout, a streak lost, the rescue shot, the
diploma's count-up) is a **moment**: a file in a theme's `moments/`
folder, TOML, read into one model (`player/src/moment/`, `Moment`: serde
derived on it, so the file is the model) and played by the sound
conductor (`player/src/sfx/conductor/`). The same model is what an
editor (the Themes tab's sequencer) shows and changes.

A theme's moments are read through its layers like its other files
(`docs/themes.md`: the user's file over the built-in one, a theme's base's
for what it lacks; a file that does not read is noted and the one beneath
it taken). The built-in ones are Plain's (`player/themes/plain/moments/`),
which every built-in theme is based on, so every theme plays them on its
own **instruments** (an instrument is a role the theme plays on a sound
of the library: `Pop`, `PopBody`, `Chime`, … as the Synth tab names them;
or one layered of several, every note struck on each: `Brass`, whose
sound `Brass.layers` lists its saw and its phase distortion, each played
as the theme's role of that name; a theme's mapping to a sound that
cannot play it is noted and passed over: `docs/themes.md`). The game plays each theme's moments as the user keeps them
(`core::moment_book`: read at the start, made anew at each Keep), the
built-in ones (`moment::book`) where the user has none. The Synth tab's
sequencer edits them (`core::sequencer`, the edits `moment::edit`, each
checked as a file is): Keep writes the moment through its writer
(`Moment::to_toml`, comments not kept) as the user's file of its theme,
`Jodeldiplom Data/themes/<theme>/moments/<name>.toml`; As built deletes it.

## A moment, as a person writes one

```toml
# A rung of the multiplier reached: … Its tier is the rung's.
lands = "beat"     # now | beat | downbeat | payout
length = 480       # ticks from the hit it lasts at least
tail = 480         # ticks after its last lasting note

# The hit on the tonic, louder the higher the rung.
[[track]]
kind = "notes"
tiers = ["Good", "Great", "Awesome", "Amazing", "Diva"]
instrument = "Pluck"
tier_level = { Good = 0.68, Great = 0.76, Awesome = 0.84, Amazing = 0.92, Diva = 1 }
notes = [
  { degree = 1 },
]

# The arpeggio, a note more a rung up.
[[track]]
kind = "notes"
tiers = ["Good", "Great", "Awesome", "Amazing", "Diva"]
instrument = "Pluck"
tier_level = { Good = 0.68, Great = 0.76, Awesome = 0.84, Amazing = 0.92, Diva = 1 }
lasts = true
notes = [
  { step = 240, degree = 3, vel = 0.8, pan = -0.23 },
  { step = 480, degree = 5, vel = 0.8, pan = -0.12 },
  { step = 720, degree = 8, vel = 0.8, tiers = ["Great", "Awesome", "Amazing", "Diva"] },
  { step = 960, degree = 10, vel = 0.8, pan = 0.12, tiers = ["Awesome", "Amazing", "Diva"] },
]

# A drum: one row.
[[track]]
kind = "notes"
tiers = ["Awesome", "Amazing", "Diva"]
instrument = "Thud"
at_secs = 0.06
drum = 43
notes = [
  { vel = 0.8 },
]
```

- **`lands`**: where the moment lands (every file says), by one of the
  conductor's rules (which stay in code): at once on the event's frame; on the next beat;
  on a bar's first beat with room for a phrase's moment before the next
  sung line; or the payout's (a bar's first beat with room for its two
  bars, its lead-in's beat clear of the singing; it counts a bar two beats
  at least, its climb having no room before the win in a bar of one). Its **hit** is where it lands.
- **`length`**, **`tail`**: where it ends: at least `length` ticks after
  the hit, or `tail` after the last note of its tracks marked `lasts`. A
  rung's end is when the clinks may ring again and when its payout
  starts.
- **tracks**, played in their order (a note sounds the same whatever is
  played before it: its variations are its own).

## Time

A **tick** is a 240th of a sixteenth (`moment::TICKS`): a thirty-second
is 120, a sixteenth 240, a beat 960. Steps, lengths and a track's start
are counted in ticks (and its start also in bars, `at_bars`, and seconds,
`at_secs`), each counted in frames by itself and then added. A track of
sounds that are not music (the register's mechanism, the reels running
down) is timed by seconds instead (`time = "secs"`): its notes have
`secs` and `hold`, not `step` and `len`.

A track's start may be before the hit (`at < 0`): a lead-in, played only
where it starts at or after the event and the moment's landing found room
for it. A track counted from the event instead of the hit (`anchor =
"event"`: a pickup's note at once) plays only where the hit comes 80 ms
after the event at least.

## A track of notes

| key | |
|---|---|
| `kind` | `"notes"` (the other kinds below) |
| `name` | a layer's name (the Synth tab lists the named tracks a tier plays) |
| `tiers` | the tiers it plays at: `none` (under the first), `Good` … `Diva` (`crate::tiers::Tier`); all by default |
| `when` | `"keyless"`: only with no key known (in place of what a key would pitch) |
| `instrument` | its instrument: one a track (a layered one strikes each of its layers) |
| `level` | 0 to 1, its notes' velocities taken by it (1) |
| `tier_level` | `{ Good = 0.6, … }`: its level at each tier it plays at (a level for each) |
| `anchor` | `"hit"` (the default) or `"event"` |
| `at_bars`, `at`, `at_secs` | where it starts: bars, ticks, seconds |
| `time` | `"grid"` (the default) or `"secs"` |
| `scale` | `"diatonic"` (the default), `"pentatonic"` or `"chord"` |
| `register` | the lowest MIDI note the key's tonic is put at (60) |
| `drum` | a MIDI note: its notes have no degree, the drum is their single row |
| `keyless` | what its notes play with no key known: `"none"` (silent, the default), a MIDI note, `[a, b, …]` a note each in turn (by place in the track), or `"chord"` (the high notes 96 103 108 115 in turn up the chord from the track's tonic: a chord track's, or a diatonic one's whose notes are all chord tones, 1, 3, 5, 8 …, and which follows nothing: shifted, a chord tone would be one no more) |
| `follows` | `"ladder"`: its degrees count from the word's ladder step; `"count"`: they rise with the moment's count (the count-up's tick, a preparation's step) |
| `size_level` | `[at none, at full]`: its level by a word's size (0 to 1), between the two as big as the word is (`[0, 0.6]`: heard only for a word held long) |
| `bright` | following the ladder with no key: `[a, b, c]`, its level `(a + b × step) × (1 + c × size)` in place of its size's (brightness for pitch) |
| `spread` | a pan drawn at random within it for each note |
| `echo` | `{ secs, semitones, vel }`: a bounce after each note |
| `tag` | `payout`, `streak`, `riser` or `shimmer`: what its notes are called off and let go with |
| `lasts` | the moment lasts until its last note |
| `notes` | its notes, in time order |

## A note

| key | |
|---|---|
| `step` | ticks from the track's start (0) |
| `degree` | its row: a degree of the key in the track's scale, 1 its tonic; or `[low, high]`, one drawn at random. None on a drum's track |
| `len` | held so many ticks, or `{ bars = 2 }` (none: as its patch holds it) |
| `vel` | 0 to 1 (1); a note whose velocity comes to 0 (its own, its track's level, its tier's, its size's taken together) is not played |
| `tiers` | a chip: the tiers it plays at, some of its track's (all of them by default) |
| `pan` | -1 to 1, added to the event's (a word's, a gem's) |
| `detune` | semitones added to its pitch, a hair (a bell struck twice) |
| `line` | its mono patch's voice |
| `secs`, `hold` | on a track timed by seconds, in place of `step` and `len` |

### Rows: scales and degrees

| scale | rows | an octave |
|---|---|---|
| `diatonic` | 1 to 15: the key's own seven (major, or natural minor), 1 the tonic, 3 the third, 5 the fifth, 8 the octave | 7 |
| `pentatonic` | 1 to 15: the key's pentatonic, 1 the tonic, 6 the octave (five rows an octave) | 5 |
| `chord` | 1 to 8: the tonic triad stacked, 1 the tonic, 2 the third, 3 the fifth, 4 the octave | 3 |

The diatonic chord tones (1, 3, 5, 8, 10, 12, 15) are the tonic triad in
either mode. The pentatonic is what the conductor's ladder, coins,
glitter, pips and pickups climb, so nothing clashes with the song; its
steps are diatonic degrees by the key's mode:

| pentatonic step | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| in major | 1 | 2 | 3 | 5 | 6 | 8 |
| in minor | 1 | 3 | 4 | 5 | 7 | 8 |

so step 2 is the second in major and the (minor) third in minor: no one
diatonic degree is the same step in both modes, which is why a track says
its scale. A part lower or higher than the rows is a register an octave
down or up (`register` ±12: the same notes).

### No overlap, in order

The notes of a track are in time order (by step, or seconds, then
degree). No two of them on the same row (the same degree and detune, or
the drum) sound at once at a tier they both play at: not starting
together, nor (held for ticks) one before the other ends. A file that
breaks either is refused, naming the track and the notes.

## Kinds of track off the grid

- **`clink`**: a coin on each word: `instruments`, `degrees` and
  `keyless` each taken in turn by the clink's count, at `level`, at
  `thick` within `within` seconds of the last; none while a rung's
  stinger rings.
- **`shower`**: coins pouring `per_beat` a beat for `beats` (or `bars`),
  each one drawn at random from the same lists, at `vel` thinning by
  `thin` to the end, a share `jitter` of it drawn, its pan within
  `spread`.
- **`trail`**: glitter after a word: a grain on each of the grid's next
  `count` sixteenths, each by `chance`, its degree drawn from `degree =
  [low, high]`, its pan within `spread`.
- **`climb`**: the payout's count: bells up the chord (`scale` and
  `keyless` `"chord"`), an eighth each until two beats before the bar ends
  (two at least), then `sixteenths` in sixteenths, each `vel_step` louder
  and `pan_step` further.
- **`call`**: the announcer calling out the tier: `says = "name"` (the
  tier's name, "di-va!") or `"times"` (its rung's multiplier). The words
  and how they are sung are the announcer's (`sfx/conductor/call.rs`).
- **`moment`**: another moment played inside this one at its tier, from
  the event (it lands by its own rule; its end is this one's) or from
  `from = "end"`, where what was played before ends (it does not move the
  end).

## The moments the conductor plays

| moment | when | its tier |
|---|---|---|
| `word` | a word's bubble popped | the rung reached (`none` under the first) |
| `trail` | after a word that reaches no new rung | the rung reached |
| `rung` | a word reaching a new rung: `stinger`, its call, its `payout` | the rung's |
| `riser` | the word before a rung it leads into | the rung led into |
| `shimmer` | each word at a rung that holds it | the rung reached |
| `lost` | the streak lost | the rung it was at |
| `zap` | the rescue shot | — |
| `phrase` | a phrase rated: `chime`, `phrase-call` | the phrase's |
| `jackpot` | the top tier's jackpot | — |
| `payout` | the top rung's encore (also played alone by the Synth tab) | — |
| `chime`, `stinger` | the diploma's points, its best streak | the tier's |
| `tick`, `gem` | the diploma's count-up, a gem | —, the gem's |
| `found` | a step of a song's preparation found something | — |

## Variations

A note's variations (its seed on the synth, and what it draws at random:
a degree, a pan, a coin, a grain's chance) come from a seed of its own, a
hash of the event's count, the moment's name, its track's key and the
note's place in its track. A track's key is its kind, its name and its
instrument (and, among tracks alike in all three, which of them it is).
So a note sounds the same whatever else is played, and a track added,
taken out or moved leaves every other track's notes as they were, but for
a track alike in kind, name and instrument after it (its place among
those moves); a note added or taken out moves the notes after it in its
own track. A layered instrument's layers share their note's seed, each
drawing the next. The tracks' keys are kept with them: an editor changes
a moment's tracks through `Moment::edit_tracks`, which keys them again.

## What stays in code

Where a moment may land (the grid's rule and the conductor's: the next
beat, a downbeat with room, the payout's room); which moment an event
plays and at which tier; what the streak holds (the rung reached, the
riser sounding, when clinks are quiet, the clinks' turn); the held
sounds let go (the riser a breath before its hit, the riser and the
shimmer with the streak, the payout and the glitter called off); the
announcer's words and singing; the ladder's steps; and the diploma's
sheet's own sounds (`sfx/conductor/sheet.rs`, `pen.rs`: its paper, pen,
stamps and tunes on fixed notes in seconds, not on the song's grid).

## Pinned

`player/tests/moments.rs` plays every event (every tier's rung, chime,
phrase, best streak and streak lost, runs of words up past the top, the
payout, the jackpot, the calls, the diploma's moments, a preparation's
results) and every Synth tab sound in five keys and none, on four clocks
(steady at 120 and 97.3, a song in three with sung lines in the way, the
free clock), at 48 and 44.1 kHz, and digests every command it sends the
synth to the bit, and for many what the synth renders, every sample
(`tests/snapshots/moments.txt`; `UPDATE_SNAPSHOTS=1` rewrites them after
a change meant to be heard, `MOMENTS_DUMP=<folder>` writes each piece's
commands to compare two builds by).
