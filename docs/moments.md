# The game's moments

What the karaoke game plays at each event (a word's pop, a rung reached,
a phrase's chime, the payout, a streak lost, the rescue shot, the
diploma's count-up) is a **moment**: a file in a theme's `moments/`
folder, TOML, read into one model (`player/src/moment/`, `Moment`) and
played by the sound conductor (`player/src/sfx/conductor/`). A theme's
moments are read through its layers like its other files (`docs/themes.md`:
the user's file over the built-in one, a theme's base's for what it lacks;
a file that does not read is noted and the one beneath it taken). The
built-in ones are Plain's (`player/themes/plain/moments/`), which every
built-in theme is based on, so every theme plays them on its own
**instruments** (an instrument is a patch of the theme: `Pop`, `PopBody`,
`Chime`, `BrassSaw`, … as the Synth tab names them). For now the game
plays the built-in moments (`moment::book`); the user's own are read the
same way once an editor makes them.

## A moment

```toml
# A rung of the multiplier reached: … Its tier is the rung's.
lands = "beat"     # now | beat | downbeat | payout
length = 2         # sixteenths from the hit it lasts at least
tail = 2           # sixteenths after its last lasting note

[[track]]
kind = "pickup"
instrument = "Pluck"
scale = "pentatonic"
register = 60
notes = [
  { degree = -1, vel = 0.5, pan = -0.2 },
  { step = -0.5, degree = 0, vel = 0.55, pan = -0.1 },
]

[[track]]
name = "octave"          # a layer: the Synth tab shows it at its tiers
tiers = ["Great"]
instrument = "Chime"
register = 60
notes = [
  { degree = 8, keyless = 115, vel = 0.56, pan = 0.2 },
]
```

- **`lands`**: where the moment lands, by one of the conductor's rules
  (which stay in code): at once on the event's frame; on the next beat;
  on a bar's first beat with room for a phrase's moment before the next
  sung line; or the payout's (a bar's first beat with room for its two
  bars, a bar counted at least two beats, its lead-in's beat clear of the
  singing). Its **hit** is where it lands; **now** is the event's frame.
- **`length`**, **`tail`**: where it ends, at least `length` sixteenths
  after the hit, or `tail` after the last note of its tracks marked
  `lasts = true`. A rung's end is when the clinks may ring again and when
  its payout starts.
- **tracks**, played in their order.

## A track

| key | |
|---|---|
| `name` | a layer's name (the Synth tab lists the named tracks a tier plays) |
| `kind` | `notes` (the default) or one of the kinds below |
| `tiers` | the tiers it plays at: `none` (under the first), `Good` … `Diva` (`crate::tiers::Tier`); all by default |
| `instrument` | the instrument its notes play (a note may name another) |
| `level` | 0 to 1, its notes' velocities taken by it (1) |
| `at`, `at_bars`, `at_secs` | where it starts from the hit: sixteenths, bars, seconds (negative: a lead-in, played only where it starts at or after the event and the landing rule found room) |
| `scale` | `diatonic` (the default), `pentatonic` or `chord` |
| `register` | the lowest MIDI note the key's tonic is put at (60) |
| `tag` | `payout`, `streak`, `riser` or `shimmer`: what its notes are called off and let go with |
| `lasts` | the moment lasts until its last note |
| `notes` | its notes |

Bars, sixteenths and seconds are each counted in frames by themselves,
then added (the hit, the track's start, the note's step, its seconds).

## A note

| key | |
|---|---|
| `step` | sixteenths from the track's start (0); halves and quarters are thirty-seconds and sixty-fourths |
| `secs` | seconds after its step (0) |
| `degree` | its degree of the key in the track's scale (1 the tonic), or `[low, high]`: one drawn at random |
| `pitch` | a MIDI note whatever the key, in place of a degree (a drum, a noise's band) |
| `semitones` | added to its pitch (an octave down: -12; a bell detuned a hair: 0.07) |
| `keyless` | what it plays with no key known: a MIDI note, or `"high"` (the chord scale's high notes, 96 103 108 115 by chord tone); none: it is silent then. A note with a `keyless` and no `degree` plays only with no key |
| `rises` | its degree rises with the moment's count (the count-up's tick, a preparation's step) |
| `vel` | its velocity, 0 to 1 (1); a note at 0 is not played |
| `pan` | -1 to 1, added to the event's (a word's, a gem's) |
| `spread` | a pan drawn at random within it |
| `len`, `len_bars`, `hold` | held so many sixteenths, bars or seconds (none: as its patch holds it) |
| `line` | its mono patch's voice |
| `echo` | `{ secs, semitones, vel }`: a bounce after it, its velocity a share of the note's |
| `instrument` | another instrument than the track's |
| `size`, `keyless_vel` | a ladder's (below) |

### Degrees

**Diatonic** degrees are the key's own scale (major, or natural minor):
1 the tonic, 3 the third, 5 the fifth, 8 the octave, 15 two octaves up; 0,
-1 … under the tonic. The tonic triad's tones (1, 3, 5, 8, 10, 12, 15 …)
are the same chord the conductor's arpeggios have always run through, in
either mode.

**Pentatonic** degrees are steps of the key's pentatonic, which the
conductor plays in so that nothing clashes with the song: 1 the tonic, 6
the octave. A step is a diatonic degree by the key's mode:

| pentatonic step | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| in major | 1 | 2 | 3 | 5 | 6 | 8 |
| in minor | 1 | 3 | 4 | 5 | 7 | 8 |

so step 2 is the second in major and the (minor) third in minor: no one
diatonic degree is the same step in both modes. The word's ladder, the
coins, the glitter, the pips and the pickups climb the pentatonic and say
so (`scale = "pentatonic"`); an editor shows them in key through this
table.

**Chord** degrees are the tonic triad stacked (1, 2, 3, 4: the tonic, the
third, the fifth, the octave): for a note that rises by chord tones (a
preparation's result, a step up for each later step).

### No overlap, in order

No two notes of a track on the same pitch (degree, or MIDI note, its
semitones added) sound at once: not starting together, nor (held for
sixteenths on the grid) one before the other ends. The notes of a track
are in time order: by step, then seconds, then degree. A file that breaks
either is refused, naming the track and the notes. (A clink's notes are
taken in turn and a shower's drawn at random, a pickup's first plays at
once: those are exempt from the order.)

## Kinds of track off the grid

- **`pickup`**: into the hit: its first note at once, the others before
  the hit (negative steps) where they come a quarter of a sixteenth after
  the event at least; none at all when the hit is under 80 ms away.
- **`ladder`**: a word's pop on the pitch ladder. Its degrees count from
  the ladder's step (1: the step itself; a step a word, the tonic an
  octave up at each rung: `sfx/conductor/ladder.rs`), its velocity `vel +
  size × the word's size`. With no key the ladder is brightness, not
  pitch: its `keyless` notes at `keyless_vel × (a + b × the step) × (1 +
  c × size)`, `bright = [a, b, c]`.
- **`clink`**: a coin on each word, its notes taken in turn, at `level`,
  at `thick` within `within` seconds of the last; none while a rung's
  stinger rings.
- **`trail`**: glitter after a word that reaches no new rung: a grain on
  each of the grid's next `count` sixteenths, each by `chance`, its
  degree drawn from `degree = [low, high]`, its pan within `spread`, with
  no key on `keyless = [...]` in turn.
- **`shower`**: coins pouring `per_beat` a beat for `beats` (or `bars`),
  each one of its notes drawn at random, at `vel` thinning by `thin` to
  the end, a share `jitter` of it drawn, its pan within `spread`.
- **`climb`**: the payout's count: bells up the chord, an eighth each
  until two beats before the bar ends (two at least), then `sixteenths`
  in sixteenths, each `vel_step` louder and `pan_step` further.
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

## The same as before

`player/tests/moments.rs` plays every event (every tier's rung, chime,
phrase, best streak and streak lost, runs of words up past the top, the
payout, the jackpot, the calls, the diploma's moments, a preparation's
results) and every Synth tab sound in five keys and none, on four clocks
(steady at 120 and 97.3, a song in three with sung lines in the way, the
free clock), at 48 and 44.1 kHz, and digests every command it sends the
synth to the bit, and for many what the synth renders, every sample. The
digests were taken from the conductor before its moments became data
(`tests/snapshots/moments.txt`); they are the same.
