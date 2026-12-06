# Themes as data

The karaoke game's themes (Classic, Halloween, Winter, Spring, Summer,
Fall, on Plain) are data. Three libraries and a theme's two tables make
the game's sound, one word each:

- **Instruments**: sounds saved by name, the Synth tab's: one to eight
  layers struck together, each a patch of our synth, all in the
  instrument's own file.
- **Jingles**: short tunes of tracks, each track playing one instrument,
  the Sequencer tab's (`docs/jingles.md`).
- A theme's **events** (which jingle each game event plays) and
  **swaps** (which instrument it plays in another's place), the Themes
  tab's.

Instruments and jingles know nothing of themes or the game; a theme
knows the game.

## A theme is a folder

```
themes/<name>/
  theme.toml        its name and the theme it is based on (later: colours, grade, effects)
  events.toml       the jingle each event plays, a line an event (event = "jingle")
  swaps.toml        the instruments it swaps, a line an instrument (instrument = "instrument")
  dough.toml        the dough Karaoke mode's words are made of: its pairs and mix-ins
  looks/            (later) the theme's own look settings
  story.txt         (later) instructions for the story's language model
  assets/           (later) pictures, textures, fonts
```

`theme.toml` is TOML: today the player reads its `name` and `base` and
lets every other key be. One that does not parse is noted in the trace
and has no base.

`events.toml` and `swaps.toml` are TOML too, nothing in them but lines of
names (Plain's events, Winter's swaps):

```toml
riser-x32 = "riser-x16"
points-good = "chime-good"
```

```toml
Chime = "Winter Chime"
Pop = "Winter Pop"
```

A file that does not parse maps nothing (noted in the trace); a line that
is not a name is noted and passed over.

- An event a theme's tables do not map plays the jingle named like it
  (none such: it is silent). The events are listed in `docs/jingles.md`.
- An instrument a theme does not swap plays itself. A swap keeps a
  jingle's notes and changes its timbre alone (Winter's chime is the
  Winter Chime in every jingle that plays the Chime). A swap swaps a
  whole instrument, every layer of it. A swap for an instrument there is
  none of is noted and passed over for the one beneath.
- The diploma's sheet's own sounds (its paper, pen, stamps and tunes)
  are played in code on instruments of their own, with the theme's swaps.

`dough.toml` says what Karaoke mode's words are made of
(`docs/felt-plan.md`, `player/src/themes/dough.rs`): the pairs of doughs
its songs take, and the mix-ins kneaded in with the pushed dough. Plain's
says every key, with Classic's pairs (Halloween's, shortened):

```toml
[sparkle]                 # fine silvery specks
on = true
tiers = [0.0, 0.2, 0.45, 0.7, 1.0]   # how dense at each tier, Good first
tint = 0.12               # tinted this much toward the dough
twinkle = 0.2             # the share that twinkles on the beat
size = 0.9                # a speck's radius, in points

[confetti]                # small square chips in the pair's chip colours
on = true
full_at = 32              # the streak at which there are the most
under = 0.33              # the share seen faintly under the dough
size = 0.05               # a chip's side, a share of the string's width

[[pair]]
unsung = "#814A98"        # the background dough, before it is sung
pushed = "#F48405"        # the dough the singing pushes in
chips = ["#FFF6A2", "#039DA3", "#02509E", "#58C5E0", "#F084AA"]
```

A pair needs both its doughs (`#RRGGBB`) and one to five chips that read
(more are let go; a pair without one is passed over, noted in the trace); the built-in pairs keep the chip rule
(`player/src/dough/pairs.rs`: each chip seen against the pushed dough and
their mix, apart from the background dough and from the others). A song
takes the pair whose background dough is nearest a main colour of its
cover or story picture, else one fixed by its id (`dough::choose`). The
first pair is the default look's: Classic's and Plain's is yellow.

## Layers

Every file is read by its path in a theme, through layers, one file at a
time (`player/src/themes.rs`, the one way theme data is read):

1. **The user's theme**: a folder in the data folder
   (`Jodeldiplom Data/themes/<name>/`).
2. **The built-in theme**: compiled into the player in exactly this
   layout (`player/themes/<name>/`), what "As built" goes back to.
3. **Its base**, the same way: a theme names it in its `theme.toml`
   (`base = "fall"`), and whatever it lacks comes from the base, then the
   base's base, up the chain. A base named twice (a circle) ends the
   chain.

`events.toml` and `swaps.toml` are read in all of a theme's layers, key by
key: the user's line stands over the built-in theme's, which stands over
its base's (`player/src/themes/table.rs`). `dough.toml` likewise, the
pairs whole from the first layer that lists any that read, each mix-in's
key from the first layer where it reads (a theme says only what it
changes: Winter its sparkles' density at each tier, besides its pairs),
the built-in Plain's file last under every theme: it is the one place
the defaults are written. A value that does not read, or is out of its
range (a share outside 0 to 1, say), is noted and passed over, the layer
beneath it standing. The user's file holds the
user's lines alone (the Themes tab writes it, nothing of the built-in
file copied into it) and goes once it maps nothing; **Set back** takes the
user's line away, the one beneath standing again. Every built-in theme is
based on `plain`, the game as made; Classic is Plain under its own name.
An empty folder with a `theme.toml` (`name = "mine"`, `base = "fall"`) is
a valid new theme: it is Fall until it has lines of its own.

## The libraries

Instruments and jingles follow one set of rules (`player/src/library/`):

- The built-in items are compiled in (`player/instruments/*.txt`,
  `player/jingles/*.toml`). The user's are in the data folder
  (`instruments/`, `jingles/`), a file an item named as it is.
- A user's item named like a built-in one is the user's edit of it (an
  instrument's layers read over the built-in one's of their labels, a
  parameter one leaves out the built-in layer's; a jingle standing in its
  place); deleted, the item
  is as built again (**As built**). One with a name of its own is the
  user's own. A file that does not read is as if it were not there.
- Names differing in case alone are one item's: a new one, or a rename to
  one, is refused.
- **Save** writes the item's edits, **Save as** a copy under a new name
  (an instrument's every layer; a jingle's copy keeps its seed, so it
  sounds the same), **New** makes one (an instrument on the engine shown;
  a jingle of one empty track), **Rename** and **Delete** act on the
  user's own: an instrument not deleted while a jingle or a theme's swap
  plays it (a rename takes them along); a jingle not while another plays
  it inside it, nor deleted while a theme's event does (a rename takes the
  events' lines along).
- An instrument's layers are edited on the Synth tab, on any instrument
  (added, taken out, swapped). A layer taken from another instrument is a
  copy of it as it was then, linked to its original: no instrument names
  another, so editing one changes another only when it is saved and the
  save's question is answered so (one hop: the original's direct copies,
  or a copy's original and its other copies). Its file is `<name>.txt`, a
  section a layer (a plain one's too), each its line `layer <label>`, its
  sound's `id <32 hex characters>`, a copy's `from <its original's id>`
  (and `own`, once it is kept as its instrument's own), then its patch
  (`engine …`, then `KEY = VALUE` lines); `#` lines say what it is. A plain
  file of a patch alone (an older player's) still reads.
- Every change of a library's files goes through a journal in its folder
  (`change.journal`: every file's new and old bytes written down first,
  every write made before every removal, each made durable, then the
  journal gone durably). A failure puts back what was made; a put-back
  that fails leaves the journal of the put-back. A crash leaves the
  journal, and the next start finishes it before anything reads the
  library (in a session the libraries are not written in too: it only
  finishes what an earlier one wrote); a new change never starts over one
  not finished. A journal that does not read is kept aside as
  `change.journal.unread`, nothing of it done, and said.

An item is shared: editing one changes it wherever it is played, in
every theme. A theme's own variant is a copy under a new name (Save as),
mapped in that theme's `events.toml` or `swaps.toml`.

The libraries and the themes' tables are written on one thread, in the
order asked (`player/src/store/library.rs`), each file whole or not at
all; after each change the player reads them again, the edits not saved
yet kept on (a jingle's draft playing an instrument renamed follows it).
A rename writes the new name, moves the lines naming it (and a swap's
key: refused in a theme that swaps the new name already), then removes
the old name, so a crash anywhere leaves every line naming an item there
is. A rename in case alone writes what the rename keeps (a jingle's seed)
into the file first, then renames it.

## Taken in from older versions

At the start, once, journaled (`player/src/themes/migrate.rs`): the
user's `sounds/` becomes `instruments/`; a theme's `sounds.toml` its
`swaps.toml`; each moment the user kept in a theme (`moments/`) a jingle
of the user's (an edit of Plain's keeps the built-in name, another
theme's is named `<Theme> <moment>` and mapped in that theme's
`events.toml`; one that differed by tier split like the built-ins); the
instruments kept in the themes before there was a library likewise. What
cannot be taken is kept apart in `unmatched/`. Until the plan is through,
nothing is written to the libraries that session (the player says so).

## Later

The rest of the theme as data: colours, fire, bulbs, coins, grade,
effects, the menus' dress (each theme's felt is its `Ui`'s ground, panel
and raised colours, in code for now), the story's instructions (`story.txt`), its
assets and its own look settings (`looks/`); the diploma's sheet's sounds
as events of their own.
