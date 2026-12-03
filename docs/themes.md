# Themes as data

The karaoke game's themes (Classic, Halloween, Winter, Spring, Summer,
Fall) move from Rust constants to data, in four stages (agreed with the
owner on 2026-12-02). Stage 1 is done; the rest is later work.

## A theme is a folder

Not one file: a folder holding data files and assets side by side.

```
themes/<name>/
  theme.toml        its name and the theme it is based on (later: colours, grade, effects)
  sounds.toml       the sounds it plays the game's roles on, a role a line (role = "sound")
  moments/          what the game plays at each event (docs/moments.md)
  looks/            (stage 4) the theme's own look settings
  story.txt         (stage 4) instructions for the story's language model
  assets/           (stage 4) pictures, textures, fonts
```

`theme.toml` is TOML (read with the `toml` crate): today the player reads its
`name` and `base` and lets every other key be. One that does not parse is
noted in the trace and has no base.

`sounds.toml` is TOML too, nothing in it but mappings (Winter's):

```toml
Chime = "Winter Chime"
Pop = "Winter Pop"
```

One that does not parse maps nothing (noted in the trace); an entry that
is not a name is noted and passed over.

## Names

- **Sound**: a patch of our synth (`<name>.txt`, the Synth tab's patch
  text), or a layered one (`<name>.layers`, a sound's name a line, every
  note struck on each: `Brass`). The sounds are a library of their own,
  knowing nothing of themes (`player/src/sounds.rs`): the built-in ones
  in `player/sounds/`, the user's in `Jodeldiplom Data/sounds/`.
- **Role**: a name the game plays a sound by: each atom of the conductor
  (`Pop`, `Chime`, `SlamClap`, …) and the layered ones the moments name
  (`Brass`). A theme maps a role to a sound in its `sounds.toml`; a
  role it does not map is its base's, and one no theme maps plays the
  sound named like it (`player/src/themes/roles.rs`).
- **Instrument**: what a moment's track names (`instrument = "Pluck"`): a
  role.
- **Moment**: what the game plays at an event (a word hit, a tier, the
  payout, the diploma's reveal).
- **Track**: an instrument's part in a moment.

## Layers

Every file is read by its path in a theme, through layers, one file at a
time (`player/src/themes.rs`, the one way theme data is read):

1. **The user's theme**: a folder in the data folder
   (`Jodeldiplom Data/themes/<name>/`). A file here stands over the
   built-in file at the same path.
2. **The built-in theme**: compiled into the player in exactly this
   layout (`player/themes/<name>/`, embedded by `player/build.rs` with
   `include_bytes!`, on every platform). This is what "As built" goes back
   to.
3. **Its base**, the same way: a theme names it in its `theme.toml`
   (`base = "fall"`), and whatever it lacks comes from the base, then the
   base's base, up the chain. A base named twice (a circle) ends the chain.

Every built-in theme is based on `plain`, the game as made: Plain maps no
role (each plays the built-in sound named like it), the others map those
they change to sounds of their own, named after the theme (`Winter Chime`,
`Halloween Pop`; Classic none: it is Plain under its own name). An empty
folder with a `theme.toml` (`name = "mine"`, `base = "fall"`) is a valid
new theme: it is Fall until it has files or mappings of its own.

`sounds.toml` is read in all of a theme's layers, role by role: the
user's mapping stands over the built-in theme's, which stands over its
base's. The user's file holds the user's mappings alone (the Themes tab
writes it; nothing of the built-in file is copied into it), and goes once
it maps nothing. A mapping to a sound there is none of (or one that cannot
play the role: an atom plays a patch, a layered role a layered sound whose
layers are atoms' names) is noted and passed over for the one beneath.

**Resetting** a file means deleting the user's copy: the file under it
stands again.

## Sounds

The sound library has two layers: the built-in sounds and the user's. A
user's sound named like a built-in one is the user's edit of it: a patch
is read over the built-in one (a parameter it leaves out is the built-in
one's, so a file naming only its level is the built-in sound a little
louder), a layered one stands in its place; deleting it sets the sound
back as built. A user's sound with a name of its own is a new sound, a
patch read over its engine's defaults. A file that does not read is as if
it were not there, and so is one of the other kind than the built-in sound
of its name (a stray `Brass.txt`). The Synth tab is the library's own
editor: **Save** writes the sound selected to `sounds/<sound>.txt` in the
data folder (over a built-in sound: the user's edit of it), **Save as**
and **New** make a sound of the user's own (a layered one's edited layers
copied as sounds of their own, `<new name> <rest of the layer's name>`,
its other layers the originals), **Rename** and **Delete** act on the
user's own (not one a layered sound strikes), **As built** deletes the
user's file over a built-in sound.

A sound is shared: editing one changes it wherever it is played, in every
theme that maps a role to it (editing `Nib` changes every theme that plays
Plain's nib). A theme's own variant is a sound kept under a new name
(**Save as**) and mapped to the role in that theme.

A sound's name is exactly its file's. Names differing in case alone are
one name to the library: a new sound or a rename to one is refused. A file
made by hand under another case than a built-in sound's (`chime.txt`
beside the built-in `Chime`) is a sound of its own, not an edit of
`Chime`.

The library is written on one thread, in the order asked; after each
change the player reads the library and the mappings again, the edits not
kept yet kept on. A rename writes the new name, moves the user's themes'
mappings to it, then removes the old name, so a crash anywhere leaves
every mapping naming a sound there is (a theme whose file does not read is
let be and said, and the old name kept for it). A rename in case alone
renames the file in place, then moves the mappings: a crash between leaves
them naming the old spelling, which plays the sound beneath until mapped
again. While the library is not written (an unfinished migration), Keep,
and an As built that would remove a kept file, are refused on the tab (an
edit never kept is still dropped), and a keep the disk does not hold
after a change is read back stays an edit.

The instruments kept in the user's themes before there was a library
(`themes/<theme>/instruments/<atom>.txt`) are taken in once at the start
(`player/src/themes/migrate.rs`, journaled): Plain's become the user's
edits of the built-in sounds of their names, another theme's a sound named
after the theme (`Halloween Nib`), whole, sounding as it did, mapped in
that theme's `sounds.toml` in the user's themes. What cannot be taken is
kept apart in `unmatched/themes/`. Until the plan is through, nothing is
written to the library that session (the player says so).

The Shader tab's presets (`looks/` in the data folder) stay a library
shared by every theme; stage 4 gives a theme its own look settings.

## The stages

1. **Instruments as data** (done). The resolver, the built-in themes as
   folders, the Synth tab keeping and resetting the user's files, and the
   old `patches/<theme>-<atom>.txt` taken over once at the start. A test
   renders every built-in instrument sample for sample against the
   sounds the code had before. Colours, effects and the conductor's
   patterns stay in code. Since 2026-12-03 the instruments are a sound
   library of their own (`player/sounds/`), each theme mapping the game's
   roles to its sounds; a test pins every built-in theme's every role's
   patch as it was before.
2. **Moments as data**, played by the conductor: what each event plays
   (its tracks: which instrument, which notes, when) moves from the
   conductor's code to `moments/`, the patterns (when a sound lands, the
   arpeggios) included. The game sounds the same.
3. **The sequencer on the Themes tab**: a moment's tracks shown and edited
   on the tab, kept like the instruments. Since 2026-12-03 the Themes tab
   (beside the Synth tab, which is a synth alone) brings a theme's sounds
   and moments together: its roles with the sounds they play (chosen from
   the library, set back to the one beneath) and the sequencer. The layers
   a tier or rung switches on (the tier table's rows) are shown and tried
   out there too; a later stage replaces the tier controls with an
   event-to-sound table.
4. **The rest of the theme as data**: colours, fire, bulbs, coins,
   grade, effects, the menus' dress, the story's instructions
   (`story.txt`, so a theme can have stories of its own), its assets and
   its own look settings (`looks/`, Halloween's foggier). A user's theme
   is then a theme the game can be set to.
