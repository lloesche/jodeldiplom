# Themes as data

The karaoke game's themes (Classic, Halloween, Winter, Spring, Summer,
Fall) move from Rust constants to data, in four stages (agreed with the
owner on 2026-12-02). Stage 1 is done; the rest is later work.

## A theme is a folder

Not one file: a folder holding data files and assets side by side.

```
themes/<name>/
  theme.toml        its name and the theme it is based on (later: colours, grade, effects)
  instruments/      its sounds, a patch of the synth each (<atom>.txt, the Synth tab's patch text);
                    a layered one's patches, a name a line (<name>.layers: Brass.layers)
  moments/          what the game plays at each event (docs/moments.md)
  looks/            (stage 4) the theme's own look settings
  story.txt         (stage 4) instructions for the story's language model
  assets/           (stage 4) pictures, textures, fonts
```

`theme.toml` is TOML (read with the `toml` crate): today the player reads its
`name` and `base` and lets every other key be. One that does not parse is
noted in the trace and has no base.

## Names

- **Instrument**: a sound, one patch of our synth (what the Synth tab
  calls a patch). A theme's instruments are shared by all of its
  moments. Today there is one instrument per atom of the conductor
  (`instruments/Pop.txt`, `instruments/Chime.txt`, …).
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

Every built-in theme is based on `plain`, the game as made: Plain holds
every instrument (each file a whole patch), the others only those they
change (Classic none: it is Plain under its own name). An
empty folder with a `theme.toml` (`name = "mine"`, `base = "fall"`) is a
valid new theme: it is Fall until it has files of its own.

A file is read over the instrument beneath it, from the bottom of its
layers up: a parameter a file leaves out is the one under it, so a
user's file that names only its level is the built-in sound a little
louder. A file that does not read is as if it were not there.

**Resetting** a file means deleting the user's copy: the file under it
stands again. The Synth tab's **Keep** writes the instrument to
`themes/<theme>/instruments/<atom>.txt` in the data folder; **As built**
deletes that file.

The Shader tab's presets (`looks/` in the data folder) stay a library
shared by every theme; stage 4 gives a theme its own look settings.

## The stages

1. **Instruments as data** (done). The resolver, the built-in themes as
   folders (`theme.toml` and `instruments/`), the Synth tab keeping and
   resetting the user's files, and the old `patches/<theme>-<atom>.txt`
   taken over once at the start (to `themes/<theme>/instruments/`, by the
   data folder's take-over). A test renders every built-in instrument
   sample for sample against the sounds the code had before. Colours,
   effects and the conductor's patterns stay in code.
2. **Moments as data**, played by the conductor: what each event plays
   (its tracks: which instrument, which notes, when) moves from the
   conductor's code to `moments/`, the patterns (when a sound lands, the
   arpeggios) included. The game sounds the same.
3. **The sequencer on the Synth tab**: a moment's tracks shown and edited
   on the tab, kept like the instruments. The layers a tier or rung
   switches on (the tier table's rows) are shown and tried out there too.
4. **The rest of the theme as data**: colours, fire, bulbs, coins,
   grade, effects, the menus' dress, the story's instructions
   (`story.txt`, so a theme can have stories of its own), its assets and
   its own look settings (`looks/`, Halloween's foggier). A user's theme
   is then a theme the game can be set to.
