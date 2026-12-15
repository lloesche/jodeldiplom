# The native look

Every screen drawn in iced's widgets takes its look from one place: the
tokens in `player/src/gui/look.rs` and the shared widgets in
`player/src/gui/widgets/`. A screen never has numbers of its own; a widget
it needs and does not find is added there, made for every screen.

The look replaced the terminal's cells with the same player, nothing lost:
every key, click, double click, drag, wheel and hover still works, every
piece of information is still shown, and `player/INTERACTIONS.md` is still
the contract.

## Principles

- **Felt and clay, as the story's pictures are.** The music and the
  covers are the colour. Everything the menus are made of is felt or
  clay drawn on the GPU (wool fibres, stitches, clay prints), never a flat
  fill: the player needs a GPU (at least 8 GB of video memory). Two materials, never mixed in one piece: felt
  for everything that holds things and everything that is only words
  (the ground, the panels, the rows and the selected row with its bead,
  the tabs, the shown one a patch stitched in the accent, a ghost button,
  counts and tags), clay only for what you press (every real button and
  chip, the track's thumb): the button to take in the accent's clay, the
  others in the dress's muted clay. One accent marks what is
  active and what to take. What is raised is lit from
  above (matte: no gloss) and casts a soft shade; clay is domed and stands
  higher than felt. Each karaoke
  theme dresses it in its own colours (Classic: deep warm burgundy felt, a cream selected row and yellow clay;
  Halloween: purple-black felt, a green selected row and pumpkin clay).
- **Proportional type**, with figures all one width where numbers change
  (times, rates, counts). Monospace only where alignment is the point.
- **Space over lines.** Grouping comes from spacing and surfaces, not
  box-drawing borders. An edge only where a surface needs one: 1 point,
  low contrast.
- **Soft, chunky geometry, at the pictures' size.** Buttons 52 points
  high with 21-point words, chips and small buttons 40 with 17, the tabs
  56 with 17, as the felt-and-clay pictures have them (their clay's
  prints and rolled edge at that scale). A window under 560 points high
  takes the chips' height for its tabs and its bottom bar's buttons
  (`metrics::compact`), so its panes keep their room. Rounded corners: 10
  points for controls and rows, 16 for panels and the tabs, pills for
  buttons with words, chips, toggles and tracks.
- **Motion that explains.** Hover and selection ease in over 120 ms (a
  clay piece rises 3 points, grows 4 % and casts a longer shade; the accent's
  clay glows, the muted clay faintly; a felt row or tab eases its colour),
  a press over 70 ms (clay squashes 5 % wider and 10 % lower, sitting down
  on its foot), panels and overlays ease over 160 ms. Nothing animates
  for its own sake, and a calm screen still rests (30 frames a second while only the spectrum
  moves, otherwise none).
- **Readable across the room** for Karaoke, comfortable at a desk for
  browsing. Sizes come from the type scale.

## Tokens: `gui::look`

The colours are the dress of the karaoke theme in force (`theme::Ui`, a
theme's `ui`: set in `Theme::PLAIN`, changed by the themes that want their
own), its fields named by their role as the functions of `look` that read
them. The dress is worn per thread, and the rule is: the window wears it as
it builds its view (`look::wear`, in `gui::screens::view`; the setup screen
wears the settings' theme), colours are read only on the window's thread
after that, and a canvas that keeps what it drew (its cache) keys it on
the dress worn (`look::worn`, compared by value), so a theme changed is
the next frame's; the lanes' tiles, painted apart from the view, take the
dress of the state's theme as `Lanes::show` is handed it:

| Colour | Classic | Use |
|---|---|---|
| `ground()` | #2a1219 | the window's felt ground |
| `panel()` | #4a2030 | panels, the list pane, the bottom bar |
| `raised()` | #5c2a3c | cards, menus, the palette overlay, hovered rows, the shown tab's patch |
| `selection()` | #f1e2c2 | the selected row: cream felt (with the accent's bead at its left) |
| `selection_ink()` | #2a253a | text on the selected row (a row draws what it shows in `look::on_selection`, the selection's share eased in: the inks and every `look::Tone` read meanwhile are the cream's, its dim and faint inks towards it and the status colours darkened) |
| `thread()` | #1a0a10 | the 1-point edges that remain, the groove of a track |
| `stitch()` | #d9cfb6 | the running stitches round the panels and cards |
| `accent_thread()` | #ffe78a | the focus ring |
| `ink()` | #f4ecdc | primary text |
| `dim_ink()` | #bdbcd3 | secondary text, labels |
| `faint_ink()` | #9a9bb5 | hints, what cannot be used now |
| `accent()` | #f2c43c | the play head, the shown tab's stitches, the clay of the button to take, the selected row's felt bead |
| `clay()` | #cfc6b4 | the muted clay of the other buttons (secondary ones, chips) |
| `clay_ink()` | #2a253a | text pressed into the muted clay |
| `thumb()` | #f6f0e4 | the track's thumb |
| `accent_ink()` | #3d2a0c | text on the accent (pressed into clay: the clay's shade above the letters, its light below) |
| `glow(a)` | #ffd870 | the glow round a button under the pointer (clay's bright, felt's faint) |
| `shade(a)` | the ground, darker | the shade what is raised casts |

A test holds every theme's dress legible (`every_themes_menus_are_legible`:
the ink at a contrast of at least 7 on the ground, the panels and raised felt, the dim ink 4.5, the
faint ink 3 on a panel and on raised felt, the accent's ink 7 on the
accent, the selected row's ink 7 and its dim ink 4.5 on its light felt). The status
colours stay the palette's (`view::palette`) in every theme:

| Token | Value | Use |
|---|---|---|
| `GOOD`, `WARN`, `FAIL` | #2ecc71, #f0a03c, #eb5050 | status |
| `FOLDER` | #82b4ff | folders in the browser |
| `SOURCE` | #96a0c8 | the file's rate, the spectrum's curve |

The Transition tab's and the Karaoke tab's lanes are painted into tiles in
the dress of the theme in force (their grounds, words, cursor and
playhead), painted afresh when it changes.

`look::alpha` gives a colour at an opacity; `look::tint` mixes a tone
over a ground as the eye sees it, so a faint tint stays faint;
`look::lit` lightens a colour towards white (the top of something round)
or darkens it towards black (its foot).

| Scale | Values (points) |
|---|---|
| Spacing (`space`) | 4 within a group, 8 between controls, 12 inside a row or card, 16 a panel's padding, 24 between a panel's groups, 32 round a whole screen |
| Radii (`radius`) | 10 controls and rows, 16 panels and cards, 999 pills |
| Type (`size`) | 12 caption, 13 label (semi-bold, dim), 14 body, 17 a chip's, a small button's and a tab's words, 18 title (Fredoka semi-bold), 21 a button's words, 28 display (Fredoka semi-bold: Now Playing's title) |
| Heights (`height`) | 34 a list row, 28 a dense row, 52 a button, 40 a chip and a small button, 56 the tabs, 6 a progress bar, 6 a track, 16 an icon, 22 an icon in a button |
| Lines (`line`) | 1 an edge, 2 the focus ring |
| Depth (`depth`) | 4 raised felt's height, 7 clay's, 3 the lift under the pointer, 4 % the growth, 5 % wider and 10 % lower clay's squash, 3.5 and 5 the soft shade's drop and blur at rest (twice as long under the pointer) |
| Motion (`motion`) | 120 ms hover and selection, 70 ms a press, 160 ms panels and overlays |

The faces are built in (`look::font`): Fredoka, round and chunky, for
titles (semi-bold), buttons and tabs (medium); Nunito for the rest: bold
for a list's rows (extra-bold for the one playing), medium for body text,
semi-bold for labels, bold for numbers. Nunito's figures are all one
width, so numbers that change do not jitter (Fredoka's are not, and
iced's text cannot ask for its tabular ones). A heading (a screen's, a
card's) is pressed into the felt (`widgets::title`: on one line, drawn
three times, the felt's shade a point above it and its lit edge a point
below it, then the ink); links, rich text and figures in the titles' face
are drawn plain. Without the built-in fonts (some tests) it is iced's
sans-serif.

## Shared widgets: `gui::widgets`

- **Plates** (`plate`): a piece of felt or clay (`plate::Felt`,
  `plate::Clay`, each its own builder; `plate::ground` the window's), drawn
  on the GPU as the story's pictures have them. Its shape is maths
  (`plate/shape.wgsl`, held to its processor's twin in `plate/shape.rs` by
  `shader_check`): a rounded body with a bevel lit from the upper left
  (a warm light, as the prototype's), a running
  stitch with its holes along its edge, the soft shade it casts and a
  tight one at its foot, the glow round it. Felt has a fuzzy edge with a
  few stray fibres; clay is matte, hand-shaped (a low wobble of its
  outline, fixed per piece), with a thick rolled edge and, on a wide
  button, a thumb's dent at one end clear of its label. The wool fibres
  and the clay's prints and tool marks come from two small swatches
  (`player/assets/felt.rg8`, `clay.rg8`, 1024² of height and tone, drawn
  by FLUX.2 klein with the felt LoRA and made tileable:
  `assets/swatches.txt`), read at six texels a point fixed to the piece
  (a word's string of dough from its middle line's first point, in
  points: its prints ride with it as the lane scrolls, never stand still
  on the screen nor breathe with its width), as the research's
  prototype read them (`examples/look_mock.rs` draws its mock-up in the
  player's widgets, to compare). Colours come per piece from the theme's dress: no theme in the
  shader. A widget's plates are one primitive (`plate::draw`), every
  primitive of a frame one buffer of instances, each drawn by one
  instanced draw of one pipeline (`plate/gpu.rs`, `plates.wgsl`). The
  material is one file both the menus and the stage read
  (`plate/surface.wgsl`: a piece's surface from a `PieceIn`, its colour
  once its normal is known), over the shapes' maths, every function of
  which `shader_check` holds to its twin in both pipelines' shaders. iced
  draws a layer's primitives after its quads and under its text, and
  clips them only to their own bounds: a widget hands its plates over cut
  to its viewport (so a scrolled list's stay in the list), and draws what
  lies on them (text, icons, a key's cap, the focus ring) in a layer of
  its own over them (`plate::over`). The player needs a GPU (at least 8 GB)
  and does not start without one. Clay lifts under the pointer and gives to a press;
  felt does not move (a row, a tab eases its colour). Every surface of
  every screen is a plate: the buttons, the tabs, the rows, the tracks,
  the tags, the keys' caps, the switches, the wells, the Mixer's strips.
  Small pieces built on them: `plate::led` (a clay LED: a low bead dull
  in its tone while off, its colour shining through it, brightest on its
  dome, and glowing round it while on: the shader's `lamp`, held to
  `plate/shape.rs`'s twin), `plate::groove` (a level: a groove sunk into
  the felt, filled with a tone's felt) and `plate::well` (felt sunk in: a
  readout's, a field's, a meter's). `Piece::salted` gives the beads of a
  column hands of their own, so no print repeats down it.
- **Felt** (`felt`): content on a sheet of felt, itself a plate with what
  it holds in a layer over it: the window's ground (`ground`, every
  screen's), a panel or a card (`panel`, `card`), the bottom bar (`bar`);
  or on pieces of its own made from its bounds and the pointer as it is
  drawn (`plated`: a tag's patch, a well, a piano's keys).
- **Buttons** (`button`), clay with its words pressed into it (the
  clay's shade above the letters, its light below): `primary` (a pill of
  the accent's clay: the one to take), `secondary` (a pill of the muted
  clay), `ghost` (words alone on the felt, as a tab: under the pointer,
  and while what it opens is shown, `Button::active`, a raised felt patch
  stitched in the accent comes up under them, never clay), `icon` (a
  square ghost round an icon), `round` (a disc of the
  accent's clay round an icon), `chip` (a small pill of the muted clay: a
  switch, faded and struck through while off). Each has hover (it rises;
  the accent's clay glows, the muted clay faintly), pressed (squashed),
  focused (a 2-point ring in the accent's thread) and disabled (low,
  faded clay) states; a label can lead with an icon and name its key.
- **Surfaces** (`panel`): a panel (the list pane, a screen's body) and a
  card on it, felt sheets stitched round in the stitches' thread, lying a
  little off what is under them;
  a note of felt tinted and stitched in a tone for what needs attention, a
  status mark (`badge`: a bead of clay, a dimple sunk into the felt while
  it is only to come), a clay LED (`led`) and a row of them for a level
  (`leds`: the microphone's), tags on patches of felt tinted in their
  tone, a key's cap (a patch of the cream felt), a heading pressed into
  the felt.
- **Rows** (`rows`): a list's row, an icon, a title and its details at the
  right, under the pointer on the felt its ground takes
  (`look::hovered`: the raised felt on a panel, a step into the shade on
  a card or the palette; a panel holding rows is padded clear of its
  stitches, `panel::ROWS_INSET`), selected raised off the panel with a
  bead of the accent's felt at its left.
- **Items** (`item`): a card's rows that take a click (a setting, a device,
  a folder; selected, raised on the cream felt with the accent's bead) and
  segmented controls (a groove sunk into the felt, the chosen segment a
  pill of the accent's clay, the others words on the felt).
- **Switches and checks** (`switch`): a groove sunk into the felt with a
  bead of clay in it (the accent's at the right while on), a dimple with a
  bead of the accent's clay in it while on (the check pressed into it);
  the row they are on takes the click.
- **Choices** (`choices`): the value that opens a list on a chip of the
  muted clay (it lifts under the pointer), the chosen entry's mark a lit
  LED, the list floating on a card of raised felt with a long shade.
- **Piano** (`piano`): keys of clay, the white ones pale, the black ones
  dark and standing higher, a held key in the accent and pressed down.
- **Tabs** (`tabs`): a segmented control on a felt track whose raised
  felt patch, stitched in the accent, slides to the tab shown; the tab
  under the pointer on raised felt; a tab can carry a count (plain words
  beside its name, on the felt: not clay, it is not pressed).
- **Track** (`track`): the seek bar's or a slider's groove of thread sunk
  into the felt, filled with the accent's felt, a ball of pale clay for
  its thumb under the pointer or while held; a press is a grab.
- **Progress** (`progress`: a groove), **spectrum** (`spectrum`, a plot
  drawn on the felt), **cover** (`cover`, rounded, a soft shadow, a shade
  under text over it), **link** (`link`, underlined under the pointer).
- **Key hints** (`hints`), **keeping what the keys are on in view**
  (`reveal`), and **an area that takes the pointer** over a picture drawn
  by something else (`area`, the Transition tab's lanes).
- **Icons** (`icons`): vector paths in one module, one stroke weight
  (two units of a 24-unit square), round ends, sized from the type scale,
  in the colour of the text round them: check, cross, retry, download,
  alert, play, pause, previous, next, stop, settings, help, folder, note,
  playlist, queue, up, chevron, search, command, pin, undo, redo. No
  icon fonts and no emoji for the chrome.
- **Field** (`field`): a text input in a well sunk into the felt
  (`sunk`), the accent's ring while it has the keys (Karaoke mode's Edit
  Mode's word or line); what a search or a filter types goes in the same well, a
  running stitch in the accent round it while typed into
  (`search_well`).

## The Mixer and the karaoke stage

- **The Mixer** (`gui::mixer`): each strip a card of the panel's felt on
  the felt ground (raised and stitched in the accent while selected), its
  name on a patch of felt (the accent's while selected), its lamps clay
  LEDs, its bars grooves, its level in a well; the fader's slot a groove
  sunk into the felt (lit in the accent's felt up to the cap while
  selected), its cap a knob of clay (pale, the accent's while selected,
  its line pressed in), each meter a column of clay LEDs in a well in the
  status colours with the peak held a bead brighter, the master's clip
  lamps LEDs. The scale's ticks lie under the cap, its numbers over all.
- **The karaoke stage** (`gui::stage::shapes::made`): its own pieces in
  the same felt and clay, made by the same builders (`plate::Felt`,
  `plate::Clay`, in points at the stage's scale) and packed into the
  stage's instances (`made::instance`), drawn by the menus' material in a
  pipeline of their own (`Group::Made`, `made.wgsl` only unpacking; the
  normal from the surface's height a pixel across and down, as the stage
  draws outside uniform control flow; their shade black over the
  picture): the multiplier's ×

  pressed into a disc of the accent's clay, glowing more up the rungs,
  its name and streak on a patch of dark felt stitched in the tier's
  colour; the score on a patch of raised felt; the count-in on a round
  patch stitched in the accent; Next a pill of the accent's clay, its
  word pressed in, swelling and glowing with its pulse. The controls' bar
  is a band of the panel's felt. The lyrics stay plain.


## Checking a screen

- `cargo run -p jodeldiplom --example look_sheet` draws every token and
  widget, in every state, on one sheet, as the window draws.
- `cargo run -p jodeldiplom --example shots` draws the screens as the
  window does, headless (`--theme NAME`: in that theme's dress;
  `--smallest`: also in the window's smallest size, 480 × 300), at 1280 × 800 at scale 1 and 1512 × 982 at scale
  2 (a laptop's), each with its model's text: nothing lost, and the new
  one at least as clean.
- `cargo run -p jodeldiplom --example look_mock -- OUT_DIR --theme NAME`
  draws the felt-and-clay pictures' mock-up in the player's widgets, to
  hold the look to them.
- `examples/view_cost.rs` keeps the view's cost a frame in view: it is
  built again on every tick at the display's refresh.
