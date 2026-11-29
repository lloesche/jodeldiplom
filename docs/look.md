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
  covers are the colour. Two materials, never mixed in one piece: felt
  for everything that holds things (the ground, the panels, the rows, the
  tabs, felt buttons), clay for everything you press (the button to take,
  the track's thumb, the selected row's bead). One accent marks what is
  active and what to take, in clay or in felt. What is raised is lit from
  above (matte: no gloss) and casts a soft shade; clay is domed and stands
  higher than felt. Each karaoke
  theme dresses it in its own colours (Classic: navy felt and yellow clay;
  Halloween: purple-black felt and pumpkin clay).
- **Proportional type**, with figures all one width where numbers change
  (times, rates, counts). Monospace only where alignment is the point.
- **Space over lines.** Grouping comes from spacing and surfaces, not
  box-drawing borders. An edge only where a surface needs one: 1 point,
  low contrast.
- **Soft, chunky geometry.** Rounded corners: 10 points for controls and
  rows, 16 for panels, pills for buttons with words, chips, toggles,
  tracks and tabs.
- **Motion that explains.** Hover and selection ease in over 120 ms (a
  raised piece rises 3 points, grows 4 % and casts a longer shade; clay
  glows, a felt button faintly), a press over 70 ms (clay squashes 5 % wider and 10 % lower,
  sitting down on its foot; felt compresses in place: flatter, darker,
  its shade gone), panels and overlays ease over 160 ms. Nothing animates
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
| `ground()` | #141521 | the window's ground |
| `panel()` | #1d1f30 | panels, the list pane, the bottom bar |
| `raised()` | #272a40 | cards, menus, the palette overlay, hovered rows, felt buttons |
| `selection()` | #343855 | the selected row (with the accent's bead at its left) |
| `thread()` | #353955 | the 1-point edges that remain, the empty part of a track |
| `accent_thread()` | #ffe78a | the focus ring |
| `ink()` | #f1ece0 | primary text |
| `dim_ink()` | #a9a8c0 | secondary text, labels |
| `faint_ink()` | #767793 | hints, what cannot be used now |
| `accent()` | #f6cf3f | the accent's clay and felt: the play head, the active tab, the button to take, the selected row's bead |
| `thumb()` | #f3ead2 | the track's thumb |
| `accent_ink()` | #2b1f08 | text on the accent |
| `glow(a)` | #ffd84a | the glow round a button under the pointer (clay's bright, felt's faint) |
| `shade(a)` | the ground, darker | the shade what is raised casts |

A test holds every theme's dress legible (`every_themes_menus_are_legible`:
the ink at a contrast of at least 7 on every felt, the dim ink 4.5, the
faint ink 3 on a panel and on raised felt, the accent's ink 7 on the
accent). The status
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
| Type (`size`) | 12 caption, 13 label (semi-bold, dim), 14 body, 18 title (Fredoka semi-bold), 28 display (Fredoka semi-bold: Now Playing's title) |
| Heights (`height`) | 34 a list row, 28 a dense row, 34 a button, 26 a chip, 24 a small button, 6 a progress bar, 6 a track, 16 an icon |
| Lines (`line`) | 1 an edge, 2 the focus ring |
| Depth (`depth`) | 3 the lift under the pointer, 4 % the growth, 5 % wider and 10 % lower clay's squash, 2 the tight shade's drop, 4 and 12 the soft shade's drop and blur, 16 the glow's blur |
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

- **Plates** (`plate`): a raised piece of felt or clay (`Material`) in
  iced's own quads, so the GPU and the CPU renderer draw it alike: a glow
  round it, the soft shade it casts, its body lit from above (matte) with
  a tight shade at its foot; felt lying flat is one quad. It lifts under
  the pointer and gives to a press as its material does. The buttons, the
  tabs, the rows and the track are plates.
- **Buttons** (`button`): `primary` (a pill of the accent's clay: the one
  to take), `secondary` (a pill of raised felt), `ghost` (text alone,
  raised under the pointer), `icon` (a square ghost round an icon),
  `round` (a disc of the accent's clay round an icon), `chip` (a small
  felt pill: a switch, struck through while off). Each has hover (it
  rises; clay glows, a felt button faintly), pressed (clay squashed, felt compressed), focused
  (a 2-point ring in the accent's thread) and disabled (flat felt)
  states; a label can lead with an icon and name its key.
- **Surfaces** (`panel`): a panel (the list pane, a screen's body) and a
  card on it, felt lit from above, edged in thread, casting a soft shade;
  a tinted note for what needs attention, a status disc, tags on pills, a
  key's cap, a heading pressed into the felt.
- **Rows** (`rows`): a list's row, an icon, a title and its details at the
  right, on felt under the pointer, selected raised off the panel with a
  bead of the accent's clay at its left.
- **Items** (`item`): a card's rows that take a click (a setting, a device,
  a folder) and segmented controls.
- **Switches and checks** (`switch`): a pill with its knob, a box or a
  disc, lit in the accent while on; the row they are on takes the click.
- **Tabs** (`tabs`): a segmented control on a felt track whose raised
  pill of the accent's felt slides to the tab shown; the tab under the
  pointer on raised felt; a tab can carry a count.
- **Track** (`track`): the seek bar's or a slider's groove of thread,
  filled with the accent's felt, a ball of pale clay for its thumb under
  the pointer or while held; a press is a grab.
- **Progress** (`progress`), **spectrum** (`spectrum`, a canvas both
  renderers draw), **cover** (`cover`, rounded, a soft shadow, a shade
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
- **Field** (`field`): a text input on the panel's ground, a 1-point
  edge, the accent's ring while it has the keys (the lyrics editor's
  word).

## Checking a screen

- `cargo run -p jodeldiplom --example look_sheet` draws every token and
  widget, in every state, on one sheet, as the window draws.
- `cargo run -p jodeldiplom --example shots` draws the screens as the
  window does, headless (`--theme NAME`: in that theme's dress), at 1280 × 800 at scale 1 and 1512 × 982 at scale
  2 (a laptop's), each with its model's text: nothing lost, and the new
  one at least as clean.
- `examples/view_cost.rs` keeps the view's cost a frame in view: it is
  built again on every tick at the display's refresh.
