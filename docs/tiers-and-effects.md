# Tiers, rungs, effects and sounds

How the karaoke game rewards singing, as built: the tier table, the rungs
of the multiplier, the effects library, the music clock they all move by,
the sounds the conductor plays, and the themes over all of it. A new tier is one row of a table; a
new effect is one module and one line; nothing matches on a tier by name.

## What it is for

The rewards build over a song. A phrase sung well is rated Good, Great,
Awesome, Amazing or Diva; words hit in a row climb a multiplier from ×2 to
×32, each rung named after a tier. The higher the singing, the more the
stage shows: rainbow bands, a glow round the lane, flames, marquee bulbs,
coins, the theme's flight (disco balls), the screen's edges on fire, a word slammed down ("DIVA!").
The sounds grow with it: more notes, longer, in the song's key and on its
beat. The lyrics may be covered a little, never much.

## The tier table: `player/src/tiers.rs`

`TIERS` is the only place a tier is defined: a `TierSpec` a row, Good
first, the top last. A tier is `Tier(u8)`, its place in the table
(`Tier::ALL`, `Tier::TOP`, `Tier::spec`, `Tier::name`, `Tier::bar`).

| Field | What it sets |
|---|---|
| `name` | the name shown (the badge, the verdict, the diploma) |
| `bar`, `pitch_bar` | the shine it takes, as a share of what the original singer reaches; a pitch share too, where the row asks for one |
| `earned` | it must be earned in a row: it counts only right after a phrase that counted at least the row below (`Tier::counted`) |
| `streak` | words hit in a row for its rung of the multiplier |
| `color`, `fill` | its colour (badge, progress mark, sticker) and how it fills the meter (a colour, or the rainbow) |
| `glow` | how strongly the singing glows while at it, 0 to 1 (the top's 1) |
| `bands`, `lane_light` | the rainbow's bands from the playhead, and how much it lights the lane |
| `fx` | the effects it lists ([below](#the-effects-library-playersrcguifx)) |
| `backdrop_glow`, `backdrop_beat` | how much the singer's glow lifts the backdrop's light, and how hard its scene moves with the beat |
| `mark` | the size of its phrases' marks on the song's progress |
| `sticker` | its sticker on the diploma (glints, a halo) |
| `prismatic` | it shines in the rainbow: its sticker's colour runs through it, its slammed word's face is it |
| `layers` | the layers of its sounds ([below](#the-sounds-playersrcsfx)) |
| `call` | the word the announcer calls a phrase reaching it out with, its name (its rung's is its multiplier's: `call::times`) |

A phrase reaching a row whose `fx.on_phrase` fires the jackpot's burst
hits the jackpot's sound too (`TierSpec::jackpot`). Where a row's moment
(`tiers::Landing`) lands is one rule (`tiers::lands`): a rung's on the
next beat, with its stinger; a phrase's on a bar's first beat with room
for `MOMENT_BEATS` before a sung line, with the jackpot. The slam, the
jackpot's sound and the announcer all land by it.

The rows today:

| Tier | Bar | Rung at | × | Effects held | On a phrase | On its rung | At its rung |
|---|---|---|---|---|---|---|---|
| Good | 0.60 | 8 words | ×2 | rainbow | step-up | | |
| Great | 0.72 | 20 | ×4 | rainbow, lane glow | step-up | | |
| Awesome | 0.80 | 40 | ×8 | rainbow, glow | step-up | coin fountain | coin flick, bulbs 0.6 |
| Amazing | 0.87 | 75 | ×16 | rainbow, glow, lyrics on fire 0.3 | step-up | coin fountain | coin flick, bulbs, flames |
| Diva | 0.94, pitch 0.92, earned | 120 | ×32 | rainbow, glow, angels, lyrics on fire 0.6 | step-up, jackpot, slam | coin fountain, coin rain, slam | coin flick, bulbs, flames, edge fire |

How a phrase gets its tier is the shine's (`player/src/core/shine`): its
coverage of the words times its quality, each measure a share of the
original singer's same phrase. The bars are shares of the phrase's par,
what the original's own everyday hearings reach there, so the original is
Diva on its own song and a good take reaches it a few phrases a song.
`examples/shine.rs` measures that on real songs and takes.

### Rungs

`core::singing::rung(streak)` is the last row whose `streak` the words in
a row reach (none below the first: ×1). The multiplier is ×2 at the
first rung and doubles a rung (`Tier::multiplier`). The moments say when
the streak goes up a rung and when it is lost from one
(`Cue::StreakUp(tier)`, `Cue::StreakLost(tier)`). The badge over the
playhead reads the rung's name and the streak: "Amazing 82 in a row ×16".

### Looks held between rows

The singing's glow eases from row to row. A look held while at a tier (the
backdrop's light, an effect's strength) is the straight line between the
rows' values at their glows, none below the first (`tiers::held`). At a
row's glow it is that row's value exactly.

### What reads the table

The meter's marks and fills, the rainbow's bands, the backdrop's light,
the badge, the diploma's stickers and tally, the sounds' layers. The
shaders get the table as generated constants (`const TIERS`, the marks,
the fills: `tiers::wgsl_array`, `gui::stage::shapes::glory`); no tier number is written
in WGSL.

`every_row_is_in_order` holds the rows to their order: each bar, streak,
glow, band count and backdrop light above the row before, each held look
no less, each row looking other than the one before, its rung adding
sound layers no row below adds, its chime's other. Adding a row is
adding a line to `TIERS` and seeing that test pass.

## The effects library: `player/src/gui/fx/`

An effect is a module with a `const SPEC: Spec`, and one line in the
`registry!` of `gui/fx/mod.rs`, which makes the `Fx` enum. The registry's
order is the order within a slot (the lane's glow before its flames keeps
the light's order). A tier's row lists effects as `Use { fx, strength,
mods }` in four lists (`fx::Effects`):

- `held`: while the singing is at the tier;
- `on_phrase`: fired once when a phrase reaches it;
- `on_rung`: fired once when the streak reaches its rung;
- `at_rung`: held while the streak is at its rung.

`fx::Board` eases every effect's strength frame by frame from those lists:
one clock for every held effect (the singing's glow), the rung's held
effects eased the same way, fired ones played out over the frames after
(`Playing`: the coin rain's bursts on the beats, the slam waiting for a
bar's first beat).

### How an effect draws

The stage asks the effects to draw at fixed points of its draw order (a
`Layer`, with its geometry as an `At`): under the tubes, round the arrow,
from the playhead, from the meter, round the lane, over the screen, from a
phrase's mark, as a screen pass, and over everything. An effect draws in
one or more ways:

- **stage shapes:** instances of its own kinds, drawn by a pipeline of
  its own (`stage::gpu::Group::Shapes`) with only its WGSL: the rainbow's
  bands, the lane's glow, the flames;
- **screen passes:** shapes over the finished frame, given the lyric band
  and the score, badge and meter to keep clear (`fx::Clear`): the edges
  on fire, the marquee bulbs;
- **lyric treatments:** a function of a letter's colour and coverage, a
  pipeline each (`stage::gpu::Group::Lyric`), on the shouts or the line
  sung: the rainbow, the lyrics on fire, frosted;
- **bursts:** a record for the particles' pass, worked out in its vertex
  shader: the step-up, the jackpot, the flight at the top (angels,
  ghosts, disco balls, beach balls, crows: figure by figure behind the stage, the window
  pass's `flights` step, or in front of it, `fx::flight::Flights`), the
  coins;
- **big words** over everything, lettered from the stage's atlas: the
  slam, shaking the screen.

| Effect | Module | Draws as |
|---|---|---|
| Rainbow | `rainbow.rs` | bands from the playhead, a swirl round the arrow, the rim of the word sung, the shouts in rainbow |
| StepUp | `step_up.rs` | a burst of stars and notes from the playhead each tier a phrase rises |
| Jackpot | `jackpot.rs` | coins and stars from the meter and the phrase's mark |
| Glow | `glow.rs` | a warm glow round the lane, pulsing on the beat (light) |
| Flames | `flames.rs` | flames along the lane's edges (light); they set the bulbs on fire |
| Flight | `flight.rs` | the theme's flight down the screen while at the top, figure by figure (an angel, a ball, with what it throws) behind the stage (under the lane, the bubbles and the lyrics, over the backdrop: the window pass's `flights` step) or in front of it (`flight::Flights`, the same for every theme: decided as the flight comes, kept for the figure's life, at most a third of the figures on the screen in front, round down); over the stage besides only its glitter, at most `flight::GLITTER_SPARKLES` small, faint, short-lived sparkles (the cap the `GLITTER_` constants), falling, light: angels or ghosts (`angels.rs`, light, any of them may be in front), or disco balls (`disco.rs`: three mirror balls on their wires and the spots they cast, their glints and thin rays thrown from their surface light; only the one hanging high over the top words may be in front), or butterflies (`butterflies.rs`: four fluttering across, solid wings over what is under them, a soft halo off their edges and their pollen light; only the first may be in front, the last in and the first gone, flying a high band over the top words), or beach balls (`beach.rs`: the balls over what is under them, the sun's light off their surface and the sparkles they kick up landing light; only the first may be in front, bouncing high, its floor over the top words, the others from the middle down), or crows (`crows.rs`: black, flapping and gliding across, a warm rim of the sun on them, its glow round them light; any of them may be in front) |
| EdgeFire | `edge_fire.rs` | the screen's edges on fire (a screen pass) |
| Bulbs | `bulbs.rs` | marquee bulbs round the lane, chasing on the beat (a screen pass), each the theme's shape: a bulb, a jack-o'-lantern (`jack.rs`), a Christmas light on its wire (`lights.rs`), a flower bud opening as it is lit (`buds.rs`), an amber paper lantern (`lanterns.rs`) |
| LyricFire | `lyric_fire.rs` | the line sung on fire (a lyric treatment) |
| LyricFrost | `lyric_frost.rs` | the line frosted (a lyric treatment; in Winter in the fire's place) |
| Fountain, Rain, Flick | `coins.rs` | coins from the playhead, down the whole screen, out of each word hit; in Winter glass ornaments and snowflakes (`ornaments.rs`), in Spring pastel eggs and blossoms (`eggs.rs`), in Summer seashells and starfish (`shells.rs`), in Fall acorns, chestnuts and golden leaves (`harvest.rs`) |
| Slam | `slam.rs` | the tier's name or the multiplier slammed down behind the playhead |
| Fog | `fog.rs` | fog creeping in at the screen's edges, eyes blinking in it (a screen pass; held by a theme, no row lists it) |

The kinds of shape are numbered in one scheme: an effect's kinds from
`FX_KINDS` (32), four each (`Fx::kind`). Each effect's WGSL names its
helpers after it (`<ident>_shape`, `lyric_<ident>`), so all of them share
the stage's shader; the fire every burning effect draws is one
(`fx::helpers::fire`). Every effect's look is four numbers
(`Spec::params`), sent to the shaders as one uniform (`looks`).

### Held to the maths, and to the frame budget

- Each effect's maths is in Rust too, its shader's reference
  (`Spec::reference`); `gui/shader_check.rs` runs the WGSL on a GPU and
  holds it to that.
- `the_registry_is_whole_and_its_names_unique` checks names, prefixes,
  kinds and pipelines.
- `player/tests/fx_digest.rs` runs a scripted Diva run and pins a digest
  of the stage's draw list, so a refactor can be shown to change nothing;
  a change on purpose takes the new digest from the test's output.
- `examples/frame_cost.rs` times each step of a frame on the GPU, per
  tier and rung; on the Mac a frame must stay under 4 ms and each step
  under 2.5 ms (`--budget 4 --step-budget 2.5`, `PERFORMANCE.md`).

## The music clock: `player/src/gui/fx/music.rs`

Everything that moves with the song moves by one clock, worked out once a
frame (`fx::Music`) through the one reader of the music,
`jodel_looks::drive`: the beat from the analysis's grid (`drive::beat`:
the phases, the pulses on each beat and each bar's first, the tempo, how
sure the grid is: where it is unsure the beat fades and the looks run on
their own clock), the lanes' levels against how loud they get
(`drive::Range`), the melody's pitch and a swell as a section starts. A
look moves by the same numbers: every driver of the looks'
catalogue (`jodel_looks::Driver`: the song's curves read at the time, the
singing's set live over them by `core::karaoke::live`), the frame's
`Signals`, which the backdrop reads once for the look and the effects.

A row can move an effect with the music through `Mod { param, by, amount
}`: `param` is its strength or one of its look's numbers, `by` a driver,
as a synth routes a modulation (no row uses one today: the effects that
move with the beat, the glow, the bulbs, the fire, do it in their own
maths). The same signals go to the stage's pipelines as a small uniform,
so a shader can use the beat at no cost. The backdrop's pulse (`gui::backdrop::pulse`) reads the same clock.

Where something lands on the beat is one rule, the grid's
(`jodel_rhythm::grid::Grid::land`): a look fired with a sound lands with
it.

## The sounds: `player/src/sfx/`

Every sound is played live by our own synthesizer (`jodel-synth`) on the
desk's effects input, on its own strip (the Effects strip). The conductor
(`sfx::conductor`) plans them on the UI thread, where the game's moments
are read, as timed notes on the song's stream frames; the mixer thread
puts them on the synth's frames as it mixes, so each lands inside the
period it falls in.

### What plays, and when

- **At once:** a word's pop on the pitch ladder, its coin's clink at the
  rungs that have one, the rescue shot's zap, the wind-down of a streak
  lost.
- **On the next beat**, a pickup at once: a rung's stinger, a phrase's
  chime, the diploma's points and its best streak's rung.
- **On a downbeat with room before the next sung line:** the top rung's
  payout, the top tier's jackpot.
- **Held:** a riser into a high rung, a shimmer pad while the streak is
  high, glitter after each word at the top. A streak lost lets them go.
- **The diploma's own:** its paper, pen, stamps and tunes, each on fixed
  notes and the same every time (`sfx/conductor/sheet.rs`), timed inside
  to what the stage draws.

### In the song's key

The key is the analysis's, shifted as the song is heard, as a pentatonic
(`sfx/conductor/key.rs`): no half step to clash with the song's chords.
Each word hit in a row pops a step higher, and the word that reaches a
rung lands on the tonic an octave over where the climb began
(`sfx/conductor/ladder.rs`; Peggle's rising peg hits, US patent
8,128,476). With no key known, the pitched layers stay out and what rings
sits on fixed notes high over the song.

### What a row adds

A row's `layers` (`sfx/conductor/layers.rs`) say what its sounds add over
the base ones:

- the streak's its rung adds (`Streak`, `Layers::adds`; a rung plays its
  own and every rung's below, `at_rung`): a glint over each pop, the
  stinger's octave and bell, the register's ka-ching, a coin's clink after
  each word, the reels running down when it is lost, a brass chord, a
  riser, the shimmer pad, glitter, the payout, the multiplier called;
- a phrase's chime reaching it (`Chime`): plucks up the chord, a short
  brass hit or a "ta-daa", a choir.

How big a sound is beyond its layers follows from its row's share of the
way to the top: more notes and longer, never only louder. So a new row
sounds right with no new code.

### Made of atoms

Every sound is notes of atoms (`sfx/conductor/palette.rs`): the pop, its
body and glint, three coins, the zap, ticks and pips, a pluck, bells,
brass, a choir's "aah", pads, glitter, a riser, the register's clack and
ching, the slam's drums, and the diploma's paper, pen and stamps. An atom
is one synth patch. Their levels set them against each other; the synth's
bus (compressor, then a limiter at -1 dBFS) lifts them together and keeps
a pile of them from clipping. The bus follows each song's loudness as the
karaoke plays it (`sfx/conductor/calibration.rs`), so the sounds sit the
same over a loud song and a quiet one; the Effects strip's fader is the
user's on top.

### The craft behind it

The choices come from how reward sounds are made in games and slot
machines, without the deceit:

- the size of a sound follows the size of what it celebrates, and only
  real achievements get one;
- a scale in the song's key climbs with the streak, and a rung resolves
  on the tonic;
- sounds are stacked in time (a transient, the body, sparkle after it),
  not only in loudness;
- the big ones are quantised to the beat, with a pickup at once so the
  feedback stays instant;
- a riser leads into a rung that is one word away;
- the small sounds stay soft and varied (round-robin, a little different
  each time, fewer when they come thick), so the rare ones have room;
- the diploma's count-up is short and quickening, and ends on a full
  chord: the peak and the end are what is remembered.

## Themes: `player/src/theme.rs`

A theme is one data file under `player/src/theme/`: how the tiers, their
effects and their sounds look and sound, and how the picture is graded.
What it overrides (a tier's colour, the count-in's accent, an atom's
patch) it may leave out, and that is as the tier's row or the palette has
it; how it dresses the effects it always says. Everything that has a
colour, a dress or a patch a theme may change reads it through the theme
in force; the setting `karaoke_theme` in the settings file picks it
(`"classic"`, the default, `"halloween"`, `"winter"`, `"spring"`, `"summer"` or `"fall"`; a name a theme had before,
in its `formerly`, reads as it: `"spooky"` is Halloween), chosen in the
window from the settings' list (and compared on the Synth tab from its
header's).

| Field of `Theme` | What it says | Read through |
|---|---|---|
| `colors` | the tiers' colours, one a tier, Good first (their badge, verdict, marks, stickers, the slam) | `Theme::color` |
| `accent` | the count-in's accent | `Theme::accent` |
| `fire` | the fire's colours (`Ramp`: the screen's edges, the lane's flames, the line sung) | the shaders' `theme.fire` |
| `bulbs`, `bulb` | the marquee's bulbs' colours (`Palette`) and what a bulb is (`BulbShape`: a bulb, a jack-o'-lantern, a Christmas light, a flower bud, a neon ring) | the shaders' `theme.bulbs`, `theme.bulb` |
| `coins` | the coins (`Coins`): the colours they come in (none: gold) and their dress (`particles::Dress`: what each coin is drawn as, moving as coins do) | `fx::coins::dressed` |
| `flight` | what comes down at the top (`Flight`: angels, ghosts, disco balls, butterflies, beach balls, crows; how it is drawn its row of `fx::flight::ROWS`: its burst's kind, its body, its glow, its figures; only how it looks: where its figures are drawn is `fx::flight::Flights`'s for every theme) | `fx::flight` |
| `sounds` | the synth's patch for one of the sounds' atoms | `Theme::patch` |
| `always` | effects held throughout, whatever the singing (screen passes only) | `Theme::holds` |
| `shader` | its own shader over the backdrop, drawn into it before its look (in the mode, not on the Shader tab; none: none) | `gui::backdrop::theme_shader` |
| `grade` | the backdrop's grade (`Grade`: the tint its colours take once desaturated, and how much) | the backdrop's shader |
| `instead` | effects it draws in place of others (each as strong as the one it replaces would be, that one not drawn) | `fx::Board`, `Theme::puts_in` |
| `diploma` | how the diploma is dressed (`Diploma`: the seal's wax, the border's inks, `Trim`: what trims the sheet) | `gui::stage::result`, its `trim` hooks |

The shaders read a theme's dress from one uniform (`Theme::uniform`, its
WGSL `struct Theme` generated by `theme::wgsl`), apart from the effects'
looks (`Spec::params`, which the music moves): no mod of a look changes a
theme.

- **Classic** (`theme::CLASSIC`, `theme/classic.rs`) is the game as made,
  a karaoke night: every colour and patch the tiers' rows' and the
  palette's (a bright pop, gold coins, a bell, the cash register, a
  gospel choir's "ahh", a sad trombone's "waaah", a game show's MC
  announcing). Three disco balls come down at the top, one at most in
  front of the top words (the one hanging high), the others behind the
  lane (`fx::disco`: let down on their wires, spinning, each a sphere of
  square mirrors with dark seams, spots of light cast across the screen;
  its glints and nine thin rays of coloured light, each from a facet
  on its surface out the way it faces, of its own length and brightness,
  turning with it and flashing as the facets pass, added as light), and
  its shader over the backdrop is stage spotlights
  (`gui::backdrop::spotlights`): four lamps above the top edge sweeping
  their beams slowly to and fro, each a widening cone fading with its
  length, a faint haze drifting in them, brighter on the beat.
- **Halloween** (`theme/halloween.rs`) is the game's Halloween. The tiers are slime
  green, pumpkin, witch's purple, a ghostly mint and moonlight, and the
  count-in is pumpkin. The fire burns green (the screen's edges, the
  lane's flames, the line sung). The marquee's bulbs are jack-o'-lanterns,
  their candles lit as the chase runs; the coins are candy, the flight
  ghosts. The backdrop is graded cold, moonlit,
  and the fog (`fx::Fog`) creeps in at the edges with eyes blinking in it.
  The pops bubble like a cauldron over a skeleton's xylophone, the clinks
  are sweets in a jar, the chimes toll as bells, the choir sings a
  ghost's "ooh", and a streak lost wails down like a theremin.
- **Winter** (`theme/winter.rs`) is the game's Christmas. The tiers are
  ice, pine, holly red, gold and snow white, the count-in holly red. Its
  shader over the backdrop is snow (`gui::backdrop::snow`): three layers
  of flakes falling and drifting at their own paces, each flake swaying
  in its cell, the near ones big and soft, a little brighter on the
  beat; and frost creeping in from the corners as the song goes, its edge
  ragged, crystals in it. The grade is cool, a little desaturated. The
  fire burns cold, deep violet through aurora green to ice blue and white
  (the screen's edges, the lane's flames), and the line sung frosts where
  it would burn (`instead`: `LyricFrost` for `LyricFire`). The marquee is
  a string of Christmas lights (`fx::lights`: glass drops on green caps,
  red, green, blue, amber and magenta in turn, glowing in their colours,
  their wire between them). The coins are glass ornaments in silver and
  red with snowflakes among them (`fx::ornaments`: a dress over the
  coins' motions), the flight angels. The diploma's seal
  is red wax, its border holly green and red, snow lying along its top,
  holly at its top corners and on the seal. The pops tick and jingle like
  sleigh bells, the clinks are glass ornaments, the chimes a celesta, the
  register a ring of sleigh bells shaken, the choir carolers' "ahh", a
  streak lost the wind howling, and the announcer a jolly deep voice.
- **Spring** (`theme/spring.rs`) is the game's spring. The tiers are
  mint, lilac, peach, sky and buttercup, the count-in blossom pink. Its
  shader over the backdrop is petals (`gui::backdrop::petals`): blossom
  petals drifting on a breeze in three layers, turning and tumbling (a
  notch at each tip, deeper at the root), pollen motes floating in two
  more, brighter on the beat; the highlights bloom (a petal turned to the
  light glows round itself, each mote has a halo, a soft morning glow lies
  in the top left corner), all over a light pastel lift (a tenth of the
  picture covered in pale pink, its shadows lifted) and a light pink
  grade. The fire runs from fresh green to gold. The marquee's bulbs are
  flower buds (`fx::buds`: closed in their sepals unlit, opening into
  five-petalled flowers as the chase lights them, two leaves under each,
  glowing softly). The coins are pastel eggs and blossoms (`fx::eggs`: a
  dress over the coins' motions, painted eggs tumbling in the spray's
  pastel, blossoms turning). The flight is butterflies
  (`fx::butterflies`: four fluttering in from a side at their own
  moments and wandering across in long swoops, their wings beating a few
  times a second, the quad as wide as the wings are open, pollen falling
  off them). The diploma's border is leaf green and blossom pink, a
  wreath of flowers comes down round the seal and quarter wreaths grow
  into the sheet's corners as it unrolls (`Trim::Flowers`). A word's pop
  is a little bird's chirp and its answer, the clinks wind chimes, the
  chimes a harp's notes rolled in, the register a bicycle bell's
  "brring", the choir children singing "la", a streak lost a balloon
  flying off deflating, and the announcer bright and chirpy.
- **Summer** (`theme/summer.rs`) is a beach party. The tiers are coral,
  turquoise, sun-yellow, lime and hot pink, the count-in turquoise. Its
  shader over the backdrop (`gui::backdrop::summer`) washes the picture
  teal above and in the corners and orange near the sun and low down (the
  "Miami" grade, with a warm `Grade` over the story's scenes), flares the
  sun in the top right corner (its disc, a near and a far halo, two sets
  of rays turning slowly, three ghosts of the lens on the line through the
  middle, brighter on the beat) and shimmers the heat along the bottom
  (bands of value noise bent by a wave, rising, lighter and darker in
  turn). The fire burns from a sunset's orange into hot pink. The marquee
  is neon (`fx::neon`: rings of tube, pink and teal in turn, white-hot
  along the tube when lit, the glow going out from the tube; its row hook
  a thin tube between them, each stretch its nearest ring's colour, lit
  as the bulbs by it are, so the chase runs along it). The coins are
  seashells and starfish (`fx::shells`: a dress over the coins' motions,
  half scallops in the coins' colours, half starfish in coral, tumbling).
  The flight is beach balls (`fx::beach`: dropped in from above, bouncing
  along to their floors, each bounce lower, then rolling, squashing as
  they land, their stripes turning as they spin; the sun's light off them
  from their surface and the sparkles they kick up landing, light; one at
  most in front, bouncing high over the top words, the others behind
  from the middle down). The diploma's trim (`Trim::Sun`, the trims'
  `sun`) has palm leaves growing in over the sheet's corners and a sun in
  sunglasses stamped on the seal in the medal's colours, all plain discs,
  pills and segments. The pops are a ukulele plucked, the clinks
  shells and a marimba, the chimes and stingers a steel pan, the register
  ice cubes dropped into a glass, the soda fizzing and a steel pan
  rolled, the choir a doo-wop "ooh", a streak lost a steel pan sliding
  down, and the announcer a laid-back beach radio's host.
- **Fall** (`theme/fall.rs`) is autumn. The tiers are rust, mustard,
  burgundy, olive and copper, the count-in amber. Its shader over the
  backdrop is leaves (`gui::backdrop::leaves`): three layers of them
  drifting down, turning and flipping as they fall (their backs paler),
  swaying in a light wind, the far ones small and hazy, the near ones
  large and soft; a low sun's warm haze in the lower right lights them
  through, a little brighter on the beat. The grade is warm and faded.
  The fire burns crimson to deep amber. The marquee's bulbs are amber
  paper lanterns under bronze caps (`fx::lanterns`, a line of the
  bulbs' shapes), the coins the harvest, acorns, chestnuts and golden
  leaves tumbling, a third each (`fx::harvest`, a dress), the flight
  crows (`fx::crows`: four a flight crossing all one way, each flapping
  a while and gliding on its wings held up, any of them in front by the
  shared rule). The diploma's border is copper, a wreath of autumn leaves
  round a medal's seal (the trim `Leaves`; the wax the medal's metal). The pops
  are a wooden knock and a crunch of leaves, the clinks acorns dropping
  on wood, the chimes a kalimba, the register a handbell, the choir a
  warm hummed chord, a streak lost a branch creaking, and the announcer a
  warm radio DJ.

A theme that needs a dress an effect cannot wear yet adds it to `Theme`
as a typed field (and to its uniform where the shaders read it), every
theme saying its own.

A theme's shader over the backdrop (`theme_shader::Shader`) is its WGSL
(`fn theme_shade(px, size, time, m: Music) -> vec4<f32>`, premultiplied,
light alone cover 0, its helpers named after it; given `Music` and the
looks' helpers, `lk_vnoise` among them) and the same maths on the processor, held to
each other on the GPU at its samples (`every_theme_s_shader_is_its_reference`).
It is drawn in the backdrop's own pass, over the ground or the story's
scene, one triangle at the backdrop's share of the window, its own
pipeline made the first time it draws: a whole picture, not a screen
pass (those draw only strips over the finished frame). With one, the
backdrop is drawn again every frame the song moves.

### Adding a theme

1. A `static` `Theme` in a module of its own under `player/src/theme/`,
   with its name, its dress, and the overrides it makes, the rest
   `..Theme::PLAIN`.
2. Its place in `theme::THEMES`. The setting reads it by its name (and
   by the names in its `formerly`, once it is renamed).
3. `every_theme_overrides_what_there_is_once` checks that each atom is
   overridden once and that what it holds throughout is a screen pass. A
   test of its own (as `halloween_is_its_own`) says what makes it other than
   classic. A shader over the backdrop is a module under
   `gui/backdrop/` (as `spotlights.rs`) with its samples.
4. Look at it with `examples/frame_cost.rs --theme NAME` (it must stay
   within the frame budget) and hear it with `examples/conductor.rs
   OUT_DIR --theme NAME`.

### Where a theme plugs in

Each place a theme may dress is a table or a hook of its own, so a new
theme adds lines and modules, never edits another theme's:

- **`Theme::PLAIN`** is the game as made, every field said once. A theme
  is `Theme { name, title, about, ...what it changes, ..Theme::PLAIN }`;
  a new field of `Theme` is given in `PLAIN` and by the themes that change
  it, nowhere else.
- **Coin dresses** (`gui::particles::DRESSES`, `particles/dresses.rs`):
  how coins move is their burst's `Kind`, what each coin is drawn as its
  spray's dress (`Spray::dress`, in the burst's whole-number lane `x`;
  lanes `y`, `z` and `w` are free). A `Dress` is a name and its looks
  (`Worn`: a name, its share of the coins, its colour if it has its own,
  else the coin's, its reach, its drawing's function and WGSL); a coin
  (`Look::Gold`, `Look::Coin`) is drawn as one of them
  (`Look::Dressed`, codes after the lines of `LOOKS`), picked by the
  quad's random number, everything else as it moved. The shader's
  `dress_of`, `reach_of` and `draw_of` lines for them are generated from
  the table; the check holds every dress to its processor's maths over a
  fountain and a jackpot. A theme's coins are `Coins { colors, dress }`
  (`fx::coins::dressed`), the dress one of the table
  (`every_theme_s_coins_are_a_dress_of_the_table`). New coins: a module
  with its `Dress` and its drawings (as `fx/ornaments.rs`) and its line
  in `DRESSES`, nothing else.
- **Bulb shapes** (`gui::fx::bulbs::SHAPES`, each the line of its code):
  a `BulbShape` is a line, its code what the theme's uniform says
  (`bulb.x`); each line has its WGSL, its call (`one`, given a `BulbAt`:
  the pixel from the bulb's middle, its radius, how lit, its number; and
  the theme's palette) and the same on the processor, and an optional
  `RowHook` drawn along the row under the bulbs (Winter's wire), given a
  `RowAt` (how far from the row's line, where along it in bulbs, how lit
  the nearest bulbs are, their radius). The shader picks the theme's
  shape with one branch on the uniform, so only that shape's code runs.
  New bulbs: a module (as `fx/jack.rs`, `fx/lights.rs`, `fx/lanterns.rs`), a variant and a
  line; the palette's colours are the shape's to use (`socketed` draws
  the round socket a bulb sits in).
- **Diploma trims** (`gui::stage::result::trim`): a `Trim` variant and a
  module; its `sheet` hook draws over the sheet and everything on it
  (after it all), its `on_seal` hook over the seal's wax as it comes down
  (given where the seal is, how large now and how much of it shows).
  Trims only draw over: there is no hook under the sheet (none needed
  yet). The seal's wax and the border's inks are `Diploma` fields, not
  hooks.
- **Flights** (`gui::fx::flight::ROWS`): what comes down at the top is a
  `Flight` variant and its row (its burst's `Kind`, a body's kind if it
  has more quads than a burst, its glow, its figures), its bursts' lines
  in `particles::MOTIONS` (each with `figure_of`: which figure a quad is
  of) and its looks' in `particles::LOOKS` (a `Look` each, drawn in the
  particles' one pipeline). Where its figures are drawn (behind the
  stage or in front, at most a third in front) is `fx::flight::Flights`'s
  for every flight: a row says only which figures may be in front, and
  one that may should stay high (as the disco ball and the first
  butterfly do), off the lane's middle and the lyrics. New flights: a
  module (as `fx/butterflies.rs`, `fx/crows.rs`), a variant, a `Kind`, its `Look`s and
  the lines.
- **A theme's shader** over the backdrop (`Theme::shader`, above) and the
  effects it draws in another's place (`Theme::instead`) are fields.
