# Karaoke, themes and certificate in felt and clay

Status: approved by the owner (2026-12-04): "let's implement it like
this, with these theme palettes". Built in stages, all four done: stage 1
(the dough core, see "Stage 1 as built"), stage 2 (the certificate, see
"Stage 2 as built"), stage 3 (the Karaoke screen, see "Stage 3 as
built") and stage 4 (the themes' sprites, see "Stage 4 as built").

The decisions come from ten rounds of mockups, all in the mockups folder outside the repository (`mockups/` below)
(README.md there lists each round). The mockup code is on the unmerged
branch `felt-mockups` (`player/examples/felt_mockups.rs`), as a reference
for looks and maths only, never to be copied in as is.

## What was decided

- **Karaoke screen, direction A.** A felt lane with pitch grooves, its
  felt stitched (opaque at first; see-through since 2026-12-05, below). Words are clay pieces, the lyrics plain on
  a soft felt pill. The mockups: `after/karaoke-a.png` and
  `fix/karaoke-dough-yellow.png`.
- **See-through lane (2026-12-05, the owner).** The lane's felt is very
  see-through, like the lyrics' pill or lighter, so the story's generated
  scenes show through it; its stitches, grooves, the playhead's peg and
  the words stay opaque. This overrides direction A's opaque lane.
- **Count-in on top (2026-12-05, the owner).** The 3-2-1 count-in (and
  the cue after a break) is drawn last, over the lane and everything, at
  the start and on resuming after a pause.
- **HUD.** The multiplier sits on a clay disc, its rung on a felt patch.
  The meter is clay pressed into a felt groove, with clay LEDs for the
  tier marks. The score sits on a felt patch. Progress is phrases as clay
  pressed into a felt ribbon, and the time left is ringed by draining
  LEDs.
- **Lettering.** No stitched or embroidered text anywhere. The big words
  ("Awesome!", "Diva!", "Jodeldiplom", "New best!", "Zzz...") are plain
  bold text in a clay colour with a soft shadow (lettering B,
  `after-v2/lettering.png`).
- **Felt keeps its stitches** (panel edges, the lane, the HUD patches,
  the certificate's border and rules).
- **Words over several notes** are ONE continuous clay string, bent
  along their notes and pressed flat. Even width, rounded ends, the label
  on its flat part (`after-v2/snakes-closeup.png`). A one-note word is
  the existing clay piece.
- **The dough system**, one generic system for every word:
  - Each word has a background dough (unsung) and a pushed dough (sung).
    The singing pushes the new dough in from the word's start. It is
    always full colour. It displaces the old dough, mass conserving.
  - **Mixing happens only in a band at the front**, where they meet,
    by kneading: a stretch and fold, at most about 2 folds, bands broad
    and uneven. Behind the front the new dough has taken over, except
    for streaks of old and mixed dough that the folds trapped. Ahead of
    it is pure old dough. There is no gradient along a finished word.
  - The flow exists only in a short yield zone at the front (viscoplastic:
    no momentum, no vortices, nothing moving behind the front).
  - Colours mix subtractively, in absorbance, written by us (never
    Mixbox, which is CC-BY-NC): blue into yellow gives green at the
    front.
  - The string swells a little where pushed (about 6–12 %) and keeps
    part of it, so finished words are subtly lumpy. Folds make a faint
    crease. There are no seams anywhere.
  - **The leftover streaks follow the singing:** a well-sung word ends
    close to the new colour, a shaky one keeps broader old bands.
  - The reference look is S1, round 7: `fix/fix-S1-closeup.mp4`,
    `fix/fix-S1.mp4`.
- **Mix-ins, independent per theme:**
  - **Sparkles:** fine, dense, silvery specks tinted about 12 % toward
    the dough. They are kneaded in with the new dough and frozen behind
    the front. About 20 % twinkle, with a gentle beat pulse. Density by
    tier: none at Good, light at Great, dense at Diva.
  - **Confetti:** small crisp square chips, matte, some seen faintly
    through a thin layer of dough. The amount follows the streak.
    Colours come from the pair's chip set (4–5 colours by the chip rule
    in `dough-pairs.md`).
- **The tier** is no longer shown by the pushed colour. It shows through
  the glow, the sparkle density and the confetti amount.
- **Label ink follows the dough under it, per pixel:** light on dark
  dough, dark on light, fading across the push front, so a letter can be
  half and half. A faint outline in the opposite ink where neither reads
  at 3:1.
- **Colour pairs.** Each song gets one background-to-pushed pair from
  its theme's list:
  - the pair nearest its cover or story colours (dominant colours in
    OKLab, matched to the background dough);
  - else stable, from the song's id.

  Changing the pair at section boundaries is a later option.
- **Theme palettes** are as in `theme-pairs.md` (round 10: the felt per
  theme, each theme's pairs with their hex values and chip sets). Classic
  and Summer are as liked, Winter with its festive pairs, Spring with
  fresh green, Halloween bold, Fall harvest. The internal base
  (`Theme::PLAIN`) falls back to Classic's pairs. Unsung words in the
  default look are classic yellow.
- **Each theme has its own felt colour** (ground, panel, raised: see
  `theme-felts.png` and `theme-pairs.md`): Classic burgundy, Halloween
  purple, Winter blue-grey, Spring sage, Summer teal, Fall brown.
- **Themes' sprites** are in felt and clay as in round 1
  (`after/theme-*.png`). Light (fire, sun, moon, bursts) stays soft glow
  that follows the music.
- **The certificate** is on cream felt (`after-v2/certificate-a-plain-text.png`):
  - lettering B;
  - phrase stickers as sewn-on clay buttons (since 2026-12-05 real
    sewing buttons, below);
  - the seal a clay medal on felt ribbons (since 2026-12-05 a wax seal,
    below);
  - stitched rules and signature;
  - Next a clay button.

  It is titled "Jodeldiplom", with the rest in English, no name, and
  shown even at 0.

## Stages

Each stage is reviewed until approved, then the full gate runs, then it
is signed and landed. The GPU must hold on the Mac too (see the Metal
kernel rules: no vec4 lane writes, held exp/tanh); render tests run on
wgpu.

1. **Dough core** (parallel with stage 2):
   - the bendable clay path piece in the clay shader;
   - the per-word dye texture stirred in a GPU compute pass (push, yield
     zone, folds, absorbance mix, swell, leftovers by singing quality);
   - the sparkle and confetti layers;
   - adaptive label ink;
   - the theme data: felt colours, the pair lists with chip sets, the
     mix-in switches, inherited through `base`;
   - pair choice per song.
2. **Certificate** in felt and clay (parallel with stage 1).
3. **Karaoke screen** in felt and clay, on stage 1: the lane, the words
   (one-note clay and multi-note strings with the dough), the HUD, the
   lettering, the lyrics pill, the theme's felt.
4. **Themes' sprites** in felt and clay, after stage 3.

## Stage 1 as built

- **The path piece** (`gui/stage/shapes/dough.rs`, `dough.wgsl`): a
  stage kind of its own (`Shape::Dough`, its own pipeline
  `Group::Dough`, so the light's slopes are taken in uniform control flow
  as the menus' plates take them). Its middle line is the word's
  `Snake` (each note's pitch, eased S's between), put into the path
  buffer with its arc length (`Snake::put`); `tube_near` returns the arc
  length too. The nearest point is refined from the polyline onto a
  smooth cubic through its points (`dough_near`): the polyline's distance
  creases inside every bend, a facet of light at each point (the seam
  test catches it). A pixel's place along the word is its share of the
  line as drawn now, laid on the strip at the length the strip was
  stirred at (a word drawn at another size keeps its dough); its round
  ends lie on the strip too, which reaches `CAP` past each end of the line
  (further than the string at its most swollen), so every pixel's place is
  measured from the word's start, round ends and all, and nothing ahead of
  the push's front reads dough pushed behind it; `t` is the offset across
  the line (across the end's axis on a round end) over the swollen half
  width.
  The clay is the menus' own (`clay_surface`, `cast_shade`,
  `surface_out` in `plate/surface.wgsl` and `plate/shape.wgsl`, shared
  with the plates; its shade dropped along the distance's slope), with a
  wobble along the length and the swell worked out in the shader from
  where the source is (all of the push near it, 40 % of it kept behind
  it, lumpy by the word's noise). A word's numbers are a record in a
  storage buffer (`DoughWord`, named fields, `StageFrame::doughs`); its
  instances name it.
- **The dye** (`gui/stage/gpu/knead.rs`, `knead.wgsl`; the model, as
  numbers, `dough::push`): each word a slot of 512 × 64 cells, the
  pushed dough's share in each, in three layers (two ping-ponged, one for
  the columns as the folds took them); 32 slots. **Chosen: a live
  re-stir, no keyframes.** A word's push is a fixed run of steps (by its
  length, 48 to 192); each frame runs the steps from where the slot is to
  where the singing is, with how well it is sung now (the caller passes
  the quality smoothed), so the leftovers follow the actual singing.
  What a frame does is planned on the processor (`Slots::plan`, unit
  tested: start, step on, length kept, rewind, eviction, crowding), then
  dispatched. A word gets a slot only once its singing has begun (an
  unsung word is drawn as the background dough), the least recently
  drawn giving its slot up; past every slot a word is drawn unsung and
  the trace says so. A word keeps the length it was first given, and is
  started over (run at once to where it is sung: a bake) only for another
  seed, a seek (`Stir::seek`) or a step back of more than three steps (a
  seek back mid-line bakes each sung word showing in one frame, a spike
  accepted). Frame by frame and at once end in the same strip (tested).
  Each step: a fold easing in (a smooth displacement from the column as
  the fold took it, the first fold always, the second as shakily as it
  is sung: at most two), else inside the yield zone the push (a source of
  new dough between the walls with its images, plus a drag along the
  string that is the curl of the yield times a profile, a stream
  function, felt only in a lobe round the source with a wavering edge;
  followed back in three midpoint steps) and the kneading (inside the
  zone, and a little past its edge ahead, where the pushed dough meets
  the old); then the new dough pressed in whole along the source's way
  over the step. The folds start past the push's and the kneading's
  reach, so every column a fold takes is taken as the zone left it (no
  seam between columns taken a step apart). Colours are mixed in
  absorbance in the shader (`dough_mix`, the processor's
  `dough::colour::mix`), never Mixbox. A faint crease follows the dye's
  slope.
- **The mix-ins**: sparkles and confetti are bits carried in the dough,
  as many as the word is long (139 and 9.3 a half width, at most 4096 and
  512), each coming in at the source as it passes the bit's place, then
  moved by the same push and folds and frozen with it, in the same
  compute dispatch as the cells. After a frame's steps each word's bits
  are put into a grid of square cells over its strip (24 across, as many
  along as its length takes, up to 1024; a bit a cell, packed with its
  own number and its place in the cell, a chip above a sparkle), kept in
  the dye buffer after the strips, so the stage reads three storage
  buffers a stage (WebGPU's least limit is four; a test holds it). The
  clay shader reads the grid round each pixel. Whether a bit shows, and
  how (its turn, its size, its chip's colour, under the dough or not,
  its twinkle), is by its own number, never by the cell it is in, so a
  bit moving across cells keeps its look: a sparkle by the theme's
  density at the tier, a chip by the confetti's amount at the streak.
  Sparkles: silvery, tinted 12 % toward the dough, 20 % twinkling with
  the beat's pulse. Chips: crisp matte squares in the pair's chip
  colours, a third seen faintly under the dough, the others standing a
  little proud. (Placing the bits by where their dough came in, without
  particles, was tried first: the folds' laminations tear that map, and
  the specks came out as scratches.)
- **The label ink** (`Shape::DoughInk`, `Group::DoughInk`): a label is a
  glyph an instance, each over its own stretch of the word (its arc range
  from the processor). Its vertex stage averages the dough over that
  stretch and the band across the label sits in (32 reads, once a
  glyph); the glyph is inked as a whole, dark (#2A253A) on light dough
  and light (#FBF7EE) on dark, crossing over smoothly round the split
  where both inks read as well (`dough::colour::ink_split`, eased over
  20 % of it either way: `ink_weight`, the shader's twin): as the front
  sweeps under a glyph its mean moves and its ink crosses over, about a
  glyph's width over the front's speed. A soft halo in the other ink
  (grown about a point and a half and 0.65 strong; solid and grown to
  2.25 points wherever the cross-over greys the ink; dark round an ink
  lighter than the split, light round a darker one: `HALO`, `HALO_GROW`) is always there, so a glyph mid-way still
  reads. A thin streak under a stroke no longer splits a letter.
  `Stage::dough_words` lays out words: every string first, then every
  label's glyphs on its word's flattest stretch.
- **Theme data**: each theme's felt is its `Ui`'s ground, panel and
  raised colours (and a thread darker than its ground: `Ui::felt`, a
  `theme::Felt`). `Theme::PLAIN` (so Classic) is the burgundy felt; it is
  the app's felt, so all of Classic's chrome turns burgundy (the menus,
  the worn look, the lanes' default pen, the stage's own felt pieces,
  whose frame digests moved with it). Winter's and Spring's inks are a
  little whiter (`Ui::whiter_ink`) to keep the menus' contrast on their
  felts. Pairs, chips and mix-ins are data (`player/themes/<t>/dough.toml`,
  read by `themes::dough` through the layers: the pairs whole from the
  first layer listing any that read, each mix-in key from the first
  layer where it reads, the user's file first, the built-in Plain's
  last). Plain's built-in file is the only place the defaults are
  written (it says every key: tested); a value out of its range, or a
  pair without a chip that reads, is noted and passed over, never
  clamped. Classic has no file of its own. Every theme kneads both
  mix-ins in; Winter's sparkles are denser at the lower tiers.
- **Pair choice**: `dough::Look::pair_for(picture, id)` (and
  `dough::choose` under it): the picture's main colours (the player's own
  palette, k-means at 64 × 64), greys and slivers passed over, the pair
  whose background dough is nearest one in OKLab (a larger share
  counting as nearer); no colour to go by, one fixed by the song's id
  (FNV-1a).
- **Cost** (RTX 5080, Vulkan): a word's whole push at once about 0.35 ms
  of GPU time; while three words are sung, 0.002 ms a frame. On the M4
  Max (Metal, 2026-12-08): 0.81 ms a push, 0.020 ms a frame; the test's
  bound for a push is 1 ms. Memory: a slot is 384 KiB of strip, 72 KiB of bits
  and 96 KiB of grid (552 KiB); 32 slots 17.25 MiB.
- **To see it**: `cargo run -p jodeldiplom --example dough_words -- OUT`
  (every theme; `--sing` for a word sung frame by frame, `--scale 2`).
  Tests: `player/tests/dough.rs` (the dye's rules on the GPU, the
  goldens, the seam, each glyph reading at 3:1, the cost), with the unit
  tests of `dough::`, `themes::dough`, the kneading's plan and the
  stage's records and limits.
## Stage 2 as built

The certificate (`player/src/gui/stage/result/`) is drawn with the
menus' felt and clay on the stage (`shapes::made`), each piece's hand
fixed by a role of its own (`made::role::SHEET` … `LINE`):

- **Sheet:** one piece of cream felt (`sheet::CREAM`, #F1E2C2, warmed
  5 % by the tint as the paper was; the same in every theme, held by a
  test), floating, stitched round its edge by the felt shader. It unrolls
  as before: the felt grows down from the top with a raised felt roll
  across its front. Once still it is baked as the paper was
  (`stage/gpu/bake.rs`, now keyed on the felt whose hand is
  `role::SHEET`) and read back pixel for pixel.
- **Running stitches** (`result/sewn.rs`) for everything sewn on it:
  the inner border, the five rules, the medal's place while it waits,
  and the signature. A stitch is a short line of thread with a soft
  shade under it, laid along a path by arc length, its width and edge the
  felt shader's own thread (`plate::THREAD_HALF`, `THREAD_SOFT`). Round a
  closed path (the border, the ring) the stitches are fitted to a whole
  number, so there is no seam; the border is laid round the whole sheet
  and shows only above the unrolling front, so no stitch moves. The signature is
  stitched along the core's own stroke (`signature_point`), so the pen's
  sound still follows it and what is sewn stays put while it is written.
- **Threads:** the edge and the rules take the first thread, the inner
  border the second. They are the theme's `diploma.border` where it has
  one (Winter, Spring, Fall), else its `ui.panel` and `ui.accent`.
- **Lettering B:** "Jodeldiplom" in a deep clay red (#9E4533) on the
  stage's soft shade (`Pen::SHADED`, Fredoka Bold). "New best!" and
  "Zzz…" are slapped on at a slant (−0.16 rad) in clay red and lilac.
  They keep the old stamp's timing, thump, bursts and confetti. The
  stamp's frame is gone.
- **Clay:**
  - two buttons in the theme's accent beside the heading;
  - a sewn-on button per phrase in its tier's colour, with a cross of
    the first thread at the sticker's old tilt (Diva's glowing,
    prismatic tiers still cycling, the glint now a brief light from
    within);
  - beads for the tally;
  - the medal in its metal (or the theme's wax) on two stitched felt
    ribbons in the tint's colours, with a felt band across it bearing
    its name;
  - without a medal, a button in the look's light, sewn on; at a score
    of 0 a plain sleepy button in the menus' muted clay (its "Zzz…"
    slanted beside it).
- **Next** was already a clay button. The line naming the next song now
  lies on a patch of the theme's ground felt.
- **Seal and sewing buttons** (owner, 2026-12-05). A song not sung from
  its start showed a big blue clay button with a sewn cross where the
  medal goes, which read as a close button. Now:
  - The big mark is a **wax seal** for every verdict: a blob of sealing
    wax pressed flat (a lumpy round with a few soft drips spread past
    its rim), the rim the stamp pushed out, the stamp's face sunk and in
    it, sunk further, a ring and an **edelweiss** (seven bracts, florets
    standing in its middle). One stamp for all verdicts, so the colour
    carries the meaning: gold, silver, bronze for the medals, red for a
    cheer, blue for a song not sung from its start, a dull grey-lilac
    where nothing was scored ("Zzz…" beside it). The wax is the verdict's in
    every theme (the theme `wax` override is gone, owner's decision
    2026-12-05: in Winter it made every medal the cheer's red); a theme
    keeps its ribbons and trim. It hangs on the two felt ribbons (a sleepy seal's
    dulled), turned a little as if pressed by hand. Its wax is a soft
    satin, a touch more sheen than the matte clay (the clay's satin
    finish, `Clay::satin`: the piece's material, not its outline). The medal's name band
    moved to the seal's foot, over the ribbons, so the stamp shows. The
    timing is unchanged: a medal is stamped down on its beat with its
    shake, dust, sparkles, coins, rays; the rest pop on. No thread or
    cross on any seal. The edelweiss was chosen over a "J" monogram: it
    reads as a seal at a glance, belongs to yodelling and needs no
    lettering.
  - The phrase stickers are **sewing buttons**: a raised rim, a dished
    middle, four holes (now and then two), the thread pulled through
    them crossed or as two stitches side by side, in two strands, dark
    thread on a light button and light on a dark one. Each button's
    turn, holes, stitch and thread are its own, so the row is not
    stamped out. Tier colours, Diva's glow, the counts and the legend
    are as before.
  - Both are shapes of the stage's bits (`shapes/bits.rs`): the button a
    general one (`Outline::Button`, two or four holes), the seal the
    certificate's stamped-wax mark (`Outline::Seal`). Each is an outline
    plus a relief pressed into the clay's height (one `BitRelief` a
    point: height, depth, bevel, darkening), held to a processor
    reference in `shader_check`.

Unchanged: every word (but "NEW BEST!", now "New best!" as decided),
number, beat, sound, animation and its timing;
the layout; the trims (Winter's holly, Spring's flowers, Summer's sun,
Fall's leaves) stayed as drawn until stage 4, which made them in felt and
clay.

**Where the theme's felt plugs in** once stage 1's felt colours exist:
`result/sheet.rs` `Inks::of` (the threads' fallback, now `ui.panel`)
and `Stage::next` in `result.rs` (the line's patch, now `ui.ground`).
The sheet itself stays cream in every theme, as decided.

The paper, stamp, signature, star and wax shaders are gone, with their
shapes, the paper group and their shader checks; the rays behind the
sheet have a group and a module of their own (`shapes/rays.rs`).

**Frame cost** (`frame_cost`, the diploma's reveal at 3024 × 1964 on
an RTX 5080, each frame the lesser of two runs, the stage step's median /
p99 / worst):

| | stage, ms | the sheet's kind alone, ms |
|---|---|---|
| main (paper, baked) | 0.203 / 0.239 / 0.343 | 0.270 (paper) |
| felt, drawn every frame | 0.341 / 0.373 / 0.449 | 0.413 (felt) |
| felt, baked (as built) | 0.206 / 0.325 / 0.337 | 0.282 (felt) |

Drawn every frame the felt sheet costs about 0.14 ms more on the 5080:
as much as the paper did, which cost the M4 Max 2.25 ms. So the bake
stays, keyed on the felt sheet; baked, the certificate costs what it did.
A Mac measurement is still to be taken.

## Stage 3 as built

The Karaoke screen (`player/src/gui/stage/`) is drawn in the menus' felt
and clay (`shapes::made`, each piece's hand fixed by a role of its own,
`made::role::LANE` … `CRUMB`), on stage 1's dough:

- **Lane** (`stage/band.rs`): a see-through band of the theme's panel
  felt (`band::SHOWS`, 0.55 of it over the picture; the material keeps a
  stitch as opaque as its thread whatever the felt's own, so the
  stitches stay whole) over the lane's glass (the box the effects round the lane are placed
  by, unchanged), standing a little, stitched in the theme's thread; four
  pitch grooves pressed in in the ground felt; the playhead a peg of the
  accent's clay. The words are cut where its felt ends
  (`Stage::lane_inside`; the glyphs' atlas texels cut with them).
- **Words** (`stage/words.rs`, `Stage::shown_words`): every word is a
  dough word (`Stage::dough_words`) in the song's pair; a one-note word is
  a straight string, the same clay piece. The game logic is the bubbles'
  as before (`shapes::pop::Bubbles`, `Liquid`; the tenth that counts a
  word is unchanged), but the push shows only where the playhead pushes
  it (`words::front`): a wave of the new dough ahead of the singer's
  bead, its front easing from a standstill to rest `front::REST` ahead
  of the playhead (the bead's reach, `stage::BEAD`, then far enough on
  that the whole band where the doughs mix and the bulge round the
  source lie in front of the bead), now and then surging a little
  further and settling, as a thumb pressing the dough on (each word its
  own pace, smooth in time, never going back: the surge runs the lane's
  time on before the easing, sized in the string's widths), never more
  than `front::LEAD` past the playhead. That cap holds only near the
  word's end, the front easing onto it, and the end is reached only
  once the playhead has passed it; along the string's bends
  (`Snake::along`, `Stir::progress_at`). The pushed dough, its sparkles
  and its confetti lie at most `push::BAND` past the front. A word not
  counted yet is also held to its bubble's fill (`pop::front`); once it
  counts (`Liquid::full`) the playhead alone leads, and past the word's
  end the push goes on to its end, eased. While the voice hits, the
  string swells more where it is pushed now (`Make::thumb`, up to
  `dough::THUMB`), harder as the dough surges, and the swell leans to
  the side the voice is off its note (`Make::lean`, `dough::LEAN`: up
  above it, down below it, even on it; a semitone and a half off leans
  all the way), over the last fifth of a second of the voice, weighed
  most at its middle; silent, neither. The lean follows the pixel's
  offset across the middle line (across the end piece's axis on a round
  end), so it has no step. The finished dough behind keeps its shape.
  All of it is worked out each frame from where the playhead is, so a
  seek leaves nothing behind. The quality is the share of the word's
  frames heard that hit so far, a running mean from a prior of six
  frames at 0.6 (so it moves smoothly from the first frame). Held full
  the string is thicker (`Liquid::pump`) and glows more; overfilling it
  swells 14 % and gives off light; torn it is gone. A word missed (over,
  never full) is grey clay (the muted clay sunk toward the ground, what
  was sung of it lighter), squashed (`Make::press`: its clay 60 % lower)
  and a tenth thinner. The label keeps the layout's place
  (`Make::label`), so it never jumps between two flat stretches as the
  word scrolls.
- **Tier display:** what a word is sung at is taken while it is sung and
  kept (`words::Mix`): the sparkles' density by the theme's tiers
  (`Sparkle::at`), the confetti by the streak (`Confetti::at`), the glow
  in the tier's colour, 0.18 strong at Good to 0.82 at Diva
  (`words::tier_glow`), full while sung or held, 0.45 of it after. The
  pushed colour is the pair's whatever the tier.
- **Bursts** (`stage/crumbs.rs`): as a word overfills (80 ms) it swells
  and squashes onto the lane (`crumbs::SQUASH`: 14 % wider, its clay
  pressed 30 % down, drawn by `shown_words`); then it tears, and from
  the tear (as the middle's splash, `particles/shards.rs`) its end splats
  flat (a clay piece spreading and flattening out over 0.1 s), a flash of
  light runs along it for 0.16 s (at every tier, brighter at a higher
  one, the beads glowing with it, then the tier's soft glow) and it flies
  apart into beads of its pushed clay and felt chips (the accent, its
  tier's colour lightened, its pair's chips): (8 + 2 a width) beads,
  more held full and 10 % more a tier up (up to 28; a seventh of them,
  by their numbers, chunks about twice a crumb's size), chips 2 a tier up
  plus 8 at full confetti (up to 16). Each is thrown (`crumbs::Throw`)
  hard (10 to 18 half widths a second, more held full and at a tier),
  mostly up, a turned bit stretched along its way as it leaves and round
  again within a tenth of a second, slowing across (`flight::dragged`),
  falling; a third are lobbed low and bounce once on the lane under the
  word (`flight::fall`, squashed as they land, unturned) and settle
  before the burst ends; the chips spin. All over with the burst
  (0.5 s). Worked out afresh each frame from the burst's start and the
  word's own number: no state, nothing left after a seek back. The old
  gold drops and skin bits of the lane's words are gone.
- **Singer, tail, rescue shot:** the singer a glowing bead of clay (the
  accent on the note, coral off it, beating on the note), its size fixed
  (`comet::HEAD`); its tail a comet's (`comet.rs`), light
  and broken clay, nothing solid: a short glowing neck; a warm, creamy
  fan of glow (one quad of added light, no cover, worked out per pixel
  from the path laid as a polyline, a point each 60th of a second of the
  song) 0.8 s back along the path, opening from 0.18 to
  1.6 pills either side like a spearhead and fading, with six uneven
  streaks down it; a fainter, cooler streak straight back beside it. The
  glow carries the tail over a word (0.127 in OKLab over a word of the
  old tail's colour, at least 0.08 asked: `tests/bubbles.rs`). Fine
  pieces of clay break off just behind the head, one a 360th of a second
  at most (jittered, skipped in clusters for real gaps), and stream back
  in the streaks at 0.8 of the lane's speed, over a life of their own
  (up to 0.6 s): see-through, sparser, smaller and fainter further back;
  three in ten burn (an ember's colour, glowing, shrinking faster).
  Worked out from the path's ring and the song's time, each piece by its
  own number; the sparks and stardust off it stay (light; the stardust
  at 0.4 of a spark's light so it rides along the tail without drowning
  it). A rescue shot is a glowing clay bead with a dotted arc of
  ten beads behind it, its landing a ring of light and its bead shrinking
  in (`shots.rs`).
- **HUD:** the multiplier's disc, its rung's patch, the score's patch and
  the count-in's patch were felt and clay already. The meter
  (`meter.rs`) is a stitched felt strip, a groove sunk in it, clay pressed
  into the groove to the fill (the spring as before, worked on the
  processor), in the colour of the tier the fill has reached (the muted
  clay before), with the five tiers' marks as clay LEDs that light as the
  fill passes them. The progress is a stitched felt ribbon with a groove,
  the sung stretches a little raised in it, each phrase decided pressed in
  as clay in its tier's colour, the thumb a bead of pale clay; the time
  left a stitched felt patch ringed by 24 clay LEDs that drain, in the
  tiers' colours round the ring while the singing shines. The controls'
  bar was felt and clay already.
- **Lettering B:** the tier's shout ("Good!" … "Diva!") is plain Fredoka
  Bold in the tier's colour deepened as clay (`meter::shout_clay`) on a
  soft drop shade (`Shade::DROP`), tilted 0.07 rad, under the meter's
  strip (it sat on a badge on the meter), popping and fading as before;
  its letters keep the shouts' lyric treatment (the rainbow's while the
  singing shines), as the multiplier's do. Where it goes and how large is
  the meter's place's (`meter::Spot::shout`: from the strip's foot down
  to the lane's felt, as wide as the room across); the box the effects
  keep clear stays the strip's, the shout being drawn over everything.
- **Lyrics** (`lines.rs`): plain (no outline), the line coming in the dim
  ink, the part sung in the accent, on a soft pill of the ground felt
  (84 %) as wide as the widest line shown. A lyric treatment (on fire,
  frosted) goes on the part sung alone; the part still to sing steps back
  while one is on (`still_to_sing`), so the split reads at a glance.
- **Count-in** (`scene.rs`): drawn last, in the shapes over everything,
  after Next's button, kept above the controls' bar as before.
- **Pair per song** (`Stage::pair`): `Look::pair_for(cover, path)` once
  while the theme, the catalog's revision, the cover and the song stay
  the same, kept as a shared `Arc` (a missed word's grey pair once a
  theme); the cover comes from the window (`Song::of`'s picture). The theme's
  dough comes through its layers, the user's files too: the catalog reads
  every theme's (`Catalog::doughs`, read where the catalog is). A stage
  made outside the player (`Song::new`: no cover, no id) takes the
  default look's pair, Classic's yellow.

**What the old lane drew is gone**: the shader kinds Fill, Arrow, Tube,
Tube liquid, Meter, Ring, Mark and Badge with their WGSL and checks, the
Glory pipeline (`shapes/glory.rs` keeps the marks, the fill's spring,
the text's pop and the shared noise), the tubes' skin, liquid and cut,
the bubbles' sprays on the stage, and the lane's glass colours. The
lyrics set in the middle keep their liquid (`Liquid`, the Bubble group).

Unchanged: timing, scoring, sounds, the game's rules, the layout's
places (the lane's glass, the HUD band, the meter's box, the ring's and
the bar's places), the themes' sprites (bulbs, coins, flights, fire) and
the effects (the slam's word keeps its own look), and the lyrics set in
the middle (no lane: their bars and liquid as before).

**Stage 1 follow-ups:** the halo's ink crosses over in a band of 5 % of
the split either way (`HALO_BAND`); the kneading binds the strips
(plain `f32`) and the grids (atomic) as two ranges of the dye buffer
(the grids' offset held to 256 bytes at compile time), so only the
splat is atomic; `colour.rs` keeps only what the shader uses (the inks'
colours, the split, the ease), the ink choice and weight now test
helpers; a label's glyph edges are measured once a text and size
(`Stage::glyph_edges`, up to 2048 kept).

**Frame cost** (`frame_cost`, classic, 3024 × 1964 on an RTX 5080, the
stage step's median / p99, ms):

| scene | before | felt and clay |
|---|---|---|
| normal | 0.124 / 0.296 | 0.313 / 0.420 |
| lyrics in the middle | 0.135 / 1.146 | 0.110 / 0.174 |
| awesome | 0.173 / 0.266 | 0.395 / 0.468 |
| diva | 0.166 / 0.537 | 0.416 / 0.470 |
| all | 0.169 / 0.322 | 0.412 / 0.479 |

About 0.2 ms more a frame, nearly all the felt drawn every frame (the
felt kind alone 0.42 ms against about 0.22 for the others: the lane, the
lyrics' pill and the ribbon are 0.8 of a screen). The Mac's to be
measured; if it costs there what the paper did (2.25 ms), the lane and
the pill can be baked as the certificate's sheet is (they hold still).

**Shots**: `frame_cost --png` in every theme (mid-song, each tier's peak),
`shots --only karaoke` (paused, the count-in, the controls).
## Stage 4 as built

The themes' sprites are made in felt and clay (`gui/fx/crafts.rs`), as
round 1 dressed them; light (the fire, the sun's halo and rays, glints,
bursts, spotlights) stays soft light following the music.

- **Shaped pieces** (`gui/stage/shapes/bits.rs`, `bits.wgsl`; round 1's
  question 3, decided for shapes): a bit is a felt or clay piece made by
  the menus' builders (`made::felt_at`, `made::clay_at`) cut to an
  `Outline` and turned: the rounded box, a star (points and inner corners:
  a snowflake, a starfish, a struck star, a jack-o'-lantern's eyes), a
  leaf (two arcs: a leaf, a wing, a beach ball's panel) and a teardrop (a
  petal, a Christmas light, a crow's body, a flame-shaped ray). A felt
  bit's stitches run round its outline (by angle round its middle, fitted
  to a whole number); a leaf's run down its middle: its vein. The
  material is the plates' own (`surface_made`, split out of `surface` in
  `plate/surface.wgsl`, which the menus still take unchanged), only the
  outline, the stitches and the shade cast come from the shape. Kinds
  `FeltBit` and `ClayBit`, a pipeline of their own (`Group::Bits`, so the
  lane's felt keeps its own cheap pipeline); the turn sits where clay's
  thumb's dent was (a bit has none), the outline's code over the seed. A
  pixel is turned into the bit's frame once; past its shade's and glow's
  reach it returns at once, outside its face it is shaded without the
  normal, and the normal's two neighbours take only the height
  (`bit_height`: no colour, shade nor glow). The outlines' CPU twin
  (`bits::distance`) is held to the shader on the GPU.
- **The kit** (`crafts::Kit`): each figure in a frame of its own
  (`figure`, `faded_figure`, `sprite`: middle, size, turn, mirrored,
  faded as it fades, a whole layer by `showing`), its bits laid in their
  own numbers. Every bit's hand is the kit's seed salted by the bits put
  since it was seeded, figure after figure, so no two bits of one seed
  share a hand. `strip` and `leaf_along` lay felt between two points
  and keep the figure's frame. Each module names its seeds (a constant,
  salted by place); a seed is only a hand, so they need no ranges.
- **Bursts' figures** (coins, the flights' figures): their motions stay
  as they were, on the GPU and on the processor; a look made in felt and
  clay (`particles::How::Made`, every dress's look) is skipped by the
  particles' pass (`made_look`, its quad empty) and made from where its
  motion has it each frame (`crafts::sprays`, `StageFrame::craft`, from
  `Stage::scene`): the bursts under the stage into the frame's `behind`
  layer (drawn first of all in the stage's step), the others after its
  shapes. A burst of a kind that never makes a look (`Motion::makes`) is
  passed over whole, and a look's line is found by a `match`
  (`Look::line`), not a search. The pass never dresses a quad any more (the
  dress stays on the processor; the packed spray carries what shows only),
  and the particles' shader check holds the motions undressed
  (`particles::moved`). The dresses' and the figures' WGSL drawings are
  gone; the glints, rays, beams, sparkles, the beach balls' and crows'
  glow stay light.
- **Classic:** bulbs a clay LED in a gold felt socket (`bulbs::plain`),
  gold clay coins as wide as their spin (a sliver edge on), a paler clay
  star struck on the face, a coin of light glowing (`coins::gold`); disco
  balls of silver clay on felt threads (their glints dimmed to 0.4 of
  before, so the clay reads).
- **Halloween:** clay jack-o'-lanterns (two lobes) with a felt stalk,
  felt eyes (three-pointed stars) and grin from embers to candle light;
  wrapped candy (`fx/candy.rs`, a new dress: a clay sweet in two felt
  twists, in the candy's colours); felt ghosts, three bobbing hem
  bobbles, eyes and mouth sunk; felt fog along the bottom (two rows of
  felt clouds from the theme's raised felt, drifting and bobbing, sizes
  and places jittered) with glowing clay eyes (their timing the fog's as
  before; `fog::puffs`, the fog's `Under` slot, so the HUD and the lyrics
  lie over it); a clay moon high to the right (`backdrop::moon`, the
  theme's own felt); the fire green light.
- **Winter:** clay drops on felt caps for lights, on a felt wire laid
  from light to light; the near two layers of snow felt pom-poms (the far
  layer stays light in the backdrop's shader); clay ornaments under felt
  caps, felt snowflakes (six-pointed stars); felt angels (stitched leaf
  wings, a robe as a teardrop) with a clay head and a glowing clay halo;
  frost in the corners as before.
- **Spring:** buds of felt in felt sepals, opening into five felt petals
  (teardrops) round a clay heart as they are lit, two felt leaves under
  each; pastel clay eggs; felt blossoms; felt butterflies (stitched wings
  as wide as they are open, a clay body, felt antennae with clay clubs);
  the near two layers of petals felt (teardrops, tumbling).
- **The theme's things over the backdrop** (`Theme::felt`): Winter's near
  snow, Spring's near petals, Fall's near leaves, Summer's sun disc and
  Halloween's moon, made by the stage behind everything (`Stage::scene`,
  into `StageFrame::behind`) before it decides whether the frame shows
  anything, so they never vanish with the lane off; shown where the
  backdrop's shader is drawn (`backdrop::theme_shown`, one decision for
  both: `Song::backdrop`).
- **Summer:** a neon line: clay LEDs on felt boards, thin clay tubes
  between them lit as the chase runs; clay scallops with paler ribs, clay
  starfish with paler beads; white clay beach balls with three felt
  panels turning as they roll; the sun's disc warm clay (its halo, rays
  and flare stay light in the shader).
- **Fall:** clay lanterns under bronze felt caps and bases; clay acorns
  under felt caps, clay chestnuts, felt leaves with stitched veins (also
  the near two layers falling over the backdrop: they narrow across as
  they turn edge on, where the far ones shorten, so none reads as a disc);
  felt crows (far wing, teardrop body, tail, head, near wing; clay beak and
  eye; their glow a soft oval of light).
- **Diploma trims** (`stage/result/trim/`): holly sprigs of felt leaves
  and clay berries under a felt drift of snow; wreaths of felt leaves and
  felt flowers round clay hearts on a felt vine; palm fronds of felt and a
  clay sun with clay rays, felt sunglasses and smile; a wreath of felt
  autumn leaves on felt branches with clay berries.
- **Fire as light:** the one fire (`helpers::fire`) is a soft glow
  swelling and ebbing slowly along its line, no tongues: the screen's
  edges (16 % cover at most, its light 0.55 of the fire's, no embers) and
  the lane's glow of fire (0.45 hot, round the bulbs as before). Since
  restored (the owner): the screen's edges burn with their tongues of
  flame and embers again, as before stage 4, in each theme's fire's
  colours (`edge_fire::tongues`, the edges' own); the lane's and the
  marquee's fire stay the soft glow, and the edges' fire still keeps
  clear of the lane's felt.
- **Lane readability:** what the screen passes keep clear (`fx::Clear`)
  now holds the lane's felt too, so the edges' fire and the fog's haze
  never lie on it (the fog's felt lies along the bottom only); the
  rainbow's bands on the felt are held to 0.45 of their light
  (`ON_FELT`); the lane's glow reaches only a fifth of its reach into the
  felt (`INSIDE`).
- **Gone:** the bulbs' screen-pass shader and its five shapes' WGSL
  (`fx_bulbs`, `jack_one`, `lights_one`, `buds_one`, `neon_one`,
  `lantern_one`, `BulbAt`, `RowAt`, the strips), the theme's uniform's
  `bulbs` and `bulb` (it holds the fire alone), the particles' drawings of
  the coins, angels, ghosts, disco balls and wires, butterflies, beach
  balls and crows, every dress's WGSL and `dress_of`, the fog's eyes in
  its shader, the edge fire's embers and flame tongues, the backdrop's
  near snow, petals and leaves and the sun's disc in their shaders, the
  shared leaf outline WGSL macro.

**Frame cost** (`frame_cost`, 3024 × 1964 on an RTX 5080, median / p99,
ms; `stage` the stage's step, `fx` the screen passes' step, now with the
bulbs):

| theme | scene | stage before | stage felt and clay | fx before | fx felt and clay |
|---|---|---|---|---|---|
| classic | normal | 0.335 / 0.567 | 0.332 / 0.396 | 0.091 / 0.146 | 0.091 / 0.215 |
| classic | diva | 0.393 / 0.446 | 0.464 / 0.521 | 0.179 / 1.016 | 0.176 / 1.145 |
| halloween | normal | 0.334 / 0.358 | 0.450 / 0.483 | 0.137 / 0.241 | 0.133 / 0.205 |
| halloween | diva | 0.388 / 0.435 | 0.523 / 0.623 | 0.219 / 0.316 | 0.251 / 0.317 |
| winter | normal | 0.334 / 0.402 | 0.366 / 0.414 | 0.091 / 0.267 | 0.076 / 0.191 |
| winter | diva | 0.394 / 0.515 | 0.492 / 0.575 | 0.181 / 0.373 | 0.180 / 1.281 |
| spring | normal | 0.337 / 0.467 | 0.332 / 0.560 | 0.092 / 0.175 | 0.071 / 0.135 |
| spring | diva | 0.412 / 0.481 | 0.495 / 0.597 | 0.190 / 1.038 | 0.244 / 1.597 |
| summer | normal | 0.312 / 0.418 | 0.337 / 0.607 | 0.071 / 0.148 | 0.092 / 0.174 |
| summer | diva | 0.417 / 0.470 | 0.465 / 0.536 | 0.175 / 1.016 | 0.188 / 0.275 |
| fall | normal | 0.312 / 0.394 | 0.361 / 0.495 | 0.072 / 0.142 | 0.091 / 0.163 |
| fall | diva | 0.390 / 0.511 | 0.481 / 0.578 | 0.192 / 0.293 | 0.174 / 1.014 |

About 0.1 ms more at the stage step a frame at the Diva peak (the coins', the flights' and the falling felt's bits; the felt fog in Halloween's normal scene too), the screen passes' step about as it was (the bulbs' bits stop at once outside their reach, shade only their face in full and take only the height a pixel across and down). The screen passes' p99 spikes over 1 ms at the peak are in the before column too. The Mac's to be measured.

**To see it**: `cargo run -p jodeldiplom --example theme_sprites -- OUT
--scale 2` (every theme's coins, flight, bulbs and falling felt on its
ground felt); `frame_cost --png` in every theme.
## The owner's fixes of 2026-12-05 as built

- **See-through lane** (`stage/band.rs`, `band::SHOWS`): the lane's felt
  covers 0.55 of the picture behind it (the panel felt; the lyrics' pill
  is the darker ground at 0.84), so the story's scenes read through it.
  The material (`widgets/plate/surface.wgsl`, `surface_made`) keeps a
  stitch as opaque as its thread whatever its felt's own, so the
  stitches stay whole; the grooves, the playhead's peg and the words are
  pieces of their own and stay opaque. Over a bright, busy beach scene
  the words, the grooves and the stitches read in every theme
  (`frame_cost --png`). The felt is as dear as before: the stage step's
  median on the RTX 5080, 3024 × 1964, normal 0.319 ms before, 0.320
  after; Diva 0.480 / 0.475; the felt kind alone 0.439 / 0.432 (the
  frames' other steps moved with the GPU's clock alike, untouched code
  included). Baking the lane, should the Mac need it, still works: the
  bake keeps its alpha.
- **Count-in on top** (`stage/scene.rs`): the count-in (and the cue after
  a break) goes last into the shapes over everything, after Next's
  button, kept above the controls' bar as before, and never over the
  result screen; it was in the shapes under the lane, hidden by its felt
  once the lane was opaque. `tests/count_in.rs` holds it, at the start
  and on resuming mid-song over a song with notes, and off the result
  screen; `patch_frames count` also shoots it on resuming (`resumeN`).
- **The line sung's split** (`stage/lines.rs`'s `dress_line_sung`,
  `stage.wgsl`'s `text`): a lyric treatment goes on text's filled side
  alone (the shouts are all filled), so on the line sung on the part sung;
  the part still to sing stays plain and steps back as the treatment shows
  (eased as the shader eases it: the dim ink, then 0.45 towards the
  ground, fully by 0.3); the fire heats the letters to the ramp's fourth
  stop at most (short of white hot), the frost turns them a strong ice
  blue. A test holds the two sides 0.15 apart in OKLab in every theme,
  treatment and strength. The split is kept within its quad in the shader
  (`text_rest`): a shout's +infinity would make the seam's maths NaN.
  `shader_check` holds it against the processor's on the GPU.

## Verification

- **Unit tests:** pair choice, chip-set rule, ink choice, the dye rules
  (front-only mixing, no gradient along a finished word, leftovers by
  quality).
- **Render tests (wgpu):**
  - golden frames of a word mid-push and finished;
  - no seams (a check across the string);
  - the label readable at every frame;
  - the Mac clippy and Mac render checks.
- **Shots:** every changed screen in `examples/shots.rs`, compared with
  the mockups.
- **Frame cost:** the dye texture costs under about 0.5 ms per word once,
  and under about 0.05 ms per frame while singing.
- **By hand:** a real song sung in the rebuilt exe in each theme.
