# Karaoke, themes and certificate in felt and clay

Approved by the owner (2026-12-04): "let's implement it like this, with
these theme palettes". Built in four stages, all landed; the code's module
docs say how each piece works, this file what was decided and why.

The decisions come from ten rounds of mockups, all in the mockups folder
outside the repository (`mockups/` below; README.md there lists each
round). The mockup code is on the unmerged branch `felt-mockups`
(`player/examples/felt_mockups.rs`), as a reference for looks and maths
only, never to be copied in as is.
## What was decided

- **Karaoke screen, direction A.** A felt lane with pitch grooves, its
  felt stitched (see-through since 2026-12-05, next). Words are clay
  pieces, the lyrics plain on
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
    sewing buttons);
  - the seal a clay medal on felt ribbons (since 2026-12-05 a wax
    seal);
  - stitched rules and signature;
  - Next a clay button.

  It is titled "Jodeldiplom", with the rest in English, no name, and
  shown even at 0.

- **Fire is light, no flames drawn.** The lane's and the marquee's fire
  is a soft glow swelling and ebbing slowly along its line
  (`helpers::fire`), never lying on the lane's felt. Since
  restored by the owner (2026-12-05): the screen's edges burn with their
  tongues of flame and embers again, in each theme's fire's colours
  (`edge_fire::tongues`), kept clear of the lane's felt.
- **The sung line's split stays high-contrast** (2026-12-05, the owner):
  a lyric treatment goes on the part sung alone; the part still to sing
  stays plain and steps back. A test holds the two sides apart in OKLab
  in every theme, treatment and strength.

## The budget

The dough's dye costs under about 0.5 ms per word once (its whole push
worked at once; the test's bound is 1 ms, for the M4 Max) and under about
0.05 ms per frame while three words are sung. `player/tests/dough.rs`
(`the_dough_keeps_its_budget`) holds it. The felt drawn every frame costs
about 0.2 ms more a frame on an RTX 5080; the certificate's felt sheet is
baked, and the lane and the lyrics' pill can be baked the same way should
the Mac need it (`docs/todo.md`).

## Stages

Each stage was reviewed until approved, then the full gate ran, then it
was signed and landed. The GPU must hold on the Mac too (the kernel rules
in `gpu/README.md`); render tests run on wgpu.

### Stage 1: the dough core

The bendable clay string (`gui/stage/shapes/dough.rs`, `dough.wgsl`), the
per-word dye stirred in a GPU compute pass (`player/src/dough/`: push,
yield zone, folds, absorbance mix, swell, leftovers by the singing), the
sparkle and confetti layers, the adaptive label ink, the theme data (felt
colours, the pair lists with chip sets, the mix-in switches, inherited
through `base`) and the pair chosen per song (`dough::choose`). To see
it: `cargo run -p jodeldiplom --example dough_words -- OUT`. Tests:
`player/tests/dough.rs`.

### Stage 2: the certificate

The certificate in felt and clay (`gui/stage/result/`): a cream felt
sheet, baked once it holds still; lettering B; sewing buttons for the
phrases; a wax seal; stitched rules and signature; Next a clay button.

### Stage 3: the Karaoke screen

The lane, the words (one-note clay pieces and multi-note strings with the
dough), the HUD, the lettering, the lyrics' pill and the theme's felt, on
stage 1. The see-through lane (`stage/band.rs`, `band::SHOWS`) and the
count-in on top (`stage/scene.rs`, `tests/count_in.rs`) followed on
2026-12-05.

### Stage 4: the themes' sprites

The themes' sprites made in felt and clay (`gui/fx/crafts.rs`), as round 1
dressed them, and the diploma's trims (`stage/result/trim/`); light (the
fire, the sun's halo and rays, glints, bursts, spotlights) stays soft
light following the music. To see them: the `theme_sprites` example and
`frame_cost --png` in every theme.
