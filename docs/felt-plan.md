# Karaoke, themes and certificate in felt and clay

Status: approved by the owner (2026-12-04): "let's implement it like
this, with these theme palettes". Being built in stages.

The decisions come from ten rounds of mockups, all in the mockups folder outside the repository (`mockups/` below)
(README.md there lists each round). The mockup code is on the unmerged
branch `felt-mockups` (`player/examples/felt_mockups.rs`), as a reference
for looks and maths only, never to be copied in as is.

## What was decided

- **Karaoke screen, direction A.** An opaque felt lane with pitch
  grooves, its felt stitched. Words are clay pieces, the lyrics plain on
  a soft felt pill. The mockups: `after/karaoke-a.png` and
  `fix/karaoke-dough-yellow.png`.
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
  - phrase stickers as sewn-on clay buttons;
  - the seal a clay medal on felt ribbons;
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
