# Karaoke, themes and certificate in felt and clay

Status: approved by the owner (2026-12-04): "let's implement it like
this, with these theme palettes". Being built in stages. Stage 2 done
(the certificate, see "Stage 2 as built").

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

Unchanged: every word (but "NEW BEST!", now "New best!" as decided),
number, beat, sound, animation and its timing;
the layout; the trims (Winter's holly, Spring's flowers, Summer's sun,
Fall's leaves) stay as drawn until stage 4.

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
