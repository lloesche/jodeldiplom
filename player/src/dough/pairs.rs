//! A theme's dough ([`Look`]): its pairs ([`Pair`]), the chip rule they
//! keep ([`chip_rule`]), its mix-ins ([`Sparkle`], [`Confetti`]), and the
//! pair a song takes ([`choose`]).

use super::colour::{self, delta_e, Srgb};
use crate::tiers::Tier;

/// The most confetti chips a pair has.
pub const CHIPS: usize = 5;

/// A pair of doughs: the background dough a word is before it is sung, the
/// dough the singing pushes into it, and the confetti chips that come in
/// with the pushed dough (one to [`CHIPS`], by [`chip_rule`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Pair {
    /// The background dough.
    pub unsung: Srgb,
    /// The pushed dough.
    pub pushed: Srgb,
    /// The confetti's chips.
    pub chips: Vec<Srgb>,
}

impl Pair {
    /// The band where the two meet, half and half (the pigments' mix).
    pub fn mixed(&self) -> Srgb {
        colour::mix(self.unsung, self.pushed, 0.5)
    }
}

/// The sparkles kneaded in with the pushed dough: fine silvery specks,
/// tinted a little toward the dough, some twinkling on the beat, denser at
/// a higher tier.
#[derive(Clone, Debug, PartialEq)]
pub struct Sparkle {
    /// Whether the theme kneads them in.
    pub on: bool,
    /// How dense they are at each tier (0 none to 1 the densest), Good
    /// first.
    pub tiers: [f32; Tier::COUNT],
    /// How much they are tinted toward the dough (0 to 1).
    pub tint: f32,
    /// The share of them that twinkles.
    pub twinkle: f32,
    /// How large a speck is, in points (its radius).
    pub size: f32,
}

/// The confetti kneaded in with the pushed dough: small crisp square
/// chips in the pair's chip colours, more of them the longer the streak.
#[derive(Clone, Debug, PartialEq)]
pub struct Confetti {
    /// Whether the theme kneads it in.
    pub on: bool,
    /// The streak (words in a row) at which there is the most.
    pub full_at: u32,
    /// The share of chips seen faintly under a thin layer of dough.
    pub under: f32,
    /// How large a chip is, a share of the string's width (its half side).
    pub size: f32,
}

/// A theme's dough: its pairs (the first the default look's) and its
/// mix-ins.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    /// Its pairs, one at least.
    pub pairs: Vec<Pair>,
    /// Its sparkles.
    pub sparkle: Sparkle,
    /// Its confetti.
    pub confetti: Confetti,
}

impl Sparkle {
    /// How dense the sparkles are at `tier` (none reached: none).
    pub fn at(&self, tier: Option<Tier>) -> f32 {
        match (self.on, tier) {
            (true, Some(t)) => self.tiers[t.index()].clamp(0.0, 1.0),
            _ => 0.0,
        }
    }
}

impl Confetti {
    /// How much confetti there is at a streak of `streak` words (0 none to
    /// 1 the most): rising evenly to [`Confetti::full_at`].
    pub fn at(&self, streak: u32) -> f32 {
        if !self.on || streak == 0 {
            return 0.0;
        }
        (streak as f32 / self.full_at.max(1) as f32).clamp(0.0, 1.0)
    }
}

impl Look {
    /// The default look's pair (unsung, it is the default look's words).
    pub fn default_pair(&self) -> &Pair {
        &self.pairs[0]
    }

    /// The pair a song takes ([`choose`]): by its picture's main colours
    /// (its cover's or its story's, `picture`), else by its `id`.
    pub fn pair_for(&self, picture: Option<&image::RgbImage>, id: &str) -> &Pair {
        let colours: Vec<(Srgb, f32)> = picture
            .map(crate::work::picture::palette)
            .unwrap_or_default()
            .into_iter()
            .map(|s| (s.rgb.map(|v| f32::from(v) / 255.0), s.share))
            .collect();
        &self.pairs[choose(&self.pairs, &colours, id)]
    }
}

/// How far a chip lies from the pushed dough and from the band where the
/// doughs meet, at least, to be seen.
const VISIBLE: f32 = 15.0;
/// How far a chip lies from the background dough, at least (never read as
/// a leftover streak of it).
const NOT_BACKGROUND: f32 = 12.0;
/// How far apart two chips of a pair are, at least.
const DISTINCT: f32 = 10.0;
/// What the rule lets go of each distance: the sheets' colours are
/// rounded to whole hex values.
const SLACK: f32 = 0.5;

/// What `pair`'s chips break of the chip rule (`dough-pairs.md`, the
/// round's): one to [`CHIPS`] of them, each seen against the pushed dough
/// and the band where the two meet, none near the background dough, none
/// alike. Each breach said; none: it keeps the rule. (The rule's softer
/// half, a chip in the pushed dough's harmony and softer than it, is the
/// sheet's choice of colours, not checked here.)
pub fn chip_rule(pair: &Pair) -> Vec<String> {
    let mut breaches = Vec::new();
    let n = pair.chips.len();
    if !(1..=CHIPS).contains(&n) {
        breaches.push(format!("{n} chips"));
    }
    let mixed = pair.mixed();
    for (i, &chip) in pair.chips.iter().enumerate() {
        let seen = delta_e(chip, pair.pushed).min(delta_e(chip, mixed));
        if seen < VISIBLE - SLACK {
            breaches.push(format!("chip {i} hardly seen ({seen:.1})"));
        }
        let near = delta_e(chip, pair.unsung);
        if near < NOT_BACKGROUND - SLACK {
            breaches.push(format!("chip {i} near the background dough ({near:.1})"));
        }
        for (j, &other) in pair.chips.iter().enumerate().skip(i + 1) {
            let apart = delta_e(chip, other);
            if apart < DISTINCT - SLACK {
                breaches.push(format!("chips {i} and {j} alike ({apart:.1})"));
            }
        }
    }
    breaches
}

/// A picture's colours this grey or greyer say nothing of its colour.
const GREY: f32 = 0.03;
/// A picture's colours with less of it than this are passed over.
const LEAST_SHARE: f32 = 0.04;

/// The pair a song takes of `pairs` (one at least): the one whose
/// background dough is nearest a main colour of its picture (`colours`:
/// each with its share of the picture, in OKLab, a larger share counting
/// as nearer), so the words sit in the picture's own colour; where the
/// picture has no colour to go by (none, or only greys), one fixed by the
/// song's `id` ([`stable`]). The same song and picture take the same pair
/// every time.
pub fn choose(pairs: &[Pair], colours: &[(Srgb, f32)], id: &str) -> usize {
    let said: Vec<(Srgb, f32)> = (colours.iter().copied())
        .filter(|&(c, share)| share >= LEAST_SHARE && colour::chroma(c) >= GREY)
        .collect();
    if said.is_empty() || pairs.is_empty() {
        return stable(pairs.len(), id);
    }
    let cost = |p: &Pair| {
        (said.iter())
            .map(|&(c, share)| delta_e(p.unsung, c) - 10.0 * share)
            .fold(f32::INFINITY, f32::min)
    };
    (0..pairs.len())
        .map(|i| (cost(&pairs[i]), i))
        .fold(
            (f32::INFINITY, 0),
            |best, c| if c.0 < best.0 { c } else { best },
        )
        .1
}

/// One of `n` fixed by `id` (FNV-1a over its bytes: the same on every
/// machine and every run).
pub fn stable(n: usize, id: &str) -> usize {
    let hash = (id.bytes()).fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    (hash % n.max(1) as u64) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dough::colour::hex;

    fn pair(unsung: u32, pushed: u32) -> Pair {
        Pair {
            unsung: hex(unsung),
            pushed: hex(pushed),
            chips: Vec::new(),
        }
    }

    /// A song takes the pair whose background dough is nearest its
    /// picture's main colour, the more of the picture the nearer; a grey
    /// picture, or none, goes by the id, the same every time.
    #[test]
    fn a_song_takes_the_pair_nearest_its_picture() {
        let pairs = [
            pair(0xFFE805, 0xA398CC),
            pair(0x039AC7, 0xFEC899),
            pair(0xCD6E27, 0xFEF2C6),
        ];
        let blue_cover = [(hex(0x1E90C8), 0.6), (hex(0x202020), 0.4)];
        assert_eq!(choose(&pairs, &blue_cover, "a"), 1);
        let brown = [(hex(0xC06830), 0.3), (hex(0xEEDD10), 0.1)];
        assert_eq!(choose(&pairs, &brown, "a"), 2);
        // A little yellow against a lot of caramel: the caramel.
        let both = [(hex(0xFFE805), 0.05), (hex(0xC86A2A), 0.7)];
        assert_eq!(choose(&pairs, &both, "a"), 2);
        let grey = [(hex(0x808080), 0.7), (hex(0x101010), 0.3)];
        let by_id = choose(&pairs, &grey, "song-7");
        assert_eq!(by_id, stable(3, "song-7"));
        assert_eq!(choose(&pairs, &[], "song-7"), by_id);
        // The ids spread over the pairs.
        let mut seen = [false; 3];
        for k in 0..30 {
            seen[stable(3, &format!("song {k}"))] = true;
        }
        assert!(seen.iter().all(|&s| s));
        assert_eq!(stable(3, "song-7"), stable(3, "song-7"));
    }

    /// The chip rule: chips seen against the pushed dough and the mix,
    /// clear of the background, apart from each other, five at most.
    #[test]
    fn the_chip_rule_catches_what_it_says() {
        let mut p = pair(0xFFE805, 0xA398CC);
        p.chips = [0xFEF2C6, 0xE9C7E5, 0x836681, 0x425573, 0x635230]
            .map(hex)
            .to_vec();
        assert!(chip_rule(&p).is_empty(), "{:?}", chip_rule(&p));
        let mut hidden = p.clone();
        hidden.chips.push(hex(0xA499CB));
        let said = chip_rule(&hidden);
        assert!(said.iter().any(|s| s.contains("6 chips")));
        assert!(said.iter().any(|s| s.contains("hardly seen")));
        let mut near = p.clone();
        near.chips = vec![hex(0xFFE30A), hex(0x425573), hex(0x435674)];
        let said = chip_rule(&near);
        assert!(said.iter().any(|s| s.contains("near the background")));
        assert!(said.iter().any(|s| s.contains("alike")));
        assert!(!chip_rule(&pair(0xFFE805, 0xA398CC)).is_empty(), "none");
    }

    /// The sparkles by tier (none before a tier, none where off), the
    /// confetti by streak, the most at its streak and past it.
    #[test]
    fn the_mix_ins_follow_the_tier_and_the_streak() {
        let s = Sparkle {
            on: true,
            tiers: [0.0, 0.25, 0.5, 0.75, 1.0],
            tint: 0.12,
            twinkle: 0.2,
            size: 0.9,
        };
        assert_eq!(s.at(None), 0.0);
        assert_eq!(s.at(Some(Tier::ALL[0])), 0.0);
        assert_eq!(s.at(Some(Tier::ALL[4])), 1.0);
        assert_eq!(
            Sparkle {
                on: false,
                ..s.clone()
            }
            .at(Some(Tier::ALL[4])),
            0.0
        );
        let c = Confetti {
            on: true,
            full_at: 32,
            under: 0.33,
            size: 0.05,
        };
        assert_eq!(c.at(0), 0.0);
        assert!((c.at(16) - 0.5).abs() < 1e-6);
        assert_eq!(c.at(64), 1.0);
    }
}
