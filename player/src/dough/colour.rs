//! The dough's colour maths, on the processor: sRGB to linear light and
//! back, OKLab (Björn Ottosson's) and its distance ([`delta_e`]), the
//! pigments' mixing in absorbance ([`mix`]: written here from the
//! Beer-Lambert idea, a colour's absorbance being minus the log of its
//! linear light, mixed by share), WCAG's contrast and the label's two inks
//! ([`Ink`], [`ink_on`], [`ink_weight`]). The clay shader has twins of
//! [`mix`] (`dough_mix`) and of [`ink_weight`] (`dough_ink`, over
//! [`ink_split`] and [`INK_EASE`]); the render tests hold each label's
//! glyphs to the ink these choose.

/// A colour in sRGB, each channel 0 to 1.
pub type Srgb = [f32; 3];

/// `hex` (`0xRRGGBB`) as sRGB.
pub const fn hex(hex: u32) -> Srgb {
    [
        ((hex >> 16) & 0xff) as f32 / 255.0,
        ((hex >> 8) & 0xff) as f32 / 255.0,
        (hex & 0xff) as f32 / 255.0,
    ]
}

/// A colour written `#RRGGBB`, if it is one.
pub fn parse_hex(text: &str) -> Option<Srgb> {
    let digits = text.trim().strip_prefix('#')?;
    if digits.len() != 6 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u32::from_str_radix(digits, 16).ok().map(hex)
}

/// One channel of sRGB as linear light.
pub fn to_linear(v: f32) -> f32 {
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// One channel of linear light as sRGB.
pub fn to_srgb(v: f32) -> f32 {
    let v = v.max(0.0);
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// `c` in linear light.
pub fn linear(c: Srgb) -> [f32; 3] {
    c.map(to_linear)
}

/// Linear light `c` in sRGB.
pub fn srgb(c: [f32; 3]) -> Srgb {
    c.map(to_srgb)
}

/// `c` in OKLab: lightness 0 to 1, then the two opponent axes.
pub fn oklab(c: Srgb) -> [f32; 3] {
    let [r, g, b] = linear(c);
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

/// How far apart `a` and `b` look: their OKLab distance, times 100 (the
/// scale the pairs' sheets use: 15 is clearly apart).
pub fn delta_e(a: Srgb, b: Srgb) -> f32 {
    let (a, b) = (oklab(a), oklab(b));
    100.0 * ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// How colourful `c` is: its OKLab chroma.
pub fn chroma(c: Srgb) -> f32 {
    let lab = oklab(c);
    lab[1].hypot(lab[2])
}

/// The least linear light a channel takes in [`mix`]: a channel at 0 would
/// absorb without end.
pub const LEAST_LIGHT: f32 = 0.004;

/// `old` and `new` mixed as pigments, `share` (0 to 1) of `new`: each
/// channel's absorbance (minus the log of its linear light) mixed by
/// share and turned back into light. Blue into yellow gives green, red
/// into yellow orange, where an average of the light would give grey.
pub fn mix(old: Srgb, new: Srgb, share: f32) -> Srgb {
    let share = share.clamp(0.0, 1.0);
    let (a, b) = (linear(old), linear(new));
    let absorb = |v: f32| -v.max(LEAST_LIGHT).ln();
    srgb([0, 1, 2].map(|k| (-(absorb(a[k]) * (1.0 - share) + absorb(b[k]) * share)).exp()))
}

/// `c`'s relative luminance (WCAG's).
pub fn luminance(c: Srgb) -> f32 {
    let [r, g, b] = linear(c);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// The WCAG contrast between `a` and `b` (1 to 21).
pub fn contrast(a: Srgb, b: Srgb) -> f32 {
    let (a, b) = (luminance(a), luminance(b));
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

/// A word's label's ink: dark on light dough, light on dark.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ink {
    /// The dark ink.
    Dark,
    /// The light ink.
    Light,
}

impl Ink {
    /// The dark ink's colour.
    pub const DARK: Srgb = hex(0x2A253A);
    /// The light ink's colour.
    pub const LIGHT: Srgb = hex(0xFBF7EE);

    /// Its colour.
    pub fn colour(self) -> Srgb {
        match self {
            Ink::Dark => Ink::DARK,
            Ink::Light => Ink::LIGHT,
        }
    }

    /// The other ink.
    pub fn other(self) -> Ink {
        match self {
            Ink::Dark => Ink::Light,
            Ink::Light => Ink::Dark,
        }
    }
}

/// How far either side of [`ink_split`] the ink crosses over from light to
/// dark, a share of the split.
pub const INK_EASE: f32 = 0.2;

/// The dough's luminance at which both inks read as well: dark above it,
/// light below (the geometric mean of the two inks' luminances, each
/// with WCAG's flare added). The shader's `INK_SPLIT`.
pub fn ink_split() -> f32 {
    ((luminance(Ink::DARK) + 0.05) * (luminance(Ink::LIGHT) + 0.05)).sqrt() - 0.05
}

/// The ink a label takes on dough of `c`, and its contrast there.
pub fn ink_on(c: Srgb) -> (Ink, f32) {
    let ink = if luminance(c) >= ink_split() {
        Ink::Dark
    } else {
        Ink::Light
    };
    (ink, contrast(ink.colour(), c))
}

/// How much of the dark ink a glyph on dough of luminance `lum` takes (0
/// all light, 1 all dark): crossing over smoothly round [`ink_split`],
/// half and half at it. The shader's `dough_ink`.
pub fn ink_weight(lum: f32) -> f32 {
    let (lo, hi) = (
        ink_split() * (1.0 - INK_EASE),
        ink_split() * (1.0 + INK_EASE),
    );
    let t = ((lum - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Blue pushed into yellow mixes to green, not to a grey: the pigments'
    /// mixing (the round's own numbers: rgb(94, 186, 88)).
    #[test]
    fn blue_into_yellow_is_green() {
        let (yellow, blue) = ([0.98, 0.86, 0.12], [0.12, 0.62, 0.86]);
        let m = mix(yellow, blue, 0.5).map(|v| (v * 255.0).round() as i32);
        assert!((m[0] - 94).abs() <= 2 && (m[1] - 186).abs() <= 2 && (m[2] - 88).abs() <= 2);
        assert!(m[1] > m[0] + 60 && m[1] > m[2] + 60, "{m:?}");
        // Red into yellow: orange; the ends are their colours.
        let red = hex(0xE0292A);
        let o = mix(yellow, red, 0.5);
        assert!(o[0] > o[1] && o[1] > o[2] + 0.1, "{o:?}");
        for (a, b) in mix(yellow, blue, 0.0).iter().zip(yellow) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    /// The label's ink: dark on yellow, light on navy, the better of the
    /// two everywhere. With these two inks every flat dough reads at 3:1
    /// in one of them (the outline is for the dough's shaded parts).
    #[test]
    fn the_ink_is_the_one_that_reads_better() {
        assert_eq!(ink_on(hex(0xFFE805)).0, Ink::Dark);
        assert_eq!(ink_on(hex(0x02509E)).0, Ink::Light);
        assert_eq!(ink_on(hex(0x060505)).0, Ink::Light);
        for k in 0..=64 {
            let g = k as f32 / 64.0;
            for c in [[g, g, g], [g, 0.5 * g, 0.2], [0.1, g, 1.0 - g]] {
                let (ink, reads) = ink_on(c);
                let other = contrast(ink.other().colour(), c);
                assert!(reads + 1e-4 >= other, "{c:?}: {ink:?} {reads} < {other}");
            }
        }
        // A mid grey reads at about 4.5 either way; nothing reads below
        // the split's.
        let worst = contrast(Ink::DARK, [1.0; 3]).min(contrast(Ink::LIGHT, [0.0; 3]));
        assert!(worst > 10.0);
        // The weight crosses half way at the split, the side `ink_on` picks.
        assert!((ink_weight(ink_split()) - 0.5).abs() < 1e-5);
        assert_eq!(ink_weight(0.0), 0.0);
        assert_eq!(ink_weight(1.0), 1.0);
        for c in [hex(0xFFE805), hex(0x02509E), hex(0x814A98), hex(0xF48405)] {
            let dark = ink_weight(luminance(c)) >= 0.5;
            assert_eq!(dark, ink_on(c).0 == Ink::Dark, "{c:?}");
        }
        assert!(parse_hex("#a4e03a") == Some(hex(0xA4E03A)) && parse_hex("a4e03a").is_none());
    }
}
