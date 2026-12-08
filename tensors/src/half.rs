//! IEEE half precision (binary16) and bfloat16 to and from `f32`.

/// An IEEE half as f32: exact, a NaN keeping its payload.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x3ff);
    let bits = match (exp, frac) {
        (0, 0) => sign,
        (0, f) => {
            // Subnormal: normalised, its leading one shifted out of the
            // fraction.
            let shift = f.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | ((f << shift) & 0x3ff) << 13
        }
        (31, f) => sign | 0x7f80_0000 | (f << 13),
        (e, f) => sign | ((e + 112) << 23) | (f << 13),
    };
    f32::from_bits(bits)
}

/// f32 to the nearest IEEE half (ties to even), as its bits: too large
/// becomes infinite, too small 0, a NaN a quiet NaN.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // Subnormal (or zero): the mantissa with its leading one, shifted.
        if e < -10 {
            return sign;
        }
        let m = frac | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rest = m & ((1u32 << shift) - 1);
        let mut v = m >> shift;
        if rest > half || (rest == half && v & 1 == 1) {
            v += 1;
        }
        return sign | v as u16;
    }
    let mut v = ((e as u32) << 10) | (frac >> 13);
    let rest = frac & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && v & 1 == 1) {
        v += 1; // may carry into the exponent, as it should
    }
    sign | v as u16
}

/// f64 to the nearest IEEE half (ties to even), as its bits, rounded once
/// (through f32 a value could round twice and land a half's step off):
/// too large becomes infinite, too small 0, a NaN a quiet NaN.
pub fn f64_to_f16(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0xf_ffff_ffff_ffff;
    if exp == 0x7ff {
        return sign | 0x7c00 | if frac != 0 { 0x200 } else { 0 };
    }
    let e = exp - 1023 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    // The mantissa with its leading one, shifted down to the half's ten
    // bits (and further for a subnormal half), rounded on what goes.
    let (m, shift) = if e <= 0 {
        if e < -10 {
            return sign;
        }
        (frac | 1 << 52, (43 - e) as u32)
    } else {
        (frac, 42)
    };
    let half = 1u64 << (shift - 1);
    let rest = m & ((1u64 << shift) - 1);
    let mut v = (m >> shift) as u16;
    if e > 0 {
        v |= (e as u16) << 10;
    }
    if rest > half || (rest == half && v & 1 == 1) {
        v += 1; // may carry into the exponent, as it should
    }
    sign | v
}

/// A bfloat16 as f32: its bits are the f32's top half.
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_read_exactly() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
    }

    #[test]
    fn every_half_comes_back_through_f32() {
        for h in 0..=u16::MAX {
            let x = f16_to_f32(h);
            if x.is_nan() {
                assert!(f16_to_f32(f32_to_f16(x)).is_nan());
            } else {
                assert_eq!(f32_to_f16(x), h, "{h:#06x}");
            }
        }
    }

    #[test]
    fn rounding_is_to_the_nearest_even() {
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(1.0e6), 0x7c00);
        assert_eq!(f32_to_f16(1.0e-9), 0);
        // Halfway between 1 and the next half: to the even one, 1.
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00);
        // Just past halfway: up.
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11) + 2f32.powi(-20)), 0x3c01);
        // The largest half's rounding carries into infinity.
        assert_eq!(f32_to_f16(65520.0), 0x7c00);
    }

    #[test]
    fn from_f64_every_half_comes_back_and_rounding_is_once() {
        for h in 0..=u16::MAX {
            let x = f64::from(f16_to_f32(h));
            if x.is_nan() {
                assert!(f16_to_f32(f64_to_f16(x)).is_nan());
            } else {
                assert_eq!(f64_to_f16(x), h, "{h:#06x}");
            }
        }
        // Every value an f32 holds rounds as from the f32.
        let mut state = 0x2545_f491u32;
        for _ in 0..1_000_000 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let x = f32::from_bits(state);
            if !x.is_nan() {
                assert_eq!(f64_to_f16(f64::from(x)), f32_to_f16(x), "{x:e}");
            }
        }
        // Just past halfway between 1 and the next half, by less than an
        // f32 holds: up from f64, to the even one through f32.
        let x = 1.0 + 2f64.powi(-11) + 2f64.powi(-40);
        assert_eq!(f64_to_f16(x), 0x3c01);
        assert_eq!(f32_to_f16(x as f32), 0x3c00);
        // The smallest subnormal's half rounds to even (0), just past it up.
        assert_eq!(f64_to_f16(2f64.powi(-25)), 0);
        assert_eq!(f64_to_f16(2f64.powi(-25) * (1.0 + 1e-12)), 1);
        assert_eq!(f64_to_f16(-65520.0), 0xfc00);
    }
}
