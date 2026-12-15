//! The Slaney mel scale (Auditory Toolbox; librosa's default): linear to
//! 1 kHz, 15 mel there, logarithmic above, 27 mel to a factor of 6.4.

/// Mel a step of `ln 6.4 / 27` in `ln(hz)` makes above 1 kHz.
fn step() -> f64 {
    6.4f64.ln() / 27.0
}

/// Hertz to mel.
pub fn hz_to_mel(hz: f64) -> f64 {
    if hz >= 1000.0 {
        15.0 + (hz / 1000.0).ln() / step()
    } else {
        hz * 3.0 / 200.0
    }
}

/// Mel to hertz.
pub fn mel_to_hz(mel: f64) -> f64 {
    if mel >= 15.0 {
        1000.0 * (step() * (mel - 15.0)).exp()
    } else {
        mel * 200.0 / 3.0
    }
}

/// Triangular Slaney-mel filterbank: `bands` bands from `low_hz` to `high_hz`
/// over `bins` linearly spaced spectrum bins from `0` to `nyquist`, returning
/// `(bin, weight)` pairs per band. When `area_norm` is true each triangle is
/// scaled by `2 / (hi - lo)` (Slaney / librosa default); otherwise each peaks
/// at 1.
pub fn filterbank(
    bins: usize,
    nyquist: f64,
    bands: usize,
    low_hz: f64,
    high_hz: f64,
    area_norm: bool,
) -> Vec<Vec<(usize, f32)>> {
    if bins < 2
        || bands == 0
        || !nyquist.is_finite()
        || nyquist <= 0.0
        || !low_hz.is_finite()
        || !high_hz.is_finite()
        || high_hz <= low_hz
    {
        return vec![Vec::new(); bands];
    }
    let (low, high) = (hz_to_mel(low_hz), hz_to_mel(high_hz));
    let points: Vec<f64> = (0..bands + 2)
        .map(|i| mel_to_hz(low + (high - low) * i as f64 / (bands + 1) as f64))
        .collect();
    (0..bands)
        .map(|b| {
            let (lo, mid, hi) = (points[b], points[b + 1], points[b + 2]);
            if mid <= lo || hi <= mid {
                return Vec::new();
            }
            let norm = if area_norm { 2.0 / (hi - lo) } else { 1.0 };
            (0..bins)
                .filter_map(|k| {
                    let hz = nyquist * k as f64 / (bins - 1) as f64;
                    let w = ((hz - lo) / (mid - lo)).min((hi - hz) / (hi - mid));
                    if w > 0.0 {
                        let scaled = if area_norm { w * norm } else { w };
                        Some((k, scaled as f32))
                    } else {
                        None
                    }
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scale_turns_at_1_khz_and_inverts() {
        assert_eq!(hz_to_mel(1000.0), 15.0);
        assert!((hz_to_mel(6400.0) - 42.0).abs() < 1e-12);
        for hz in [0.0, 200.0, 999.0, 1000.0, 4321.0, 8000.0] {
            assert!((mel_to_hz(hz_to_mel(hz)) - hz).abs() < 1e-9, "{hz}");
        }
    }

    #[test]
    fn filterbank_handles_unit_peak_area_norm_and_degenerate_inputs() {
        let unit = filterbank(513, 11_025.0, 128, 30.0, 11_000.0, false);
        assert_eq!(unit.len(), 128);
        assert!(unit
            .iter()
            .all(|b| b.iter().all(|&(_, w)| w > 0.0 && w <= 1.0)));

        let norm = filterbank(513, 8_000.0, 128, 0.0, 8_000.0, true);
        assert_eq!(norm.len(), 128);
        assert!(norm.iter().any(|b| !b.is_empty()));

        assert!(filterbank(0, 8_000.0, 4, 0.0, 8_000.0, false)
            .iter()
            .all(Vec::is_empty));
        assert!(filterbank(1, 8_000.0, 4, 0.0, 8_000.0, false)
            .iter()
            .all(Vec::is_empty));
        assert!(filterbank(513, 8_000.0, 0, 0.0, 8_000.0, false).is_empty());
        assert!(filterbank(513, 8_000.0, 4, 8_000.0, 0.0, false)
            .iter()
            .all(Vec::is_empty));
    }
}
