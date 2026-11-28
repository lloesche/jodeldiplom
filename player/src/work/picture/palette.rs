//! A picture's main colours ([`palette`]), and a cover's as its story's
//! pictures are told them ([`cover_colours`]).

use image::RgbImage;

/// A colour of a picture's palette and its share of the picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Swatch {
    /// The colour.
    pub rgb: [u8; 3],
    /// Its share of the picture's pixels, 0..=1.
    pub share: f32,
}

/// A picture's main colours: k-means of five over its pixels at 64 × 64,
/// started from colours far apart, the largest share first.
pub fn palette(image: &RgbImage) -> Vec<Swatch> {
    let small = image::imageops::resize(image, 64, 64, image::imageops::FilterType::Triangle);
    let pixels: Vec<[f32; 3]> = small
        .pixels()
        .map(|p| [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])])
        .collect();
    let (centres, labels) = kmeans(&pixels, 5, 12);
    let n = pixels.len() as f32;
    let mut out: Vec<Swatch> = (centres.iter().enumerate())
        .map(|(k, c)| (c, labels.iter().filter(|&&l| l == k).count()))
        .filter(|&(_, count)| count > 0)
        .map(|(c, count)| Swatch {
            rgb: c.map(|v| v.round().clamp(0.0, 255.0) as u8),
            share: count as f32 / n,
        })
        .collect();
    out.sort_by(|a, b| b.share.total_cmp(&a.share));
    out
}

/// A colour of a cover: its colour (as bytes, and in CIELAB) and its share
/// of the cover.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Colour {
    /// The colour.
    pub rgb: [u8; 3],
    /// The same in CIELAB.
    pub lab: [f32; 3],
    /// Its share of the cover's pixels, 0..=1.
    pub share: f32,
}

/// The cover's side its colours are found at.
const COVER_SIDE: u32 = 384;
/// The colours k-means finds on a cover.
const COVER_COLOURS: usize = 10;

/// A cover's colours: k-means of [`COVER_COLOURS`] in CIELAB (closer to
/// how colours look than RGB) over its pixels at 384 × 384, started from
/// colours far apart, the largest share first (the story's palette is
/// made of them: `core::story::cover::paints`).
pub fn cover_colours(image: &RgbImage) -> Vec<Colour> {
    let side = COVER_SIDE;
    let small = image::imageops::resize(image, side, side, image::imageops::FilterType::Triangle);
    let pixels: Vec<[f32; 3]> = small.pixels().map(|p| lab(p.0)).collect();
    let (centres, labels) = kmeans(&pixels, COVER_COLOURS, 16);
    let mut counts = vec![0usize; centres.len()];
    for &l in &labels {
        counts[l] += 1;
    }
    let n = labels.len() as f32;
    let mut out: Vec<Colour> = (0..centres.len())
        .filter(|&k| counts[k] > 0)
        .map(|k| Colour {
            rgb: rgb(centres[k]),
            lab: centres[k],
            share: counts[k] as f32 / n,
        })
        .collect();
    out.sort_by(|a, b| b.share.total_cmp(&a.share));
    out
}
/// k-means of `k` over `points` for `rounds` rounds, started from the
/// point farthest from their mean, then each next the farthest from those
/// chosen: the centres and each point's.
fn kmeans(points: &[[f32; 3]], k: usize, rounds: usize) -> (Vec<[f32; 3]>, Vec<usize>) {
    let dist = |a: &[f32; 3], b: &[f32; 3]| (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f32>();
    let n = points.len() as f32;
    let mean = points.iter().fold([0.0; 3], |m, p| {
        [m[0] + p[0] / n, m[1] + p[1] / n, m[2] + p[2] / n]
    });
    let mut centres: Vec<[f32; 3]> = Vec::new();
    let first = *points
        .iter()
        .max_by(|a, b| dist(a, &mean).total_cmp(&dist(b, &mean)))
        .unwrap();
    centres.push(first);
    while centres.len() < k {
        let far = *points
            .iter()
            .max_by(|a, b| {
                let da = centres.iter().map(|c| dist(a, c)).fold(f32::MAX, f32::min);
                let db = centres.iter().map(|c| dist(b, c)).fold(f32::MAX, f32::min);
                da.total_cmp(&db)
            })
            .unwrap();
        centres.push(far);
    }
    let nearest = |p: &[f32; 3], centres: &[[f32; 3]]| {
        (0..centres.len())
            .min_by(|&a, &b| dist(p, &centres[a]).total_cmp(&dist(p, &centres[b])))
            .unwrap()
    };
    let mut labels = vec![0; points.len()];
    for _ in 0..rounds {
        let mut sums = vec![[0.0f32; 3]; k];
        let mut counts = vec![0usize; k];
        for (p, label) in points.iter().zip(&mut labels) {
            *label = nearest(p, &centres);
            counts[*label] += 1;
            for c in 0..3 {
                sums[*label][c] += p[c];
            }
        }
        for j in 0..k {
            if counts[j] > 0 {
                centres[j] = sums[j].map(|s| s / counts[j] as f32);
            }
        }
    }
    (centres, labels)
}

/// sRGB's bytes as CIELAB (D65).
pub fn lab(rgb: [u8; 3]) -> [f32; 3] {
    let linear = |v: u8| {
        let c = f32::from(v) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let [r, g, b] = rgb.map(linear);
    let x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047;
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883;
    let f = |t: f32| {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// CIELAB as sRGB's bytes ([`lab`] back).
fn rgb(lab: [f32; 3]) -> [u8; 3] {
    let fy = (lab[0] + 16.0) / 116.0;
    let (fx, fz) = (fy + lab[1] / 500.0, fy - lab[2] / 200.0);
    let inv = |t: f32| {
        if t.powi(3) > 0.008856 {
            t.powi(3)
        } else {
            (t - 16.0 / 116.0) / 7.787
        }
    };
    let (x, y, z) = (inv(fx) * 0.95047, inv(fy), inv(fz) * 1.08883);
    let r = 3.2406 * x - 1.5372 * y - 0.4986 * z;
    let g = -0.9689 * x + 1.8758 * y + 0.0415 * z;
    let b = 0.0557 * x - 0.2040 * y + 1.0570 * z;
    let gamma = |c: f32| {
        let c = c.clamp(0.0, 1.0);
        let v = if c <= 0.003_130_8 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        (v * 255.0).round() as u8
    };
    [gamma(r), gamma(g), gamma(b)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Colours go to CIELAB and back as they were (within a level).
    #[test]
    fn colours_go_to_lab_and_back() {
        for c in [
            [0, 0, 0],
            [255, 255, 255],
            [83, 184, 247],
            [251, 251, 16],
            [12, 10, 12],
        ] {
            let back = rgb(lab(c));
            assert!(
                (0..3).all(|i| back[i].abs_diff(c[i]) <= 1),
                "{c:?} {back:?}"
            );
        }
    }

    /// A cover of two fields of colour: both found, each with its share.
    #[test]
    fn a_cover_s_colours_are_found_with_their_shares() {
        let mut cover = RgbImage::from_pixel(384, 384, image::Rgb([83, 184, 247]));
        for (_, y, p) in cover.enumerate_pixels_mut() {
            if y >= 96 {
                *p = image::Rgb([251, 251, 16]);
            }
        }
        let colours = cover_colours(&cover);
        let near = |c: [u8; 3], want: [u8; 3]| (0..3).all(|i| c[i].abs_diff(want[i]) <= 3);
        let of = |want| colours.iter().find(|c| near(c.rgb, want)).unwrap();
        let (blue, yellow) = (of([83, 184, 247]), of([251, 251, 16]));
        assert!((blue.share - 0.25).abs() < 0.01, "{colours:?}");
        assert!((yellow.share - 0.75).abs() < 0.01, "{colours:?}");
        assert_eq!(colours[0], *yellow, "the largest share first");
    }
}
