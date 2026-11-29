//! A picture's main colours ([`palette`]).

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
