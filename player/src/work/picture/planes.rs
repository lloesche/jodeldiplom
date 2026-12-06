//! Pictures as float planes ([`Planes`]) and the image helpers a scene's
//! depth is worked with: box blurs, dilation, resizing; and a picture's
//! texels as a texture takes them ([`rgba`]).

use image::RgbImage;

/// A picture of `channels` floats a pixel, rows top to bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct Planes {
    /// Its width in pixels.
    pub width: usize,
    /// Its height in pixels.
    pub height: usize,
    /// The floats a pixel.
    pub channels: usize,
    /// The pixels, each its channels in turn.
    pub data: Vec<f32>,
}

impl Planes {
    /// A picture of `width × height`, `channels` a pixel, all 0.
    pub fn new(width: usize, height: usize, channels: usize) -> Planes {
        Planes {
            width,
            height,
            channels,
            data: vec![0.0; width * height * channels],
        }
    }

    fn at(&self, x: usize, y: usize, c: usize) -> f32 {
        self.data[(y * self.width + x) * self.channels + c]
    }
}

/// `image`'s pixels as a texture takes them: four bytes a pixel, opaque.
pub fn rgba(image: &RgbImage) -> Vec<u8> {
    image
        .pixels()
        .flat_map(|p| [p.0[0], p.0[1], p.0[2], 255])
        .collect()
}

/// A box blur of radius `r` (a square of 2r + 1 a side, its edges clamped)
/// of each channel.
pub fn box_blur(p: &Planes, r: usize) -> Planes {
    let pass = |src: &Planes, horizontal: bool| -> Planes {
        let mut out = Planes::new(src.width, src.height, src.channels);
        let (n, m) = if horizontal {
            (src.width, src.height)
        } else {
            (src.height, src.width)
        };
        let ch = src.channels;
        let mut line = vec![0.0f64; n + 1];
        for j in 0..m {
            for c in 0..ch {
                for i in 0..n {
                    let v = if horizontal {
                        src.at(i, j, c)
                    } else {
                        src.at(j, i, c)
                    };
                    line[i + 1] = line[i] + f64::from(v);
                }
                for i in 0..n {
                    let lo = i.saturating_sub(r);
                    let hi = (i + r + 1).min(n);
                    let v = ((line[hi] - line[lo]) / (hi - lo) as f64) as f32;
                    let at = if horizontal {
                        j * src.width + i
                    } else {
                        i * src.width + j
                    };
                    out.data[at * ch + c] = v;
                }
            }
        }
        out
    };
    pass(&pass(p, true), false)
}

/// `mask` (one value a pixel) grown by `r` pixels: each the largest within
/// a square of 2r + 1.
pub(super) fn dilate(mask: &[f32], width: usize, height: usize, r: usize) -> Vec<f32> {
    let pass = |src: &[f32], horizontal: bool| -> Vec<f32> {
        let mut out = vec![0.0; src.len()];
        for y in 0..height {
            for x in 0..width {
                let mut most = 0.0f32;
                if horizontal {
                    for xx in x.saturating_sub(r)..(x + r + 1).min(width) {
                        most = most.max(src[y * width + xx]);
                    }
                } else {
                    for yy in y.saturating_sub(r)..(y + r + 1).min(height) {
                        most = most.max(src[yy * width + x]);
                    }
                }
                out[y * width + x] = most;
            }
        }
        out
    };
    pass(&pass(mask, true), false)
}

/// `p` resized to `width × height`, bilinear (pixel centres aligned).
pub fn resize(p: &Planes, width: usize, height: usize) -> Planes {
    let mut out = Planes::new(width, height, p.channels);
    for y in 0..height {
        let fy = ((y as f32 + 0.5) * p.height as f32 / height as f32 - 0.5)
            .clamp(0.0, (p.height - 1) as f32);
        let (y0, ay) = (fy.floor() as usize, fy - fy.floor());
        let y1 = (y0 + 1).min(p.height - 1);
        for x in 0..width {
            let fx = ((x as f32 + 0.5) * p.width as f32 / width as f32 - 0.5)
                .clamp(0.0, (p.width - 1) as f32);
            let (x0, ax) = (fx.floor() as usize, fx - fx.floor());
            let x1 = (x0 + 1).min(p.width - 1);
            for c in 0..p.channels {
                let v = (1.0 - ay) * ((1.0 - ax) * p.at(x0, y0, c) + ax * p.at(x1, y0, c))
                    + ay * ((1.0 - ax) * p.at(x0, y1, c) + ax * p.at(x1, y1, c));
                out.data[(y * width + x) * p.channels + c] = v;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dilation_grows_a_point_into_a_square() {
        let mut m = vec![0.0; 25];
        m[12] = 1.0;
        let d = dilate(&m, 5, 5, 1);
        assert_eq!(d.iter().filter(|&&v| v == 1.0).count(), 9);
    }

    #[test]
    fn a_box_blur_keeps_a_flat_picture_and_spreads_a_point() {
        let mut p = Planes::new(5, 5, 1);
        p.data[12] = 9.0;
        let b = box_blur(&p, 1);
        assert!((b.data[12] - 1.0).abs() < 1e-6 && (b.data[6] - 1.0).abs() < 1e-6);
        assert_eq!(b.data[0], 0.0);
        let flat = Planes {
            data: vec![3.0; 25],
            ..p
        };
        assert!(box_blur(&flat, 2)
            .data
            .iter()
            .all(|&v| (v - 3.0).abs() < 1e-6));
    }
}
