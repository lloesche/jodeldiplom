//! Karaoke mode's ground under everything: the cover cropped to the
//! screen's shape, shrunk, blurred and shaded (a plain dark gradient
//! without one), made small ([`small`]): the GPU scales it up to the
//! window ([`super::Visualiser`]). Without the game it is the backdrop
//! (the cover, [`super::Shows::Blur`]); with it, the cover sharp, still
//! and a little shaded while the story's scene is not ready (the loading
//! screen, [`calm`]; the plain gradient without a cover) under the story's
//! scenes ([`super::Shows::Story`]). The Shader tab's ground,
//! where the song has no story's scenes, is its cover sharp and still,
//! else a built-in picture, cropped to the screen's shape ([`still`],
//! [`super::Shows::Still`]). The mode's while it waits to start a song is
//! that song's cover whole, sharp and framed in the middle of the screen
//! over itself blurred, made at the screen's size ([`framed`],
//! [`super::Shows::Waiting`]).

use image::imageops::{self, FilterType};
use image::RgbImage;

use crate::view::palette;
use crate::work::art::Art;

/// How dark the layer over the blurred cover is (0 clear, 1 black).
const SHADE: f32 = 0.55;
/// The long side of the cover before it is blurred, in pixels: the blur
/// is done small and scaled up, so it is cheap at any screen size.
const SMALL: u32 = 48;

/// The ground for `art` (none: a plain dark gradient) on a screen of
/// `width` × `height`, as small as it is made, shaded: to be scaled up to
/// the screen.
pub fn small(art: Option<&Art>, (width, height): (u32, u32)) -> RgbImage {
    let (w, h) = (width.max(1), height.max(1));
    match art {
        Some(art) => {
            let mut small = blur_small(&art.image, w, h);
            small.pixels_mut().for_each(|p| p.0 = shade(p.0, SHADE));
            small
        }
        None => {
            let (sw, sh) = small_size(w, h);
            gradient(sw, sh)
        }
    }
}

/// The long side of the built-in picture ([`still`] without a cover).
const BUILT_IN: u32 = 512;

/// The Shader tab's ground for `art` (none: the built-in picture,
/// [`crate::work::art::sample_cover`]) on a screen of `width` × `height`:
/// its middle in the screen's shape, sharp and unshaded, at its own size
/// (the GPU scales it to the screen).
pub fn still(art: Option<&Art>, (width, height): (u32, u32)) -> RgbImage {
    let (w, h) = (width.max(1), height.max(1));
    match art {
        Some(art) => crop(&art.image, w, h),
        None => crop(&crate::work::art::sample_cover(BUILT_IN), w, h),
    }
}

/// How dark the layer over the loading screen's cover is ([`calm`]): the
/// lyrics, the lane and the card read over it.
const CALM_SHADE: f32 = 0.35;

/// The loading screen's ground for `art` on a screen of `width` ×
/// `height` ([`super::loading`]): its middle in the screen's shape,
/// filling it, sharp and still, a little shaded, at its own size (the GPU
/// scales it to the screen).
pub fn calm(art: &Art, (width, height): (u32, u32)) -> RgbImage {
    let mut cover = crop(&art.image, width.max(1), height.max(1));
    cover
        .pixels_mut()
        .for_each(|p| p.0 = shade(p.0, CALM_SHADE));
    cover
}

/// The share of the screen's height (and at most of its width) the framed
/// cover takes ([`framed`]).
const FRAMED: f64 = 0.75;
/// The framed cover's corners' radius, as a share of its short side.
const CORNER: f64 = 0.015;
/// The framed cover's shadow: how dark it is at most (0 none, 1 black),
/// how far it reaches past the cover and how far down it is set, as
/// shares of the screen's height.
const SHADOW: (f64, f64, f64) = (0.5, 0.035, 0.012);

/// The mode's ground while it waits to start a song with `art`, on a
/// screen of `width` × `height`, at the screen's size: the cover whole
/// (never cropped, its shape kept) and sharp in the middle, about
/// [`FRAMED`] of the screen's height, its corners slightly rounded and a
/// soft shadow under it, over the cover blurred and shaded filling the
/// screen (as [`small`], scaled up smoothly).
pub fn framed(art: &Art, (width, height): (u32, u32)) -> RgbImage {
    let (w, h) = (width.max(1), height.max(1));
    let fits = |side: u32| ((f64::from(side) * FRAMED).round() as u32).max(1);
    // The blur scaled up to the screen and the cover to its frame, side by
    // side (each a large share of the time on a 4K screen).
    let (mut ground, (cover, _, _)) = std::thread::scope(|s| {
        let cover = s.spawn(|| crate::work::art::fit(&art.image, fits(w), fits(h)));
        let ground = imageops::resize(&small(Some(art), (w, h)), w, h, FilterType::Gaussian);
        (ground, cover.join().expect("the cover scaled"))
    });
    let (cw, ch) = cover.dimensions();
    let (x0, y0) = ((w - cw) / 2, (h - ch) / 2);
    let half = (f64::from(cw) / 2.0, f64::from(ch) / 2.0);
    let centre = (f64::from(x0) + half.0, f64::from(y0) + half.1);
    let radius = f64::from(cw.min(ch)) * CORNER;
    let (dark, reach, down) = (SHADOW.0, SHADOW.1 * f64::from(h), SHADOW.2 * f64::from(h));
    // Pixel by pixel only the shadow's reach around the cover and its
    // rounded corners; the rest of the cover is copied as it is, row by
    // row (its span on its `row`, from its left).
    let corner = (radius.ceil() as u32 + 1).min(cw / 2);
    let span = |row: u32| {
        let rounded = row < corner || row + corner >= ch;
        if rounded {
            (corner, cw - corner)
        } else {
            (0, cw)
        }
    };
    let solid = |x: u32, y: u32| {
        let (across, row) = (x.wrapping_sub(x0), y.wrapping_sub(y0));
        row < ch && (span(row).0..span(row).1).contains(&across)
    };
    let around = (reach + down).ceil() as u32;
    let (left, top) = (x0.saturating_sub(around), y0.saturating_sub(around));
    let (right, bottom) = ((x0 + cw + around).min(w), (y0 + ch + around).min(h));
    for y in top..bottom {
        for x in (left..right).filter(|&x| !solid(x, y)) {
            let p = (f64::from(x) + 0.5 - centre.0, f64::from(y) + 0.5 - centre.1);
            let shadow =
                1.0 - (rounded_box((p.0, p.1 - down), half, radius) / reach).clamp(0.0, 1.0);
            let shade = dark * shadow * shadow;
            let over = (0.5 - rounded_box(p, half, radius)).clamp(0.0, 1.0);
            let under = ground.get_pixel(x, y).0;
            let lit = under.map(|v| f64::from(v) * (1.0 - shade));
            let pixel = if over > 0.0 {
                let c = cover
                    .get_pixel((x - x0).min(cw - 1), (y - y0).min(ch - 1))
                    .0;
                [0, 1, 2].map(|i| f64::from(c[i]) * over + lit[i] * (1.0 - over))
            } else {
                lit
            };
            ground.put_pixel(x, y, image::Rgb(pixel.map(|v| v.round() as u8)));
        }
    }
    let (into, from) = (w as usize * 3, cw as usize * 3);
    for row in 0..ch {
        let (a, b) = span(row);
        let to = (y0 + row) as usize * into + (x0 + a) as usize * 3;
        let at = row as usize * from + a as usize * 3;
        let n = (b - a) as usize * 3;
        ground.as_mut()[to..to + n].copy_from_slice(&cover.as_raw()[at..at + n]);
    }
    ground
}

/// How far `p` is outside a box of `half` its size around the origin with
/// corners rounded by `radius` (inside: less than 0), in pixels.
fn rounded_box(p: (f64, f64), half: (f64, f64), radius: f64) -> f64 {
    let q = (p.0.abs() - half.0 + radius, p.1.abs() - half.1 + radius);
    let outside = q.0.max(0.0).hypot(q.1.max(0.0));
    outside + q.0.max(q.1).min(0.0) - radius
}

/// The size the cover is blurred at for a screen of `w` × `h`.
fn small_size(w: u32, h: u32) -> (u32, u32) {
    if w >= h {
        (SMALL, (SMALL * h / w).max(1))
    } else {
        ((SMALL * w / h).max(1), SMALL)
    }
}

/// `image` cropped to the screen's shape (`w` × `h`), shrunk and blurred
/// three times.
fn blur_small(image: &RgbImage, w: u32, h: u32) -> RgbImage {
    let crop = crop(image, w, h);
    let (sw, sh) = small_size(w, h);
    let mut small = imageops::resize(&crop, sw, sh, FilterType::Triangle);
    for _ in 0..3 {
        box_blur(&mut small, 2);
    }
    small
}

/// The middle of `image` in the screen's shape (`w` × `h`): what fills
/// the screen.
fn crop(image: &RgbImage, w: u32, h: u32) -> RgbImage {
    let (iw, ih) = (image.width().max(1), image.height().max(1));
    let screen = f64::from(w) / f64::from(h);
    let (cw, ch) = if f64::from(iw) / f64::from(ih) > screen {
        (((f64::from(ih) * screen).round() as u32).clamp(1, iw), ih)
    } else {
        (iw, ((f64::from(iw) / screen).round() as u32).clamp(1, ih))
    };
    imageops::crop_imm(image, (iw - cw) / 2, (ih - ch) / 2, cw, ch).to_image()
}

/// A plain ground without a cover, `w` × `h`: the window's background, a
/// little lighter towards the middle.
fn gradient(w: u32, h: u32) -> RgbImage {
    let base = palette::BG;
    RgbImage::from_fn(w, h, |_, y| {
        let t = 1.0 - (2.0 * f64::from(y) / f64::from(h.max(1)) - 1.0).abs();
        let lift = (18.0 * t) as u8;
        image::Rgb(base.map(|v| v.saturating_add(lift)))
    })
}

/// A box blur of `radius` pixels, across and then down, edges held.
fn box_blur(image: &mut RgbImage, radius: i64) {
    let (w, h) = (i64::from(image.width()), i64::from(image.height()));
    let n = (2 * radius + 1) as u32;
    let get = |img: &RgbImage, x: i64, y: i64| {
        img.get_pixel(x.clamp(0, w - 1) as u32, y.clamp(0, h - 1) as u32)
            .0
    };
    let source = image.clone();
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0u32; 3];
            for d in -radius..=radius {
                let p = get(&source, x + d, y);
                (0..3).for_each(|i| sum[i] += u32::from(p[i]));
            }
            image.put_pixel(x as u32, y as u32, image::Rgb(sum.map(|s| (s / n) as u8)));
        }
    }
    let source = image.clone();
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0u32; 3];
            for d in -radius..=radius {
                let p = get(&source, x, y + d);
                (0..3).for_each(|i| sum[i] += u32::from(p[i]));
            }
            image.put_pixel(x as u32, y as u32, image::Rgb(sum.map(|s| (s / n) as u8)));
        }
    }
}

fn shade(c: [u8; 3], dark: f32) -> [u8; 3] {
    c.map(|v| (f32::from(v) * (1.0 - dark)).round() as u8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn the_ground_fills_the_screen_shaded_and_blurred() {
        let art = Art {
            id: 7,
            image: Arc::new(crate::work::art::sample_cover(64)),
        };
        let s = small(Some(&art), (320, 180));
        assert_eq!(s.dimensions(), (48, 27));
        // Shaded: nothing near white is left.
        assert!(s.pixels().all(|p| p.0.iter().all(|&v| v < 160)));
        // Blurred: neighbours differ little.
        let step = (0..s.height())
            .flat_map(|y| (1..s.width()).map(move |x| (x, y)))
            .map(|(x, y)| {
                let (a, c) = (s.get_pixel(x - 1, y).0, s.get_pixel(x, y).0);
                (0..3).map(|i| a[i].abs_diff(c[i])).max().unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        assert!(step < 40, "{step}");
        // Without a cover: the gradient, darkest at the edges.
        let plain = small(None, (320, 180));
        assert_eq!(plain.dimensions(), (48, 27));
        assert!(plain.get_pixel(0, 13).0[0] > plain.get_pixel(0, 0).0[0]);
    }
}
