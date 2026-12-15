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
//! over itself blurred, composited on the GPU from the raw cover texture
//! ([`framed_layout`], [`super::gpu`], [`super::Shows::Waiting`]).

use image::imageops::{self, FilterType};
use image::RgbImage;

use crate::view::palette;
use crate::work::art::Art;

/// How dark the layer over the blurred cover is (0 clear, 1 black).
pub(super) const SHADE: f32 = 0.55;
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
/// cover takes ([`framed_layout`]).
const FRAMED: f64 = 0.75;
/// The framed cover's corners' radius, as a share of its short side.
const CORNER: f64 = 0.015;
/// The framed cover's shadow: how dark it is at most (0 none, 1 black),
/// how far it reaches past the cover and how far down it is set, as
/// shares of the screen's height.
const SHADOW: (f64, f64, f64) = (0.5, 0.035, 0.012);

/// Pixel geometry of the framed waiting cover on a target of `(w, h)`,
/// consumed by the GPU framed-cover shader ([`super::gpu`]) with zero CPU
/// blur or SDF compositing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FramedLayout {
    /// Top-left corner of the framed cover in target pixels.
    pub origin: [f32; 2],
    /// Width and height of the framed cover in target pixels (`>= 1`).
    pub size: [f32; 2],
    /// Centre of the framed cover in target pixels.
    pub centre: [f32; 2],
    /// Half-size of the framed cover in target pixels (`>= 0.5`).
    pub half: [f32; 2],
    /// Rounded corner radius in target pixels.
    pub radius: f32,
    /// Shadow `(dark, reach, down)` in target pixels (`reach > 0`).
    pub shadow: [f32; 3],
    /// Cropped background UV rect `(min_u, min_v, max_u, max_v)` inside `[0, 1]^2`.
    pub bg_crop: [f32; 4],
}

/// Computes the GPU framed-cover layout for a cover of `cover` texels on a
/// target of `window` pixels. Safe for any dimensions (including zero or
/// 1×1) without integer underflow or division by zero.
pub fn framed_layout(cover: (u32, u32), window: (u32, u32)) -> FramedLayout {
    let (w, h) = (window.0.max(1), window.1.max(1));
    let (iw, ih) = (cover.0.max(1), cover.1.max(1));
    let fits = |side: u32| ((f64::from(side) * FRAMED).round() as u32).clamp(1, side);
    let (fw_max, fh_max) = (fits(w), fits(h));
    let scale = (f64::from(fw_max) / f64::from(iw)).min(f64::from(fh_max) / f64::from(ih));
    let cw = ((f64::from(iw) * scale).round() as u32).clamp(1, fw_max);
    let ch = ((f64::from(ih) * scale).round() as u32).clamp(1, fh_max);
    let x0 = w.saturating_sub(cw) / 2;
    let y0 = h.saturating_sub(ch) / 2;
    let half = [cw as f32 * 0.5, ch as f32 * 0.5];
    let centre = [x0 as f32 + half[0], y0 as f32 + half[1]];
    let radius = ((f64::from(cw.min(ch)) * CORNER) as f32).min(half[0].min(half[1]));
    let shadow = [
        SHADOW.0 as f32,
        ((SHADOW.1 * f64::from(h)) as f32).max(1e-4),
        (SHADOW.2 * f64::from(h)) as f32,
    ];
    let screen = f64::from(w) / f64::from(h);
    let cover_aspect = f64::from(iw) / f64::from(ih);
    let (u_scale, v_scale) = if cover_aspect > screen {
        ((screen / cover_aspect).clamp(1e-4, 1.0) as f32, 1.0f32)
    } else {
        (1.0f32, (cover_aspect / screen).clamp(1e-4, 1.0) as f32)
    };
    let bg_crop = [
        0.5 - 0.5 * u_scale,
        0.5 - 0.5 * v_scale,
        0.5 + 0.5 * u_scale,
        0.5 + 0.5 * v_scale,
    ];
    FramedLayout {
        origin: [x0 as f32, y0 as f32],
        size: [cw as f32, ch as f32],
        centre,
        half,
        radius,
        shadow,
        bg_crop,
    }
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

    #[test]
    fn the_ground_fills_the_screen_shaded_and_blurred() {
        let art = Art::new(7, crate::work::art::sample_cover(64));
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

    #[test]
    fn framed_layout_centres_cover_and_handles_tiny_dimensions_without_underflow() {
        let layout = framed_layout((64, 64), (320, 180));
        assert_eq!(layout.origin, [92.0, 22.0]);
        assert_eq!(layout.size, [135.0, 135.0]);
        assert_eq!(layout.centre, [159.5, 89.5]);
        assert!(layout.radius > 0.0 && layout.shadow[1] > 0.0);

        // Tiny / degenerate dimensions must never underflow or produce NaN/zero divisors.
        for window in [(0, 0), (1, 1), (2, 2), (3, 1), (1, 1000), (1000, 1)] {
            for cover in [(0, 0), (1, 1), (64, 64), (400, 100), (100, 400)] {
                let l = framed_layout(cover, window);
                assert!(l.size[0] >= 1.0 && l.size[1] >= 1.0, "{cover:?} {window:?}");
                assert!(l.origin[0] >= 0.0 && l.origin[1] >= 0.0);
                assert!(l.shadow[1] > 0.0 && l.shadow[1].is_finite());
                assert!(l.radius >= 0.0 && l.radius <= l.half[0].min(l.half[1]));
                assert!(l.bg_crop[0] < l.bg_crop[2] && l.bg_crop[1] < l.bg_crop[3]);
            }
        }
    }
}
