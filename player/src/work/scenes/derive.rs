//! What a scene's picture gives the backdrop ([`derive`]): its depth (from
//! the GPU's model, [`super::SceneNets`]) as nearness, smoothed, its heads
//! held flat ([`heads`], [`flatten`]: from a face and the depth round it,
//! so a profile's nose and the hair come with it and a head moves as one
//! piece, never bending), and its palette, with the picture tools of
//! [`crate::work::picture`].

use std::time::Instant;

use image::RgbImage;
use jodel_gpu::vision::prep::Rgb;

use super::faces::{Face, NEAR_AS_FACE};
use super::{SceneNets, Took};
use crate::work::picture::mask::{blur, face_rect, fill_rect, grow, joined, median_in, Size};
use crate::work::picture::{box_blur, nearness, palette, NearMap, Planes, Swatch};

/// A head on a picture: its face's box and the nearness the whole head is
/// held at (the face's median), so it moves as one piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Head {
    /// The face's box: its left, top, width and height (shares of the
    /// picture).
    pub face: [f32; 4],
    /// The nearness it is held at, 0 to 1.
    pub near: f32,
}

/// What is derived from a scene's picture for the backdrop.
#[derive(Clone, Debug, PartialEq)]
pub struct Derived {
    /// The picture's file's hash, what it was derived from.
    pub picture: String,
    /// Its nearness as the backdrop moves it (0 farthest, 1 nearest), at
    /// the depth model's size: smoothed (no step to tear), its heads held
    /// flat.
    pub near: NearMap,
    /// Its heads.
    pub heads: Vec<Head>,
    /// Its main colours, the largest share first (the cover's way).
    pub palette: Vec<Swatch>,
}

/// The window round a face a head is looked for in: wider each side, and
/// higher and lower (shares of the face's width and height).
pub const HEAD_WINDOW: (f32, f32, f32) = (1.2, 1.2, 1.0);
/// The face's box grown to what is always of its head: wider each side,
/// the hair above, the neck below.
pub const HEAD_BOX: (f32, f32, f32) = (0.6, 0.6, 0.9);
/// How far a head's region is grown (pixels at a 1024 picture's size).
pub const HEAD_GROW: f32 = 6.0;
/// How softly a head's edge goes (pixels at a 1024 picture's size), or
/// this share of its face's width where that is more.
pub const HEAD_FEATHER: (f32, f32) = (4.6, 0.2);
/// How much the nearness is smoothed (pixels at a 1024 picture's size).
pub const SMOOTH: f32 = 4.0;

/// The heads of `faces` (boxes in the picture's shares) that count (as
/// the cover counts them: [`Face::counts`]) on a picture of nearness
/// `near`: each held at the median nearness inside its face (a face too
/// small for a pixel of the depth has none).
pub fn heads(near: &Planes, faces: &[Face]) -> Vec<Head> {
    let size = Size::of(near.width, near.height);
    faces
        .iter()
        .filter(|f| f.counts())
        .filter_map(|f| {
            let rect = face_rect(f.bounds(), (0.0, 0.0, 0.0), size);
            Some(Head {
                face: f.bounds(),
                near: median_in(&near.data, near.width, rect)?,
            })
        })
        .collect()
}

/// How much each pixel of a picture of nearness `near` is of `head` (0 to
/// 1): what is about as near as its face ([`NEAR_AS_FACE`]) and joined to
/// its middle, in the [`HEAD_WINDOW`] round the face (a profile's nose and
/// the hair stick out of a face's box), with the face's [`HEAD_BOX`];
/// grown by [`HEAD_GROW`], its edge feathered ([`HEAD_FEATHER`]).
pub fn head_mask(near: &Planes, head: &Head) -> Vec<f32> {
    let (w, h) = (near.width, near.height);
    let size = Size::of(w, h);
    let [fx, fy, fw, fh] = head.face;
    let (x0, y0, x1, y1) = face_rect(head.face, HEAD_WINDOW, size);
    let like: Vec<bool> = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            (x0..x1).contains(&x)
                && (y0..y1).contains(&y)
                && (near.data[i] - head.near).abs() < NEAR_AS_FACE
        })
        .collect();
    let middle = (
        (((fx + fw / 2.0) * w as f32) as usize).min(w - 1),
        (((fy + fh / 2.0) * h as f32) as usize).min(h - 1),
    );
    let mut region =
        joined(&like, w, h, middle.1 * w + middle.0).unwrap_or_else(|| vec![false; w * h]);
    fill_rect(&mut region, w, face_rect(head.face, HEAD_BOX, size));
    let grown = grow(&region, size, size.px(HEAD_GROW));
    // Two box blurs of radius r: about a Gaussian of r / 1.22.
    let sigma = (HEAD_FEATHER.0 * size.scale).max(HEAD_FEATHER.1 * fw * w as f32);
    let r = ((1.22 * sigma).round() as usize).max(1);
    let once = Planes {
        width: w,
        height: h,
        channels: 1,
        data: blur(&grown, size, r),
    };
    box_blur(&once, r).data
}

/// `near` with each of `heads` held flat at its nearness ([`head_mask`]):
/// a whole head moves as one piece.
pub fn flatten(near: &Planes, heads: &[Head]) -> Planes {
    let mut out = near.clone();
    for head in heads {
        let m = head_mask(near, head);
        for (v, m) in out.data.iter_mut().zip(m) {
            *v = *v * (1.0 - m) + head.near * m;
        }
    }
    out
}

/// A share as a byte.
pub(super) fn byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The size of a picture of `size`'s shape: half of it.
pub fn half((w, h): (u32, u32)) -> (usize, usize) {
    ((w / 2).max(1) as usize, (h / 2).max(1) as usize)
}

/// The parts of a scene's `picture` (its file's `hash`) derived by `nets`,
/// and how long each step took.
pub fn derive(
    picture: &RgbImage,
    hash: String,
    nets: &dyn SceneNets,
) -> Result<(Derived, Took), String> {
    let (w, h) = picture.dimensions();
    let rgb = Rgb::new(w as usize, h as usize, picture.as_raw().clone());
    let mut took = Took::default();
    let started = Instant::now();
    let near = nearness(&nets.depth(&rgb)?);
    took.depth = started.elapsed();
    let started = Instant::now();
    let heads = heads(&near, &nets.faces(picture));
    let size = Size::of(near.width, near.height);
    let moved = flatten(&box_blur(&near, size.px(SMOOTH)), &heads);
    took.faces = started.elapsed();
    let derived = Derived {
        picture: hash,
        near: NearMap::from(&moved),
        heads,
        palette: palette(picture),
    };
    Ok((derived, took))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(w: usize, h: usize, f: impl Fn(usize, usize) -> f32) -> Planes {
        Planes {
            width: w,
            height: h,
            channels: 1,
            data: (0..w * h).map(|i| f(i % w, i / w)).collect(),
        }
    }

    fn face(x: f32, y: f32, w: f32, h: f32) -> Face {
        Face {
            x,
            y,
            w,
            h,
            score: 0.9,
        }
    }

    /// A profile looking left: its face's box on the cheek, its nose
    /// sticking out of the box to the left, nearer than the face, its hair
    /// above and behind, a little farther; a wall far behind. Held flat,
    /// the nose, the face and the hair are all at the face's nearness, the
    /// wall as it was.
    #[test]
    fn a_whole_head_is_held_flat_its_nose_and_hair_with_it() {
        let (w, h) = (120, 80);
        let head = |x: usize, y: usize| {
            let (dx, dy) = (x as f32 - 60.0, y as f32 - 40.0);
            dx * dx / 400.0 + dy * dy / 300.0 < 1.0
        };
        let nose = |x: usize, y: usize| (36..42).contains(&x) && (38..44).contains(&y);
        let near = field(w, h, |x, y| {
            if nose(x, y) {
                0.86
            } else if head(x, y) {
                // The face nearer at the front, the hair farther at the
                // back: a slope across the head.
                0.82 - 0.004 * (x as f32 - 45.0).max(0.0)
            } else {
                0.1
            }
        });
        // The face's box: the front of the head, not the nose.
        let found = heads(&near, &[face(0.36, 0.38, 0.1, 0.16)]);
        assert_eq!(found.len(), 1);
        let held = found[0].near;
        assert!((held - 0.8).abs() < 0.03, "{held}");
        let flat = flatten(&near, &found);
        let at = |x: usize, y: usize| flat.data[y * w + x];
        for (x, y) in [(38, 40), (50, 40), (60, 28), (64, 40), (60, 50)] {
            assert!((at(x, y) - held).abs() < 0.01, "({x}, {y}): {}", at(x, y));
        }
        // Far from the head the wall is as it was.
        for (x, y) in [(2, 2), (117, 77), (115, 5)] {
            assert_eq!(at(x, y), 0.1, "({x}, {y})");
        }
        // Without a face, nothing is held.
        assert_eq!(flatten(&near, &[]), near);
    }

    /// The head's region is what is joined to the face at its depth: a
    /// second figure as near but apart from it is not held with it.
    #[test]
    fn a_head_takes_only_what_is_joined_to_it() {
        let (w, h) = (200, 100);
        let near = field(w, h, |x, y| {
            let disc = |cx: f32, cy: f32| {
                let (dx, dy) = (x as f32 - cx, y as f32 - cy);
                dx * dx + dy * dy < 225.0
            };
            if disc(50.0, 50.0) {
                0.7
            } else if disc(150.0, 50.0) {
                0.74
            } else {
                0.2
            }
        });
        let found = heads(&near, &[face(0.22, 0.42, 0.06, 0.16)]);
        let m = head_mask(&near, &found[0]);
        assert!(m[50 * w + 50] > 0.99 && m[50 * w + 44] > 0.99);
        assert_eq!(m[50 * w + 150], 0.0);
        // A face too weak or too small to count holds no head.
        let weak = Face {
            score: 0.6,
            ..face(0.3, 0.3, 0.2, 0.2)
        };
        let tiny = face(0.3, 0.3, 0.01, 0.01);
        assert!(heads(&near, &[weak, tiny]).is_empty());
    }
}
