//! The story scenes' shader's maths, each here twice, for the processor and
//! in WGSL ([`wgsl`]), held to each other in `crate::gui::shader_check`:
//! where a point of the window reads the picture ([`view`]) and whether
//! that is on it ([`within`]), how far its
//! depth moves it against the sway's slide ([`shift`]) and the far
//! corners' faint shade ([`vignette`]); then how the picture
//! is shown ([`finish`]): as it is, graded by the theme ([`grade`], in
//! sRGB's encoding: [`encode`], [`decode`]), the light added over it
//! rolling off softly towards white ([`shine`]), dithered. The scene fills
//! the window as [`fill`] has it (the processor's alone).

use jodel_looks::math::smoothstep;

/// How much of the light the far corners lose: faint, a game's frame, not
/// a dream's.
pub const VIGNETTE: f32 = 0.18;
/// Where the corners' shade begins and where it is whole: the distance
/// from the middle, 1 at the middle of an edge, the corners' about 1.41.
/// The edges' middles lose a few hundredths; the middle half of the
/// window each way nothing.
pub const VIGNETTE_FROM: (f32, f32) = (0.85, 1.42);
/// The middle grey the grade's contrast turns about, in sRGB's encoding.
pub const PIVOT: f32 = 0.5;

/// Where the window's point `p` (its shares) reads the picture (its
/// shares): round the `centre` seen, the window `extent` of the picture
/// at zoom 1 (its shares) made smaller by `zoom`.
pub fn view(p: [f32; 2], extent: [f32; 2], centre: [f32; 2], zoom: f32) -> [f32; 2] {
    [0, 1].map(|i| centre[i] + (p[i] - 0.5) * extent[i] / zoom.max(1e-3))
}

/// Whether the picture's point `uv` (its shares) is on it: 1 inside, 0
/// past its edge (black there: the Story tab's camera moved out sees past
/// it; the game's never does, [`super::EDGE_ROOM`]).
pub fn within(uv: [f32; 2]) -> f32 {
    f32::from(u8::from(uv.iter().all(|v| (0.0..=1.0).contains(v))))
}

/// Where the picture's point `uv` is read at nearness `near` (0 to 1):
/// moved against the sway's slide `cam` (the picture's units) the nearer
/// it is, the far the other way; never further than the slide.
pub fn shift(uv: [f32; 2], near: f32, cam: [f32; 2]) -> [f32; 2] {
    let k = (near.clamp(0.0, 1.0) - 0.5) * 2.0;
    [0, 1].map(|i| uv[i] - cam[i] * k)
}

/// How much of the light shows at the window's point (`x`, `y`, shares):
/// all of it in the middle and along most of the edges, a little less only
/// towards the far corners, falling smoothly (no ring).
pub fn vignette(x: f32, y: f32) -> f32 {
    let (dx, dy) = (x - 0.5, y - 0.5);
    let d = (dx * dx + dy * dy).sqrt() * 2.0;
    1.0 - VIGNETTE * smoothstep(VIGNETTE_FROM.0, VIGNETTE_FROM.1, d)
}

/// Where a picture filling the `window` is read: a point (shares across
/// and down) is `fit[0..2]` × it + `fit[2..4]` in the picture's units. The
/// picture fills the window, its aspect kept, the rest cut off, centred.
pub fn fill(window: (f32, f32), picture: (f32, f32)) -> [f32; 4] {
    let wa = window.0 / window.1.max(1.0);
    let pa = picture.0 / picture.1.max(1.0);
    let (sx, sy) = if wa > pa {
        (1.0, pa / wa)
    } else {
        (wa / pa, 1.0)
    };
    [sx, sy, (1.0 - sx) / 2.0, (1.0 - sy) / 2.0]
}

/// Linear light `l` (0 to 1) in sRGB's encoding.
pub fn encode(l: f32) -> f32 {
    let l = l.clamp(0.0, 1.0);
    if l <= 0.003_130_8 {
        12.92 * l
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

/// sRGB's encoding `e` (0 to 1) as linear light.
pub fn decode(e: f32) -> f32 {
    let e = e.clamp(0.0, 1.0);
    if e <= 0.040_45 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }
}

/// How bright `c` (sRGB's encoding) looks: Rec. 709's weights.
pub fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// `e` (sRGB's encoding) graded by the theme: `tint` (its tint, then how
/// much of its colour a pixel keeps) and `curve` (the contrast about
/// [`PIVOT`], then how bright; the rest unused). Its colour taken towards
/// or away from its grey, then tinted with its brightness kept, then its
/// contrast; none at all for [`crate::theme::Grade::NONE`]'s.
pub fn grade(e: [f32; 3], tint: [f32; 4], curve: [f32; 4]) -> [f32; 3] {
    let y = luma(e);
    let s = [0, 1, 2].map(|i| y + (e[i] - y) * tint[3]);
    let t = [0, 1, 2].map(|i| s[i] * tint[i]);
    let keep = y / luma(t).max(1e-4);
    [0, 1, 2].map(|i| (((t[i] * keep - PIVOT) * curve[0] + PIVOT) * curve[1]).clamp(0.0, 1.0))
}

/// `base` (linear, 0 to 1) with `added` light over it (linear, 0 or more):
/// the light at its full strength where it is little, rolling off softly
/// towards white, never past it; `base` as it is without any.
pub fn shine(base: f32, added: f32) -> f32 {
    let base = base.clamp(0.0, 1.0);
    let room = (1.0 - base).max(1e-4);
    base + room * (1.0 - (-(added.max(0.0) / room).min(40.0)).exp())
}

/// The functions above in WGSL, their constants with them.
pub fn wgsl() -> String {
    format!(
        "const VIGNETTE: f32 = {VIGNETTE:?};\nconst VIGNETTE_FROM: vec2<f32> = vec2<f32>({:?}, {:?});\nconst PIVOT: f32 = {PIVOT:?};\n{WGSL}",
        VIGNETTE_FROM.0, VIGNETTE_FROM.1
    )
}

/// How the scenes' picture is shown (`LINEAR` before it: whether the
/// target takes linear light): `finish` grades the picture `col` (linear)
/// by the theme's `tint` and `curve` ([`grade`]), adds its `lift` (a share
/// of itself) as light ([`shine`]) and dithers it by the pixel `pos` in
/// sRGB's encoding; `hash` with it.
pub const FINISH: &str = r"
fn hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(12.9898, 78.233))) * 43758.5453);
}

fn finish(col: vec3<f32>, tint: vec4<f32>, curve: vec4<f32>, pos: vec2<f32>) -> vec3<f32> {
    let base = decode3(grade(encode3(col), tint, curve));
    let lit = vec3<f32>(shine(base.r, base.r * curve.z), shine(base.g, base.g * curve.z), shine(base.b, base.b * curve.z));
    let shown = encode3(lit) + vec3<f32>((hash(pos) - 0.5) / 255.0);
    if LINEAR > 0.5 {
        return decode3(shown);
    }
    return shown;
}
";

const WGSL: &str = r"
fn shift(uv: vec2<f32>, near: f32, cam: vec2<f32>) -> vec2<f32> {
    return uv - cam * ((clamp(near, 0.0, 1.0) - 0.5) * 2.0);
}

fn vignette(x: f32, y: f32) -> f32 {
    let d = length(vec2<f32>(x - 0.5, y - 0.5)) * 2.0;
    return 1.0 - VIGNETTE * smoothstep(VIGNETTE_FROM.x, VIGNETTE_FROM.y, d);
}

fn scene_view(p: vec2<f32>, extent: vec2<f32>, centre: vec2<f32>, zoom: f32) -> vec2<f32> {
    return centre + (p - vec2<f32>(0.5)) * extent / max(zoom, 1e-3);
}

fn within(uv: vec2<f32>) -> f32 {
    return select(0.0, 1.0, all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)));
}


fn encode(l: f32) -> f32 {
    let x = clamp(l, 0.0, 1.0);
    if x <= 0.0031308 {
        return 12.92 * x;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn decode(e: f32) -> f32 {
    let x = clamp(e, 0.0, 1.0);
    if x <= 0.04045 {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn encode3(l: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(encode(l.r), encode(l.g), encode(l.b));
}

fn decode3(e: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(decode(e.r), decode(e.g), decode(e.b));
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn grade(e: vec3<f32>, tint: vec4<f32>, curve: vec4<f32>) -> vec3<f32> {
    let y = luma(e);
    let s = vec3<f32>(y) + (e - vec3<f32>(y)) * tint.w;
    let t = s * tint.rgb;
    let keep = y / max(luma(t), 1e-4);
    return clamp(((t * keep - vec3<f32>(PIVOT)) * curve.x + vec3<f32>(PIVOT)) * curve.y, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn shine(base: f32, added: f32) -> f32 {
    let b = clamp(base, 0.0, 1.0);
    let room = max(1.0 - b, 1e-4);
    return b + room * (1.0 - exp(-min(max(added, 0.0) / room, 40.0)));
}
";

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: ([f32; 4], [f32; 4]) = ([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]);

    #[test]
    fn near_layers_move_with_the_camera_and_far_ones_against_it() {
        let cam = [0.01, 0.0];
        let near = shift([0.3, 0.3], 1.0, cam);
        let far = shift([0.3, 0.3], 0.0, cam);
        assert!(near[0] < 0.3 && far[0] > 0.3);
        assert_eq!(shift([0.3, 0.3], 0.5, cam), [0.3, 0.3]);
        // Never further than the slide, whatever the nearness read.
        for n in [-3.0, 0.0, 0.3, 1.0, 7.0] {
            let s = shift([0.3, 0.3], n, cam);
            assert!((s[0] - 0.3).abs() <= 0.01 + 1e-7, "{n}: {s:?}");
        }
    }

    #[test]
    fn a_picture_fills_wide_and_tall_windows() {
        let f = fill((1600.0, 900.0), (1.0, 1.0));
        assert_eq!(f[0], 1.0);
        assert!((f[1] - 0.5625).abs() < 1e-4 && (f[3] - 0.21875).abs() < 1e-4);
        let f = fill((800.0, 1600.0), (1.0, 1.0));
        assert!((f[0] - 0.5).abs() < 1e-4 && f[1] == 1.0);
        assert!((f[2] - 0.25).abs() < 1e-4 && f[3] == 0.0);
    }

    /// The vignette is faint and only in the far corners: they lose 15 to
    /// 20 % of their light, the edges' middles 5 % or less, the middle
    /// nothing, nor anywhere in the middle half each way; it falls
    /// smoothly from the middle out (no ring).
    #[test]
    fn the_vignette_is_faint_and_only_in_the_far_corners() {
        let lost = |x: f32, y: f32| 1.0 - vignette(x, y);
        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
            assert!(
                (0.15..=0.2).contains(&lost(x, y)),
                "{x} {y}: {}",
                lost(x, y)
            );
        }
        for (x, y) in [(0.5, 0.0), (0.5, 1.0), (0.0, 0.5), (1.0, 0.5)] {
            assert!(lost(x, y) <= 0.05, "{x} {y}: {}", lost(x, y));
        }
        assert_eq!(lost(0.5, 0.5), 0.0);
        for k in 0..=50 {
            for j in 0..=50 {
                let (x, y) = (0.25 + k as f32 / 100.0, 0.25 + j as f32 / 100.0);
                assert_eq!(lost(x, y), 0.0, "{x} {y}");
            }
        }
        // Out from the middle along the diagonal: never lighter again, each
        // step a little.
        let along: Vec<f32> = (0..=100)
            .map(|k| lost(k as f32 / 200.0, k as f32 / 200.0))
            .collect();
        assert!(along.windows(2).all(|w| w[0] >= w[1] && w[0] - w[1] < 0.01));
    }
    #[test]
    fn the_window_reads_the_picture_round_what_is_seen() {
        // At zoom 1 the window's corners are the extent's.
        let e = [0.8, 1.0];
        assert_eq!(view([0.5, 0.5], e, [0.4, 0.5], 1.0), [0.4, 0.5]);
        let corner = view([0.0, 1.0], e, [0.5, 0.5], 1.0);
        assert!((corner[0] - 0.1).abs() < 1e-6 && (corner[1] - 1.0).abs() < 1e-6);
        // Zoomed in, less of it.
        let near = view([0.0, 0.0], e, [0.5, 0.5], 2.0);
        assert!((near[0] - 0.3).abs() < 1e-6 && (near[1] - 0.25).abs() < 1e-6);
        // On the picture, its edges too; past them, none.
        for uv in [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [0.3, 1.0]] {
            assert_eq!(within(uv), 1.0, "{uv:?}");
        }
        for uv in [[-0.01, 0.5], [0.5, 1.01], [1.2, -0.3]] {
            assert_eq!(within(uv), 0.0, "{uv:?}");
        }
    }

    /// sRGB's encoding there and back: every byte to itself.
    #[test]
    fn the_encoding_goes_there_and_back() {
        for b in 0..=255u8 {
            let e = f32::from(b) / 255.0;
            assert!((encode(decode(e)) - e).abs() < 1e-5, "{b}");
        }
        assert!((decode(0.5) - 0.214).abs() < 1e-3);
    }

    /// No grade: every colour as it is.
    #[test]
    fn no_grade_leaves_every_colour_as_it_is() {
        for c in [[0.0; 3], [1.0; 3], [0.9, 0.1, 0.3], [0.2, 0.6, 0.95]] {
            let g = grade(c, NONE.0, NONE.1);
            assert!((0..3).all(|i| (g[i] - c[i]).abs() < 1e-6), "{c:?} {g:?}");
        }
    }

    /// The tint keeps a colour's brightness (where nothing clips), the
    /// saturation takes it towards its grey or away, the contrast spreads
    /// it about the middle grey.
    #[test]
    fn a_grade_tints_with_the_brightness_kept_and_spreads_the_contrast() {
        let c = [0.6, 0.5, 0.4];
        let warm = grade(c, [1.2, 1.0, 0.8, 1.0], NONE.1);
        assert!((luma(warm) - luma(c)).abs() < 1e-5 && warm[0] - warm[2] > c[0] - c[2]);
        let grey = grade(c, [1.0, 1.0, 1.0, 0.0], NONE.1);
        assert!((grey[0] - grey[2]).abs() < 1e-6 && (luma(grey) - luma(c)).abs() < 1e-5);
        let spread = grade([0.3; 3], NONE.0, [1.2, 1.0, 0.0, 0.0]);
        assert!((spread[0] - 0.26).abs() < 1e-6);
        // The deepest black stays black.
        assert_eq!(
            grade([0.0; 3], [0.8, 0.9, 1.3, 0.6], [1.15, 0.9, 0.0, 0.0]),
            [0.0; 3]
        );
    }

    /// Light added: as it is where it is little, rolling off towards white,
    /// never past it; none added, the picture as it is.
    #[test]
    fn added_light_rolls_off_towards_white() {
        for b in [0.0, 0.2, 0.7, 1.0] {
            assert_eq!(shine(b, 0.0), b);
        }
        assert!((shine(0.2, 0.01) - 0.21).abs() < 1e-3);
        assert!(shine(0.9, 5.0) <= 1.0 && shine(0.9, 0.3) > 0.99);
        assert!(shine(0.9, 0.05) < 0.95);
        assert!(shine(0.5, 0.3) > shine(0.5, 0.1));
    }
}
