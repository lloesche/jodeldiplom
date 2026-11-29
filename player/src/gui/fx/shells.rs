//! Summer's coins: scallop shells in the theme's colours and starfish
//! among them ([`DRESS`], a dress over the coins' motions:
//! [`crate::gui::particles::Dress`]). Half the coins are a scallop shell, a
//! fan of ribs from its hinge, its rim scalloped, two little ears at the
//! hinge, growth lines across the ribs, lit from the top left
//! ([`DRAW_SHELL`]); the other half a starfish in coral, five plump arms,
//! its middle raised, rows of pale dots along its arms ([`DRAW_STARFISH`]).
//! Each tumbles (a third of the coin's spin), flips as a coin would
//! (narrowing as it turns edge on) and has a dark rim so it reads on any
//! picture: over the frame. Their stars and sparkles stay as they are.

use crate::gui::particles::{Dress, Worn};

/// The starfish's coral (sRGB).
pub const CORAL: [f32; 3] = [1.0, 0.5, 0.28];

/// Seashells in the coins' colour, half of them starfish in coral.
pub static DRESS: Dress = Dress {
    name: "shells",
    looks: &[
        Worn {
            name: "shell",
            share: 0.5,
            rgb: None,
            // Its fan reaches past its radius.
            reach: "half * 1.6 + vec2<f32>(3.0)",
            draw: "draw_shell",
            wgsl: DRAW_SHELL,
        },
        Worn {
            name: "starfish",
            share: 0.5,
            rgb: Some(CORAL),
            reach: "half * 1.3 + vec2<f32>(3.0)",
            draw: "draw_starfish",
            wgsl: DRAW_STARFISH,
        },
    ],
};

/// How a scallop shell is drawn, in WGSL (its look in [`DRESS`]), with
/// what it shares with a starfish ([`DRAW_STARFISH`]): `shell_frame`,
/// `shell_over`.
pub const DRAW_SHELL: &str = r"
// Pixel `p` of a shape at `c` (`half.x` its radius) spinning by `turn`, in
// its own units: tumbling slowly round (a third of the spin), narrowing as
// it flips edge on (the spin's own); `z` how wide it is (at least a
// tenth).
fn shell_frame(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32) -> vec3<f32> {
    let s = max(half.x, 1.0);
    let a = turn * 0.33;
    let ca = cos(a);
    let sa = sin(a);
    let q = (p - c) / s;
    let w = max(abs(cos(turn * 0.5)), 0.1);
    let l = vec2<f32>((ca * q.x + sa * q.y) / w, -sa * q.x + ca * q.y);
    return vec3<f32>(l, w);
}

// `col` covering what `d` (pixels outside, negative in) says, a dark rim
// round it so it reads on any picture, `a` shown: premultiplied.
fn shell_over(col: vec3<f32>, d: f32, a: f32) -> vec4<f32> {
    let cover = clamp(0.5 - d, 0.0, 1.0) * a;
    let rimmed = col * (1.0 - 0.45 * smoothstep(-2.2, 0.0, d));
    return vec4<f32>(out_rgb(min(rimmed, vec3<f32>(1.0))) * cover, cover);
}

// A scallop shell tumbling (`turn` its coin's spin), in `look.rgb`: a fan
// of ribs from its hinge at the bottom, its rim scalloped, two little ears
// at the hinge, growth lines across the ribs, lit from the top left; over.
fn draw_shell(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let f = shell_frame(p, c, half, turn);
    let l = f.xy;
    let px = max(half.x, 1.0) * f.z;
    let rel = l - vec2<f32>(0.0, 0.62);
    let rr = length(rel);
    let ang = atan2(rel.x, -rel.y);
    let rim = 1.4 + 0.05 * cos(ang * 16.0);
    let fan = max(rr - rim, (abs(ang) - 0.95) * rr);
    let ears = round_box(l - vec2<f32>(0.0, 0.56), vec2<f32>(0.34, 0.1), 0.04);
    let d = min(fan, ears) * px;
    if d > 1.0 {
        return vec4<f32>(0.0);
    }
    let ribs = 0.5 + 0.5 * cos(ang * 16.0);
    var tone = 0.74 + 0.2 * ribs + 0.05 * sin(rr * 22.0);
    tone = tone + 0.16 * (-l.x * 0.45 - l.y * 0.8);
    tone = tone * (0.8 + 0.2 * smoothstep(0.1, 0.6, rr));
    return shell_over(look.rgb * tone, d, look.a);
}
";

/// How a starfish is drawn, in WGSL (its look in [`DRESS`]; its frame and
/// rim [`DRAW_SHELL`]'s).
pub const DRAW_STARFISH: &str = r"
// A starfish tumbling (`turn` its coin's spin): five plump arms in
// `look.rgb`, its middle raised and lit from the top left, rows of
// pale dots along its arms; over.
fn draw_starfish(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let f = shell_frame(p, c, half, turn);
    let l = f.xy;
    let px = max(half.x, 1.0) * f.z;
    let rr = length(l);
    let k = 0.5 + 0.5 * cos(5.0 * atan2(l.x, -l.y));
    let reach = 0.36 + 0.7 * k * k;
    let d = (rr - reach) * 0.55 * px;
    if d > 1.0 {
        return vec4<f32>(0.0);
    }
    let body = look.rgb;
    var tone = 0.78 + 0.3 * (1.0 - smoothstep(0.0, 0.5, rr)) + 0.14 * (-l.x * 0.45 - l.y * 0.8);
    tone = tone * (0.75 + 0.25 * k);
    let row = abs(fract(rr * 6.5) - 0.5);
    let dots = (1.0 - smoothstep(0.1, 0.22, row)) * smoothstep(0.82, 0.95, k) * smoothstep(0.2, 0.3, rr);
    let col = mix(body * tone, vec3<f32>(1.0, 0.9, 0.75), dots * 0.55);
    return shell_over(col, d, look.a);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::fx::{coins, jackpot};
    use crate::gui::particles::{sprite, Look, Spray, QUADS};

    /// Coins in the shells' dress move as the coins do (where, how large,
    /// how much, how turned); each coin a shell in its colour or a starfish
    /// in coral, about half each, its sparkles and stars as they were.
    #[test]
    fn the_coins_are_shells_and_starfish_where_the_coins_would_be() {
        let mut coins = vec![
            coins::coin_fountain((800.0, 600.0), 30.0, 10.0, 77),
            coins::coin_burst(1600.0, 1000.0, 30.0, 10.0, 41),
            coins::coin_flick((500.0, 400.0), 14.0, 10.0, 7),
            jackpot::jackpot((900.0, 70.0), 30.0, 10.0, 777),
        ];
        coins.extend(coins::coin_rain(1600.0, 1000.0, 30.0, 10.0, 5));
        let (mut stars, mut shells) = (0, 0);
        for c in &coins {
            let o = Spray {
                dress: DRESS.code(),
                rgb: [1.0, 0.8, 0.64],
                ..*c
            };
            for k in 0..60 {
                let t = 10.0 + k as f32 * 0.05;
                for q in 0..QUADS {
                    let (a, b) = (sprite(c, q, t), sprite(&o, q, t));
                    assert_eq!(a.is_some(), b.is_some(), "{:?} {q} {t}", c.kind);
                    let (Some(a), Some(b)) = (a, b) else {
                        continue;
                    };
                    let moved = |p: &crate::gui::particles::Sprite| (p.at, p.half, p.alpha, p.turn);
                    assert_eq!(moved(&a), moved(&b));
                    match b.look {
                        Look::Dressed(d, i) => {
                            assert_eq!(d, DRESS.code());
                            match DRESS.looks[usize::from(i)].name {
                                "starfish" => {
                                    assert_eq!(b.rgb, CORAL);
                                    stars += 1;
                                }
                                _ => shells += 1,
                            }
                        }
                        other => assert_eq!(other, a.look),
                    }
                    assert!(!matches!(b.look, Look::Gold | Look::Coin));
                }
            }
        }
        assert!(stars > 100 && shells > 100, "{stars} {shells}");
        assert!(stars < 2 * shells && shells < 2 * stars, "{stars} {shells}");
    }
}
