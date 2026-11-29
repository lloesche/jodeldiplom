//! Spring's coins: pastel eggs and blossoms ([`DRESS`], a dress over the
//! coins' motions: [`crate::gui::particles::Dress`]). About half the coins
//! are painted eggs in the spray's pastel (the theme's coins' colours,
//! [`PASTELS`]), tumbling over as the coin would spin, a white zigzag band
//! round the middle between two thin stripes, dots above and below; the
//! rest blossoms, pinkish white, five round petals round a yellow heart,
//! turning ([`DRAW_EGG`], [`DRAW_BLOSSOM`]). Their stars and sparkles stay
//! as they are.

use crate::gui::particles::{Dress, Worn};
use crate::gui::stage::palette::Rgb;

/// The pastels the coins come in (sRGB), a spray's one by its seed:
/// blossom pink, sky, mint, buttercup, lilac.
pub const PASTELS: [Rgb; 5] = [
    [1.0, 0.76, 0.86],
    [0.72, 0.88, 1.0],
    [0.76, 1.0, 0.8],
    [1.0, 0.94, 0.62],
    [0.86, 0.76, 1.0],
];

/// A blossom's pinkish white (sRGB).
pub const BLOSSOM: Rgb = [1.0, 0.86, 0.92];

/// Pastel eggs in the coins' colour, about half of them blossoms.
pub static DRESS: Dress = Dress {
    name: "eggs",
    looks: &[
        Worn {
            name: "egg",
            share: 0.55,
            rgb: None,
            reach: "half * 1.1 + vec2<f32>(2.0)",
            draw: "draw_egg",
            wgsl: DRAW_EGG,
        },
        Worn {
            name: "blossom",
            share: 0.45,
            rgb: Some(BLOSSOM),
            reach: "half * 1.05 + vec2<f32>(2.0)",
            draw: "draw_blossom",
            wgsl: DRAW_BLOSSOM,
        },
    ],
};

/// How an egg is drawn, in WGSL (its look in [`DRESS`]).
pub const DRAW_EGG: &str = r"
// A painted egg tumbling over (`turn` its spin, a third of it over and
// over, its width breathing as it rolls): its shell narrower at the top,
// a white zigzag band round its middle between two thin stripes, dots
// above and below, lit from the top left, a dark outline so it reads on
// any cover; over.
fn draw_egg(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let s = max(half.x, 1.0);
    let a = turn * 0.35;
    let sn = sin(a);
    let cs = cos(a);
    let d0 = (p - c) / s;
    let roll = 0.8 + 0.2 * abs(cos(turn));
    let l = vec2<f32>((cs * d0.x + sn * d0.y) / roll, -sn * d0.x + cs * d0.y);
    let w = 0.7 * (1.0 + 0.17 * l.y);
    let d = (length(vec2<f32>(l.x / w, l.y)) - 1.0) * 0.7 * s * roll;
    let cover = clamp(0.5 - d, 0.0, 1.0);
    let zig = l.y - 0.13 * (abs(fract(l.x * 2.6 + 0.25) * 2.0 - 1.0) - 0.5);
    let band = 1.0 - smoothstep(0.07, 0.1, abs(zig));
    let stripe = 1.0 - smoothstep(0.025, 0.045, abs(abs(l.y) - 0.26));
    let g = vec2<f32>(fract(l.x * 3.2 + 0.5) - 0.5, fract(l.y * 3.2 + 0.2) - 0.5);
    let dots = (1.0 - smoothstep(0.12, 0.17, length(g))) * smoothstep(0.32, 0.36, abs(l.y));
    let deep = look.rgb * vec3<f32>(0.7, 0.66, 0.78);
    var col = mix(look.rgb, vec3<f32>(1.0), band * 0.9);
    col = mix(col, deep, max(stripe, dots));
    let shade = 0.82 + 0.3 * (-l.x * 0.45 - l.y * 0.55);
    let h = l - vec2<f32>(-0.28, -0.45);
    let hl = exp(-min(dot(h, h) / 0.02, 40.0)) * 0.45;
    col = col * shade + vec3<f32>(hl);
    col = col * (1.0 - 0.45 * smoothstep(-2.2, 0.0, d));
    let o = cover * look.a;
    return vec4<f32>(out_rgb(col) * o, o);
}
";

/// How a blossom is drawn, in WGSL (its look in [`DRESS`]).
pub const DRAW_BLOSSOM: &str = r"
// A blossom turning (`turn`, half of it): five round petals, each with a
// little notch at its tip, deeper towards the middle, round a yellow heart
// ringed with stamens, a dark outline so it reads on any cover; over.
fn draw_blossom(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let s = max(half.x, 1.0);
    let l = (p - c) / s;
    let rho = length(l);
    var th = turn * 0.5;
    if rho > 1e-4 {
        th = atan2(l.y, l.x) + turn * 0.5;
    }
    let lobe = 0.5 + 0.5 * cos(5.0 * th);
    let notch = 0.12 * pow(max(cos(5.0 * th), 0.0), 24.0);
    let edge = 0.55 + 0.42 * sqrt(lobe) - notch;
    let d = (rho - edge) * s;
    let cover = clamp(0.5 - d, 0.0, 1.0);
    var col = mix(look.rgb * vec3<f32>(0.92, 0.72, 0.82), look.rgb, smoothstep(0.1, 0.8, rho / max(edge, 0.1)));
    let heart = 1.0 - smoothstep(0.17, 0.21, rho);
    let stamens = (1.0 - smoothstep(0.03, 0.05, abs(rho - 0.27))) * (0.5 + 0.5 * cos(th * 12.0));
    col = mix(col, vec3<f32>(1.0, 0.62, 0.2), stamens * 0.7);
    col = mix(col, vec3<f32>(1.0, 0.86, 0.3), heart);
    col = col * (1.0 - 0.4 * smoothstep(-2.0, 0.0, d));
    let o = cover * look.a;
    return vec4<f32>(out_rgb(col) * o, o);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::fx::{coins, jackpot};
    use crate::gui::particles::{sprite, Look, Spray, Sprite, QUADS};

    /// Coins in the eggs' dress move as the coins do (where, how large, how
    /// much, how turned), every burst of them; each coin an egg in the
    /// spray's pastel or a blossom in its own white, its sparkles and stars
    /// as they were; some of each.
    #[test]
    fn the_coins_are_eggs_and_blossoms() {
        let mut coins = vec![
            coins::coin_fountain((800.0, 600.0), 30.0, 10.0, 77),
            coins::coin_burst(1600.0, 1000.0, 30.0, 10.0, 41),
            coins::coin_flick((500.0, 400.0), 14.0, 10.0, 7),
            jackpot::jackpot((900.0, 70.0), 30.0, 10.0, 777),
        ];
        coins.extend(coins::coin_rain(1600.0, 1000.0, 30.0, 10.0, 5));
        let (mut eggs, mut blossoms) = (0, 0);
        for c in &coins {
            let o = Spray {
                dress: DRESS.code(),
                rgb: PASTELS[1],
                ..*c
            };
            assert_ne!(o.dress, 0);
            for k in 0..60 {
                let t = 10.0 + k as f32 * 0.05;
                for q in 0..QUADS {
                    let (a, b) = (sprite(c, q, t), sprite(&o, q, t));
                    assert_eq!(a.is_some(), b.is_some(), "{:?} {q} {t}", c.kind);
                    let (Some(a), Some(b)) = (a, b) else {
                        continue;
                    };
                    let moved = |p: &Sprite| (p.at, p.half, p.alpha, p.turn);
                    assert_eq!(moved(&a), moved(&b));
                    match b.look {
                        Look::Dressed(d, i) => {
                            assert_eq!(d, DRESS.code());
                            match DRESS.looks[usize::from(i)].name {
                                "blossom" => {
                                    assert_eq!(b.rgb, BLOSSOM);
                                    blossoms += 1;
                                }
                                _ => eggs += 1,
                            }
                        }
                        other => assert_eq!(other, a.look),
                    }
                    assert!(!matches!(b.look, Look::Gold | Look::Coin));
                }
            }
        }
        assert!(eggs > 50 && blossoms > 50, "{eggs} {blossoms}");
    }
}
