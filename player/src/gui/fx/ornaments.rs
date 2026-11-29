//! Winter's coins: glass ornaments in the theme's colours (silver and
//! red), snowflakes among them ([`DRESS`], a dress over the coins'
//! motions: [`crate::gui::particles::Dress`]). About one coin in four is a
//! snowflake, ice white, turning slowly; the rest a glass ball on its cap
//! and loop, swinging a little as the coin would spin, lit from the top
//! left, a band of glitter round its middle and a highlight on its
//! shoulder ([`DRAW_ORNAMENT`], [`DRAW_SNOWFLAKE`]). Their stars and
//! sparkles stay as they are.

use crate::gui::particles::{Dress, Worn};

/// The snowflakes' ice white (sRGB).
pub const ICE: [f32; 3] = [0.9, 0.96, 1.0];

/// Glass ornaments in the coins' colour, a quarter of them snowflakes.
pub static DRESS: Dress = Dress {
    name: "ornaments",
    looks: &[
        Worn {
            name: "ornament",
            share: 0.75,
            rgb: None,
            // Its cap and loop over its top.
            reach: "half * 1.35 + vec2<f32>(3.0)",
            draw: "draw_ornament",
            wgsl: DRAW_ORNAMENT,
        },
        Worn {
            name: "snowflake",
            share: 0.25,
            rgb: Some(ICE),
            reach: "half * 1.2 + vec2<f32>(3.0)",
            draw: "draw_snowflake",
            wgsl: DRAW_SNOWFLAKE,
        },
    ],
};
/// How a glass ornament is drawn, in WGSL (its look in [`DRESS`]).
pub const DRAW_ORNAMENT: &str = r"
// A glass ornament: a ball in its colour hanging from a cap and a loop,
// swinging a little as `turn` goes round, lit from the top left (its
// shading, a highlight on its shoulder, its rim darker), a band of
// glitter round its middle, a dark outline so it reads on any cover;
// over, its highlight a little light too.
fn draw_ornament(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let s = max(half.x, 1.0);
    let swing = 0.3 * sin(turn * 0.5);
    let cs = cos(swing);
    let sn = sin(swing);
    let l0 = (p - c) / s;
    let l = vec2<f32>(cs * l0.x + sn * l0.y, -sn * l0.x + cs * l0.y);
    let ball = length(l0) - 0.82;
    let cap = round_box(l - vec2<f32>(0.0, -0.9), vec2<f32>(0.2, 0.12), 0.04);
    let hook = abs(length(l - vec2<f32>(0.0, -1.12)) - 0.09) - 0.03;
    let metal = min(cap, hook);
    let on_ball = clamp(0.5 - ball * s, 0.0, 1.0);
    let on_cap = clamp(0.5 - metal * s, 0.0, 1.0);
    // The glass, a sphere lit from the top left.
    let n = l0 / 0.82;
    let z = sqrt(max(1.0 - dot(n, n), 0.0));
    let lit = max(dot(vec3<f32>(n, z), vec3<f32>(-0.45, -0.6, 0.66)), 0.0);
    let h = n - vec2<f32>(-0.38, -0.42);
    let spec = exp(max(-dot(h, h) / 0.02, -40.0));
    var col = look.rgb * (0.22 + 0.9 * lit) + vec3<f32>(spec * 0.9);
    let band = 1.0 - smoothstep(0.04, 0.08, abs(l.y - 0.08));
    col = mix(col, vec3<f32>(1.0, 0.95, 0.82) * (0.55 + 0.45 * lit), band * 0.55 * on_ball);
    col = col * (1.0 - 0.4 * smoothstep(-2.0, 0.0, ball * s));
    let metal_col = vec3<f32>(0.86, 0.8, 0.6) * (0.6 + 0.5 * clamp(0.5 - l.x * 2.0, 0.0, 1.0));
    let a_cap = on_cap * look.a;
    let a_ball = on_ball * look.a * (1.0 - on_cap);
    let shine = vec3<f32>(1.0, 0.97, 0.9) * spec * 0.4 * a_ball;
    return vec4<f32>(out_rgb(metal_col) * a_cap + out_rgb(col) * a_ball + out_rgb(shine), a_cap + a_ball);
}
";

/// How a snowflake is drawn, in WGSL (its look in [`DRESS`]).
pub const DRAW_SNOWFLAKE: &str = r"
// A twig of a snowflake: how far `p` is from the line `a` to `b`.
fn snowflake_twig(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}

// A snowflake: six arms from a little hub, two pairs of twigs off each,
// turning slowly with `turn`, in its colour, a soft glow off its arms;
// over, the glow light.
fn draw_snowflake(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let s = max(half.x, 1.0);
    let a0 = turn * 0.3;
    let l0 = (p - c) / s;
    let l = vec2<f32>(cos(a0) * l0.x + sin(a0) * l0.y, -sin(a0) * l0.x + cos(a0) * l0.y);
    let r = length(l);
    // Into one arm's half: the arm along x, the twigs above it.
    let sector = 1.0471976;
    var an = 0.0;
    if r > 1e-4 {
        an = atan2(l.y, l.x);
    }
    an = abs(an - sector * floor(an / sector + 0.5));
    let q = vec2<f32>(cos(an), sin(an)) * r;
    let arm = snowflake_twig(q, vec2<f32>(0.0), vec2<f32>(0.92, 0.0));
    let twig1 = snowflake_twig(q, vec2<f32>(0.45, 0.0), vec2<f32>(0.62, 0.28));
    let twig2 = snowflake_twig(q, vec2<f32>(0.7, 0.0), vec2<f32>(0.82, 0.18));
    let d = min(min(arm, min(twig1, twig2)) - 0.07, r - 0.17);
    let on = clamp(0.5 - d * s, 0.0, 1.0);
    let glow = exp(-max(d, 0.0) * 9.0) * 0.3;
    let col = look.rgb * (0.85 + 0.15 * (1.0 - r));
    let a = on * look.a;
    return vec4<f32>(out_rgb(col) * a + out_rgb(look.rgb) * glow * look.a * (1.0 - on), a);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::fx::{coins, jackpot};
    use crate::gui::particles::{sprite, Look, Spray, QUADS};

    /// Coins in the ornaments' dress move as the coins do (where, how
    /// large, how much, how turned); each coin an ornament in its colour
    /// or a snowflake in ice, its sparkles and stars as they were; some of
    /// each.
    #[test]
    fn the_ornaments_move_as_the_coins_and_some_are_snowflakes() {
        let mut coins = vec![
            coins::coin_fountain((800.0, 600.0), 30.0, 10.0, 77),
            coins::coin_burst(1600.0, 1000.0, 30.0, 10.0, 41),
            coins::coin_flick((500.0, 400.0), 14.0, 10.0, 7),
            jackpot::jackpot((900.0, 70.0), 30.0, 10.0, 777),
        ];
        coins.extend(coins::coin_rain(1600.0, 1000.0, 30.0, 10.0, 5));
        let (mut flakes, mut balls) = (0, 0);
        for c in &coins {
            let o = Spray {
                dress: DRESS.code(),
                rgb: [0.86, 0.08, 0.1],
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
                    let moved = |p: &crate::gui::particles::Sprite| (p.at, p.half, p.alpha, p.turn);
                    assert_eq!(moved(&a), moved(&b));
                    match b.look {
                        Look::Dressed(d, i) => {
                            assert_eq!(d, DRESS.code());
                            match DRESS.looks[usize::from(i)].name {
                                "snowflake" => {
                                    assert_eq!(b.rgb, ICE);
                                    flakes += 1;
                                }
                                _ => balls += 1,
                            }
                        }
                        other => assert_eq!(other, a.look),
                    }
                    assert!(!matches!(b.look, Look::Gold | Look::Coin));
                }
            }
        }
        assert!(flakes > 50 && balls > 3 * flakes / 2, "{flakes} {balls}");
    }
}
