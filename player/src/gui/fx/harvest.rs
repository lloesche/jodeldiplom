//! Fall's coins, the harvest ([`DRESS`], a dress over the coins' motions:
//! [`crate::gui::particles::Dress`]): wherever a gold coin would fly (the
//! fountain, the rain, the flicks, a jackpot), an acorn, a chestnut or a
//! golden leaf, a third of each, tumbling as the coin would spin (its
//! `turn`), each drawn solid with a dark outline so it reads on any cover
//! ([`DRAW_ACORN`], [`DRAW_CHESTNUT`], [`DRAW_LEAF`]; the leaf in the
//! coins' colour, Fall's golds and ambers). Their stars and sparkles stay
//! as they are.

use crate::gui::backdrop::leaves::leaf_outline_wgsl;
use crate::gui::particles::{Dress, Worn};

/// Acorns, chestnuts and golden leaves, a third each.
pub static DRESS: Dress = Dress {
    name: "harvest",
    looks: &[
        Worn {
            name: "acorn",
            share: 0.34,
            rgb: None,
            reach: "half * 1.05 + vec2<f32>(3.0)",
            draw: "draw_acorn",
            wgsl: DRAW_ACORN,
        },
        Worn {
            name: "chestnut",
            share: 0.33,
            rgb: None,
            reach: "half * 1.05 + vec2<f32>(3.0)",
            draw: "draw_chestnut",
            wgsl: DRAW_CHESTNUT,
        },
        Worn {
            name: "leaf",
            share: 0.33,
            rgb: None,
            // Its stalk reaches past its blade.
            reach: "half * 1.6 + vec2<f32>(3.0)",
            draw: "draw_goldleaf",
            wgsl: DRAW_LEAF,
        },
    ],
};

/// How an acorn is drawn, in WGSL (its look in [`DRESS`]), with what the
/// chestnut and the leaf share (`harvest_turn`, `harvest_out`).
pub const DRAW_ACORN: &str = r"
// `p` from `c` in units of `s`, turned back by `turn`.
fn harvest_turn(p: vec2<f32>, c: vec2<f32>, s: f32, turn: f32) -> vec2<f32> {
    let q = (p - c) / s;
    let sn = sin(turn);
    let cs = cos(turn);
    return vec2<f32>(cs * q.x + sn * q.y, -sn * q.x + cs * q.y);
}

// `col` over what is under it where a shape `d` outside (in units of `s`)
// covers, `look.a` of it, darkened towards its edge so it reads on any
// cover.
fn harvest_out(col: vec3<f32>, d: f32, s: f32, look: vec4<f32>) -> vec4<f32> {
    let cover = clamp(0.5 - d * s, 0.0, 1.0) * look.a;
    let c = col * (1.0 - 0.5 * smoothstep(-2.2, 0.0, d * s));
    return vec4<f32>(out_rgb(c) * cover, cover);
}

// An acorn tumbling (`turn`): its nut smooth and glossy, lit from the top
// left, under a scaly cap and its stalk; over.
fn draw_acorn(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let s = max(half.x, 1.0);
    let l = harvest_turn(p, c, s, turn);
    let nut = length((l - vec2<f32>(0.0, 0.18)) / vec2<f32>(0.62, 0.78)) - 1.0;
    let cap = max(length((l - vec2<f32>(0.0, -0.28)) / vec2<f32>(0.78, 0.5)) - 1.0, l.y - 0.02);
    let stalk = max(abs(l.x - 0.04) - 0.07, abs(l.y + 0.86) - 0.14);
    let d = min(min(nut * 0.6, cap * 0.45), stalk);
    if d * s > 1.0 {
        return vec4<f32>(0.0);
    }
    let lit = clamp(0.75 - 0.35 * (l.x + l.y), 0.4, 1.2);
    var col = vec3<f32>(0.66, 0.42, 0.16) * lit;
    let gl = l - vec2<f32>(-0.22, 0.05);
    let gloss = exp(max(-dot(gl, gl) * 14.0, -40.0)) * 0.35;
    col = col + vec3<f32>(gloss);
    let tip = smoothstep(0.75, 0.95, l.y);
    col = mix(col, vec3<f32>(0.35, 0.2, 0.08), tip);
    if cap * 0.45 <= nut * 0.6 && cap * 0.45 <= stalk {
        let scale = 0.5 + 0.5 * sin(l.x * 26.0 + sin(l.y * 22.0) * 1.5) * sin(l.y * 24.0);
        col = vec3<f32>(0.36, 0.25, 0.13) * (0.75 + 0.3 * scale) * lit;
    }
    if stalk < cap * 0.45 && stalk < nut * 0.6 {
        col = vec3<f32>(0.3, 0.2, 0.1);
    }
    return harvest_out(col, d, s, look);
}
";

/// How a chestnut is drawn, in WGSL (its look in [`DRESS`]; its helpers
/// [`DRAW_ACORN`]'s).
pub const DRAW_CHESTNUT: &str = r"
// A chestnut tumbling (`turn`): a fat drop of glossy mahogany, its
// streaks, a pale scar across its base and a little tuft at its tip;
// over.
fn draw_chestnut(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let s = max(half.x, 1.0);
    let l = harvest_turn(p, c, s, turn);
    let w = 0.86 - 0.22 * clamp(-l.y, 0.0, 1.0);
    let body = length(vec2<f32>(l.x / w, (l.y - 0.05) / 0.86)) - 1.0;
    let tuft = max(abs(l.x) - 0.06, abs(l.y + 0.92) - 0.1);
    let d = min(body * 0.75, tuft);
    if d * s > 1.0 {
        return vec4<f32>(0.0);
    }
    let lit = clamp(0.8 - 0.3 * (l.x + l.y), 0.45, 1.2);
    let streak = 0.9 + 0.1 * sin(l.x * 18.0 + l.y * 4.0);
    var col = vec3<f32>(0.42, 0.16, 0.07) * lit * streak;
    let g = l - vec2<f32>(-0.3, -0.25);
    col = col + vec3<f32>(1.0, 0.85, 0.7) * exp(max(-dot(g, g) * 18.0, -40.0)) * 0.45;
    let scar = smoothstep(0.55, 0.65, l.y);
    col = mix(col, vec3<f32>(0.78, 0.64, 0.44), scar);
    if tuft < body * 0.75 {
        col = vec3<f32>(0.6, 0.5, 0.34);
    }
    return harvest_out(col, d, s, look);
}
";

/// How a golden leaf is drawn, in WGSL (its look in [`DRESS`]; its helpers
/// [`DRAW_ACORN`]'s), its outline the backdrop's leaves'
/// (`fall_leaf_outline`: [`crate::gui::backdrop::leaves`]).
pub const DRAW_LEAF: &str = concat!(
    leaf_outline_wgsl!(),
    r"
// A golden leaf (in `look.rgb`) tumbling (`turn`: turning round and
// flipping over, its back paler): pointed at both ends, its midrib and
// veins darker, its stalk; over.
fn draw_goldleaf(p: vec2<f32>, c: vec2<f32>, half: vec2<f32>, turn: f32, look: vec4<f32>) -> vec4<f32> {
    let s = max(half.x, 1.0) * 1.2;
    var l = harvest_turn(p, c, s, turn * 0.6);
    let flip = cos(turn * 0.9);
    l = vec2<f32>(l.x / max(abs(flip), 0.3), l.y);
    let d = fall_leaf_outline(l).x * max(abs(flip), 0.3);
    if d * s > 1.0 {
        return vec4<f32>(0.0);
    }
    var col = look.rgb;
    if flip < 0.0 {
        col = mix(col, vec3<f32>(0.85, 0.72, 0.48), 0.4);
    }
    let rib = (1.0 - smoothstep(0.0, 0.04, abs(l.y))) * 0.35;
    let veins = (1.0 - smoothstep(0.0, 0.05, abs(fract(l.x * 2.5 + abs(l.y) * 2.0) - 0.5) * 0.4)) * 0.15;
    col = col * (0.8 + 0.2 * abs(flip)) * (1.0 - rib - veins);
    return harvest_out(col, d, s, look);
}
"
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gui::fx::{coins, jackpot};
    use crate::gui::particles::{sprite, Look, Spray, Sprite, QUADS};

    /// Coins in the harvest's dress move as the coins do (where, how large,
    /// how much, how turned); each coin an acorn, a chestnut or a leaf,
    /// about a third each, its sparkles and stars as they were.
    #[test]
    fn the_harvest_moves_as_the_coins_a_third_of_each() {
        let mut coins = vec![
            coins::coin_fountain((800.0, 600.0), 30.0, 10.0, 77),
            coins::coin_burst(1600.0, 1000.0, 30.0, 10.0, 41),
            coins::coin_flick((500.0, 400.0), 14.0, 10.0, 7),
            jackpot::jackpot((900.0, 70.0), 30.0, 10.0, 777),
        ];
        coins.extend(coins::coin_rain(1600.0, 1000.0, 30.0, 10.0, 5));
        let mut each = [0usize; 3];
        for c in &coins {
            let h = Spray {
                dress: DRESS.code(),
                ..*c
            };
            assert_ne!(h.dress, 0);
            for k in 0..60 {
                let t = 10.0 + k as f32 * 0.05;
                for q in 0..QUADS {
                    let (a, b) = (sprite(c, q, t), sprite(&h, q, t));
                    assert_eq!(a.is_some(), b.is_some(), "{:?} {q} {t}", c.kind);
                    let (Some(a), Some(b)) = (a, b) else {
                        continue;
                    };
                    let moved = |p: &Sprite| (p.at, p.half, p.alpha, p.turn, p.rgb);
                    assert_eq!(moved(&a), moved(&b));
                    match b.look {
                        Look::Dressed(d, i) => {
                            assert_eq!(d, DRESS.code());
                            each[usize::from(i)] += 1;
                        }
                        other => assert_eq!(other, a.look),
                    }
                }
            }
        }
        let all: usize = each.iter().sum();
        assert!(each.iter().all(|&n| 4 * n > all), "{each:?}");
    }
}
