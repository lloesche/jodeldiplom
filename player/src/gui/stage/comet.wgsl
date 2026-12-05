// The singer's comet tail's light (`stage/comet.rs`), one quad over the
// whole fan: each pixel finds the nearest point of the path the voice took
// (a short polyline among `paths`, oldest first, its x rising), how far
// back along it that is (`s`, 0 at the head, 1 at the fan's far end) and
// how far across; from those the warm fan (a spearhead widening as it
// goes, streaked lengthwise, fading back), the short neck by the head and
// the cooler second tail running straight back. Light only, added: no
// cover, no outline. Its numbers (`COMET_*`) come before it.

// A soft falloff, `t` a share of its reach: 1 on its line, none past 1.
fn comet_soft(t: f32) -> f32 {
    return exp(-min(3.0 * t * t, 40.0)) * (1.0 - smoothstep(0.85, 1.0, t));
}

// Streak `k` fully twisted, `s` of the way back, the twist turned `spin`:
// where across (a share of the fan's half width) and how far in front (1)
// or behind (-1); a helix, or (`braid`) a three-way braid of plied pairs.
// As `Twist::strand`.
fn comet_strand(k: u32, s: f32, spin: f32, braid: bool) -> vec2<f32> {
    let along = COMET_TAU * COMET_TURNS * s - spin;
    if braid {
        let a = COMET_TAU * f32(k / 2u) / COMET_BRAID_STRANDS + along;
        let ply = select(-1.0, 1.0, k % 2u == 0u);
        let plied = ply * COMET_BRAID_PLY * cos(COMET_BRAID_PLY_TURNS * a);
        return vec2<f32>(COMET_BRAID_RADIUS * sin(a) + plied, sin(2.0 * a));
    }
    let a = COMET_TAU * f32(k) / f32(COMET_RAY_COUNT) + along;
    return vec2<f32>(COMET_HELIX_RADIUS * sin(a), cos(a));
}

// The fan at `p`: `shape` its first point among `paths`, how many, a
// pill's height and the fan's length (pixels); `uv.xy` the head, `uv.z`
// the twist's kind (1: the braid); `strain` how many times as wide and as
// long as at no rung, how much it twists and how far the twist has turned;
// `color` its warm light (alpha: how much of it shows), `color2` the cool
// tail's.
fn comet_fan(o: Out, p: vec2<f32>) -> vec4<f32> {
    let first = u32(o.shape.x);
    let n = min(u32(o.shape.y), COMET_POINTS);
    if n < 2u {
        return vec4<f32>(0.0);
    }
    let pill = o.shape.z;
    let fan_len = max(o.shape.w, 1.0);
    // The segment under `p` across: the last point at or left of it, by
    // halving (the path runs left to right).
    var lo = 0u;
    var hi = n - 1u;
    for (var k = 0u; k < COMET_SEARCH; k = k + 1u) {
        if hi - lo <= 1u {
            break;
        }
        let mid = (lo + hi) / 2u;
        if path_point(first + mid).x <= p.x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    // The nearest point among the segments round it.
    var best = 1e20;
    var s = 1.0;
    var side = 1.0;
    for (var k = 0; k <= 2 * COMET_WINDOW; k = k + 1) {
        let j = i32(lo) - COMET_WINDOW + k;
        if j < 0 || j > i32(n) - 2 {
            continue;
        }
        let a = path_point(first + u32(j));
        let b = path_point(first + u32(j) + 1u);
        let ab = b.xy - a.xy;
        let ap = p - a.xy;
        let h = clamp(dot(ap, ab) / max(dot(ab, ab), 1e-4), 0.0, 1.0);
        let q = ap - ab * h;
        let d = dot(q, q);
        if d < best {
            best = d;
            s = mix(a.z, b.z, h);
            side = select(-1.0, 1.0, ab.x * ap.y - ab.y * ap.x >= 0.0);
        }
    }
    let dist = sqrt(best);
    let across = side * dist;
    let s1 = clamp(s, 0.0, 1.0);
    let fade = pow(1.0 - s1, COMET_FADE);
    // The warm fan: a soft body and the streaks down it, as wide as the
    // spearhead is there.
    let widen = o.strain.x;
    let wide = pill * widen * (COMET_FAN_NEAR + (COMET_FAN_FAR - COMET_FAN_NEAR) * s1);
    let body = COMET_BODY * comet_soft(dist / (wide * COMET_SPREAD));
    let u = across / wide;
    let width = max(COMET_RAY_WIDTH, COMET_RAY_LEAST * pill / wide);
    let twist = o.strain.z;
    let braid = o.uv.z > 0.5;
    var rays = COMET_RAYS;
    var strong = COMET_RAY_STRONG;
    var streaks = 0.0;
    for (var k = 0u; k < COMET_RAY_COUNT; k = k + 1u) {
        // Straight below the top rung; at it, twisted round the middle,
        // brighter and thicker in front, dimmer and thinner behind.
        var place = rays[k];
        var bright = 1.0;
        var thick = 1.0;
        if twist > 0.0 {
            let strand = comet_strand(k, s1, o.strain.w, braid);
            place = mix(rays[k], strand.x, twist);
            bright = 1.0 + COMET_DEPTH_LIGHT * strand.y * twist;
            thick = 1.0 + COMET_DEPTH_WIDTH * strand.y * twist;
        }
        let e = (u - place) / (width * thick);
        streaks = streaks + strong[k] * bright * exp(-min(e * e, 40.0));
    }
    var warm = (body + COMET_RAY_LIGHT * streaks) * fade;
    // The neck: brighter, small, round the head (as long however long
    // the tail).
    let neck = s1 * o.strain.y / COMET_NECK;
    if neck < 1.0 {
        warm = warm + COMET_NECK_LIGHT * (1.0 - neck) * comet_soft(dist / (COMET_NECK_REACH * pill));
    }
    // The cool tail: straight back from the head, drifting below.
    let head = o.uv.xy;
    let c = clamp((head.x - p.x) / (fan_len * COMET_COOL), 0.0, 1.0);
    let core = vec2<f32>(min(p.x, head.x), head.y + COMET_COOL_DROP * pill * c * c);
    let reach = pill * (COMET_COOL_NEAR + (COMET_COOL_FAR - COMET_COOL_NEAR) * c);
    let cool = COMET_COOL_LIGHT * pow(1.0 - c, COMET_FADE) * comet_soft(length(p - core) / reach);
    let shown = o.color.a;
    let light = out_rgb(o.color.rgb) * min(warm, COMET_MOST) + out_rgb(o.color2.rgb) * min(cool, COMET_MOST);
    return vec4<f32>(light * shown, 0.0);
}
