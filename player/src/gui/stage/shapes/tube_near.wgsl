// A tube's nearest point (`snake.rs`: `nearest` is its reference on the
// processor), over the points `path_point` gives: the stage's path
// buffer, or the shader check's samples. Each point is its place across
// and down, then how far along the line it lies (its arc length, as
// `Snake::put` puts it).
fn tube_near(p: vec2<f32>, first: u32, n: u32, reach: f32) -> vec4<f32> {
    var best = vec4<f32>(1e9, p.x, 1e9, 0.0);
    if n < 2u {
        return best;
    }
    // Which way its points run across: 1 rising, -1 falling (a word on a
    // lane running right to left); its places taken that way.
    let dir = select(1.0, -1.0, path_point(first + n - 1u).x < path_point(first).x);
    let x = dir * p.x;
    // The first point not before the reach (a binary search), and the
    // piece before it.
    var lo = 0u;
    var hi = n;
    loop {
        if lo >= hi {
            break;
        }
        let m = (lo + hi) / 2u;
        if dir * path_point(first + m).x < x - reach {
            lo = m + 1u;
        } else {
            hi = m;
        }
    }
    var i = max(lo, 1u) - 1u;
    loop {
        if i + 1u >= n {
            break;
        }
        let pa4 = path_point(first + i);
        let a = pa4.xy;
        if dir * a.x > x + reach {
            break;
        }
        let b = path_point(first + i + 1u).xy;
        let ba = b - a;
        let pa = p - a;
        let h = dot(pa, ba) / max(dot(ba, ba), 1e-6);
        let q = pa - ba * clamp(h, 0.0, 1.0);
        let d = length(q);
        if d < best.x {
            var lo_h = 0.0;
            var hi_h = 1.0;
            if i == 0u {
                lo_h = -3.4e38;
            }
            if i + 2u == n {
                hi_h = 3.4e38;
            }
            let hh = clamp(h, lo_h, hi_h);
            let along = a.x + ba.x * hh;
            // Below the line positive, whichever way it runs.
            var side = d;
            if dir * (ba.x * pa.y - ba.y * pa.x) < 0.0 {
                side = -d;
            }
            best = vec4<f32>(d, along, side, pa4.z + length(ba) * hh);
        }
        i = i + 1u;
    }
    return best;
}
