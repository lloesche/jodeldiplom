// The singer's tail's strand (`stage/comet.rs`, packed by `bits.rs`'s
// `strand`): a string of clay pulled back from the bead along the path
// the voice took, its middle line in the frame's path buffer (`params.y`
// where its points start, `uv.z` how many; each its place across and
// down, its share of the way from the head to the tip, its half width
// there), oldest first. Its core is lighter and warmer by the head, its
// rim darker, its glow fading back along it.
const BIT_STRAND: u32 = 6u;
// Its core's warm light (linear), how far toward it the core goes at the
// head, and over what share of its length that fades.
const STRAND_CORE: vec3<f32> = vec3<f32>(1.0, 0.82, 0.55);
const STRAND_CORE_SHARE: f32 = 0.7;
const STRAND_CORE_REACH: f32 = 0.7;
// How far across its middle the core reaches (a share of its half width).
const STRAND_CORE_WIDE: f32 = 0.3;
// How deep its body's clay is beside the bead's (a share of its colour):
// darker than a word of the same colour, its light core brighter.
const STRAND_BODY: f32 = 0.4;
// How much darker its rim is, and how wide (a share of its half width).
const STRAND_RIM: f32 = 0.65;
const STRAND_RIM_WIDE: f32 = 0.5;
// How fast its glow fades back: its strength there to this power of the
// share left to the tip.
const STRAND_GLOW_FADE: f32 = 2.0;

// The strand's piece nearest `p` among its points (`first`, `n` of them,
// sorted across, the head the widest and last): how far outside it `p`
// is, its share of the way to the tip there, its half width there, and
// how far across it `p` is (a share of that, -1 to 1). Each piece is a
// capsule tapering from one point's width to the next's; only those
// within the head's width across are looked at.
fn strand_near(p: vec2<f32>, first: u32, n: u32) -> vec4<f32> {
    var best = vec4<f32>(1e9, 1.0, 0.0, 1.0);
    if n < 2u {
        return best;
    }
    let reach = path_point(first + n - 1u).w + 1.0;
    // The first point not left of the reach (a binary search), and the
    // piece before it.
    var lo = 0u;
    var hi = n;
    loop {
        if lo >= hi {
            break;
        }
        let m = (lo + hi) / 2u;
        if path_point(first + m).x < p.x - reach {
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
        let a = path_point(first + i);
        if a.x > p.x + reach {
            break;
        }
        let b = path_point(first + i + 1u);
        let ba = b.xy - a.xy;
        let pa = p - a.xy;
        let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
        let r = mix(a.w, b.w, h);
        let off = length(pa - ba * h);
        let d = off - r;
        if d < best.x {
            var side = off / max(r, 0.5);
            if ba.x * pa.y - ba.y * pa.x < 0.0 {
                side = -side;
            }
            best = vec4<f32>(d, mix(a.z, b.z, h), r, clamp(side, -1.0, 1.0));
        }
        i = i + 1u;
    }
    return best;
}

// The strand's body where its nearest piece is `near`, `head` its half
// width at the head: how far outside it, how high it stands (a dome as
// wide as it is there, lower where it is thinner), no wobble.
fn strand_body(pc: PieceIn, near: vec4<f32>, head: f32) -> vec3<f32> {
    let r = max(near.z, 0.5);
    let lift = pc.height * sqrt(clamp(r / max(head, 0.5), 0.0, 1.0));
    return vec3<f32>(near.x, lift * profile(-near.x, r * 0.95, 0.0), 0.0);
}

// The strand's height at `p`, its clay's prints in it: for a neighbour of
// a pixel whose normal is worked out.
fn strand_height(pc: PieceIn, p: vec2<f32>, first: u32, n: u32, head: f32) -> f32 {
    let b = strand_body(pc, strand_near(p, first, n), head);
    return clay_surface((p - pc.c + pc.half) / pc.scale, pc.seed, pc.fill.rgb, b.y, pc.scale).h;
}

// The singer's tail's strand at `p` (its piece `pc`, as a clay bit's).
fn made_strand(o: Out, p: vec2<f32>, pc: PieceIn) -> vec4<f32> {
    let first = u32(o.params.y + 0.5);
    let n = u32(o.uv.z + 0.5);
    if n < 2u {
        return vec4<f32>(0.0);
    }
    let head = path_point(first + n - 1u).w;
    let near = strand_near(p, first, n);
    let shade_reach = 2.0 * pc.blur + abs(pc.drop);
    let glow_reach = select(0.0, 10.0 * pc.scale, pc.glow.a > 0.0);
    if near.x > max(shade_reach, glow_reach) + 3.0 * pc.scale {
        return vec4<f32>(0.0);
    }
    let b = strand_body(pc, near, head);
    var shaded = 0.0;
    if pc.shade.a > 0.0 {
        let soft = strand_near(p - vec2<f32>(0.0, pc.drop), first, n).x;
        shaded = cast_shade(soft, mix(near.x, soft, 0.25), pc.blur, pc.height, pc.shade.a, pc.scale);
    }
    var s = surface_made(pc, (p - pc.c + pc.half) / pc.scale, b, vec4<f32>(0.0), shaded);
    let along = clamp(near.y, 0.0, 1.0);
    let r = max(near.z, 0.5);
    // Its body deeper than the bead's clay, lighter and warmer down its
    // middle by the head, darker at its rim.
    let core = STRAND_CORE_SHARE * (1.0 - smoothstep(0.0, STRAND_CORE_REACH, along)) * (1.0 - smoothstep(0.0, STRAND_CORE_WIDE, abs(near.w)));
    let rim = STRAND_RIM * smoothstep(-STRAND_RIM_WIDE * r, 0.0, near.x);
    s.albedo = mix(s.albedo * STRAND_BODY, STRAND_CORE, core) * (1.0 - rim);
    // Its glow bright by the head, fading back along it.
    s.add = s.add * pow(1.0 - along, STRAND_GLOW_FADE);
    if s.alpha <= 0.0 {
        return surface_out(vec3<f32>(0.0), 0.0, s.under, s.add, screen.srgb > 0.5);
    }
    let hx = strand_height(pc, p + vec2<f32>(1.0, 0.0), first, n, head);
    let hy = strand_height(pc, p + vec2<f32>(0.0, 1.0), first, n, head);
    let nrm = normalize(vec3<f32>(s.h - hx, s.h - hy, 1.0));
    return surface_colour(pc, s, nrm, screen.srgb > 0.5);
}
