// The stage's bits (`stage/shapes/bits.rs`): pieces of the menus' felt and
// matte clay cut to a shape of their own (a rounded box, a star, a leaf, a
// teardrop; a seal, a button, a beach ball) and turned, for the themes'
// sprites. The material is the
// plates' own (`surface_made`, `plate/surface.wgsl`); only the outline,
// where its stitches run and the shade it casts come from the shape. A
// bit's instance is a felt or clay piece's (`made_piece`) with its turn in
// `uv.z` (no thumb's dent) and its outline's code over its seed, its
// finish over that (`params.w`: seed + 65536 × (code + 8 × satin)), its
// outline's own number in `params.y` (a box's corners, a star's points and
// inner corners, a seal's shape, a button's holes, a ball's spin). An
// outline is shape and relief only (`bit_relief`); the sheen is the
// piece's material (satin clay: sealing wax). A beach ball alone brings
// its own colours, dome and gloss (`bit_ball_body`, `bit_ball_fill`), and
// its clay's prints on its skin, turning with it (`bit_swatch`).

const BIT_BOX: u32 = 0u;
const BIT_STAR: u32 = 1u;
const BIT_LEAF: u32 = 2u;
const BIT_DROP: u32 = 3u;
const BIT_SEAL: u32 = 4u;
const BIT_BUTTON: u32 = 5u;
const BIT_BALL: u32 = 6u;
const BIT_PI: f32 = 3.14159265;
const BIT_TAU: f32 = 6.2831853;
// A seal's round of wax out of its half size (its drips reach the rest),
// and its stamp's radius out of that round.
const SEAL_CORE: f32 = 0.84;
const SEAL_STAMP: f32 = 0.74;
// A sewing button's holes, shares of its radius: how far out two across
// and four on the diagonals are, each hole's radius and its soft edge
// (`bits.rs`'s `HOLES_TWO`, `HOLES_FOUR`, `HOLE`, `HOLE_SOFT`).
const BUTTON_TWO: f32 = 0.26;
const BUTTON_FOUR: f32 = 0.32;
const BUTTON_HOLE: f32 = 0.115;
const BUTTON_HOLE_SOFT: f32 = 0.015;
// Satin clay's light (sealing wax): soft, a touch more than matte clay's.
const SATIN_SPEC: f32 = 0.07;
const SATIN_SHIN: f32 = 9.0;
// A beach ball (`bits.rs`'s `BALL_POLE`, `BALL_CAP`): where its pole (its
// valve, where its gores meet) faces, up and a little right, towards the
// eye; its valve's cap's radius on the sphere (radii). How its clay is
// shaped, in its own pixels: how high its dome stands (a share of its
// radius), how wide a seam's groove is and how deep, how proud the cap
// stands (points), how much darker a seam is. Its gloss: an inflated
// skin's, much more than matte clay's. Its gores' colours
// (`BIT_BALL_GORES`) come with the shader (`bits.rs`'s `BALL_GORES`).
const BIT_BALL_POLE: vec3<f32> = vec3<f32>(0.22, -0.5, 0.84);
const BIT_BALL_CAP: f32 = 0.17;
const BIT_BALL_DOME: f32 = 0.8;
const BIT_BALL_SEAM: f32 = 1.6;
const BIT_BALL_DIP: f32 = 1.4;
const BIT_BALL_RISE: f32 = 1.2;
const BIT_BALL_DARK: f32 = 0.3;
const BIT_BALL_SPEC: f32 = 0.7;
const BIT_BALL_SHIN: f32 = 20.0;

// What an outline presses into a piece at a point: how high it stands
// there (a share of the piece's height), how deep in its design it is (0
// to 1), its bevel (a share of the room its outline holds, flat on top
// with no rolled edge; under 0: the piece's own) and how much darker its
// deepest is.
struct BitRelief {
    h: f32,
    deep: f32,
    bevel: f32,
    darken: f32,
};

// Number `i` (0 to 1) of a shape fixed by `k` (a small whole number): a
// seal's lumps and drips.
fn bit_pick(k: f32, i: f32) -> f32 {
    return fract(0.5 + (k + 1.0) * (0.618034 + 0.1213 * i) + 0.4142 * i * i);
}

// `a` and `b` (distances) joined smoothly over `k`.
fn bit_smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// How far `p` is outside a blob of wax pressed flat, `r0` its round's
// radius, its shape fixed by `k`: a lumpy round, a few soft drips spread
// out past its rim.
fn bit_seal(p: vec2<f32>, r0: f32, k: f32) -> f32 {
    let th = angle(p.y, p.x);
    let lump = 1.0 + 0.03 * sin(3.0 * th + BIT_TAU * bit_pick(k, 0.0)) + 0.02 * sin(5.0 * th + BIT_TAU * bit_pick(k, 1.0)) + 0.012 * sin(9.0 * th + BIT_TAU * bit_pick(k, 2.0));
    var d = length(p) - r0 * lump;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let fi = f32(i);
        let a = BIT_TAU * (fi + 0.2 + 0.6 * bit_pick(k, 3.0 + fi)) / 4.0;
        let out = r0 * (0.9 + 0.08 * bit_pick(k, 7.0 + fi));
        let rr = r0 * (0.12 + 0.09 * bit_pick(k, 11.0 + fi));
        let e = length(p - vec2<f32>(cos(a), sin(a)) * out) - rr;
        d = bit_smin(d, e, r0 * 0.1);
    }
    return d;
}

// How far `p` is outside a pointed leaf along y, `half` its half width and
// half length (the length the greater), at any scale: a leaf's outline
// (`bit_leaf`) and a stamp's bracts.
fn bit_vesica(p: vec2<f32>, half: vec2<f32>) -> f32 {
    let w = half.x;
    let h = half.y;
    let r = (h * h + w * w) / (2.0 * w);
    let d = r - w;
    let q = abs(p);
    if (q.y - h) * d > q.x * h {
        return length(q - vec2<f32>(0.0, h));
    }
    return length(q + vec2<f32>(d, 0.0)) - r;
}

// How far `q` (over the stamp's radius) is outside an edelweiss's bracts
// and its middle, the share of a floret raised in its middle there.
fn bit_edelweiss(q: vec2<f32>) -> vec2<f32> {
    let n = 7.0;
    let sector = BIT_TAU / n;
    // A bract straight up.
    let th = angle(q.x, -q.y);
    let idx = floor(th / sector + 0.5);
    let a = th - sector * idx;
    let l = length(q);
    let which = idx - n * floor(idx / n);
    let long = 0.27 * (1.0 + 0.07 * sin(which * 2.3));
    let bract = bit_vesica(vec2<f32>(l * sin(a), l * cos(a) - 0.15 - long), vec2<f32>(0.115, long));
    let middle = l - 0.17;
    var floret = 1.0 - smoothstep(0.03, 0.05, l);
    for (var i = 0u; i < 6u; i = i + 1u) {
        let b = BIT_TAU * f32(i) / 6.0 + 0.3;
        let e = length(q - vec2<f32>(cos(b), sin(b)) * 0.1);
        floret = max(floret, 1.0 - smoothstep(0.022, 0.042, e));
    }
    return vec2<f32>(min(bract, middle), floret);
}

// A seal's relief at `p` (`r0` its round's radius): how high it stands,
// a share of its height, and how far down in the stamp's design it is (0
// to 1): the rim the stamp pushed out, the stamp's face pressed down, and
// in it, sunk further, a ring and an edelweiss, florets standing in its
// middle.
fn bit_seal_relief(p: vec2<f32>, r0: f32) -> vec2<f32> {
    let rs = r0 * SEAL_STAMP;
    let r = length(p);
    let soft = r0 * 0.035;
    let ring = (r - rs * 1.06) / (r0 * 0.085);
    var h = 0.32 * exp(-min(ring * ring, 40.0));
    let face = 1.0 - smoothstep(rs - soft, rs + soft, r);
    h = h - 0.42 * face;
    let edge = soft * 0.6 / rs;
    let border = abs(r / rs - 0.86) - 0.03;
    let flower = bit_edelweiss(p / rs);
    var sunk = 1.0 - smoothstep(-edge, edge, min(border, flower.x));
    sunk = sunk * (1.0 - 0.8 * flower.y) * face;
    return vec2<f32>(h - 0.24 * sunk, sunk);
}

// A sewing button's relief at `p` (`r0` its radius), `holes` (its count,
// 2 or 4): how high it stands, a share of its height, and how far into a
// hole (0 to 1): a raised rim, a dished middle, its holes through it (two
// across, or four on its diagonals).
fn bit_button_relief(p: vec2<f32>, r0: f32, holes: f32) -> vec2<f32> {
    let r = length(p) / r0;
    let bowl = -0.3 + 0.12 * min(r * r / 0.4356, 1.0);
    let h = mix(bowl, 0.0, smoothstep(0.6, 0.76, r));
    let n = u32(holes + 0.5);
    var hole = 0.0;
    for (var i = 0u; i < n; i = i + 1u) {
        let a = BIT_TAU * (f32(i) + 0.5) / 4.0;
        var at = vec2<f32>(cos(a), sin(a)) * BUTTON_FOUR;
        if n == 2u {
            at = vec2<f32>(select(-BUTTON_TWO, BUTTON_TWO, i == 1u), 0.0);
        }
        let e = length(p / r0 - at);
        hole = max(hole, 1.0 - smoothstep(BUTTON_HOLE - BUTTON_HOLE_SOFT, BUTTON_HOLE + BUTTON_HOLE_SOFT, e));
    }
    return vec2<f32>(h - 0.55 * hole, hole);
}

// What bit `outline` (with its own number `form`, `half` its size)
// presses into its piece at `rel` (its own frame): a seal's stamp (a broad
// soft shoulder, its design a little darker), a sewing button's rim, dish
// and holes (a crisp edge, its holes dark through); nothing for the rest.
fn bit_relief(rel: vec2<f32>, half: vec2<f32>, outline: u32, form: f32) -> BitRelief {
    if outline == BIT_SEAL {
        let s = bit_seal_relief(rel, min(half.x, half.y) * SEAL_CORE);
        return BitRelief(s.x, s.y, 0.3, 0.3);
    }
    if outline == BIT_BUTTON {
        let b = bit_button_relief(rel, min(half.x, half.y), form);
        return BitRelief(b.x, b.y, 0.18, 0.85);
    }
    return BitRelief(0.0, 0.0, -1.0, 0.0);
}

// How far `p` is outside a star pointing up, its points `r` from its
// middle, `n` of them, its inner corners `inner` of the way out.
fn bit_star(p: vec2<f32>, r: f32, n: f32, inner: f32) -> f32 {
    let an = BIT_PI / n;
    let th = angle(p.x, -p.y);
    let bn = th - 2.0 * an * floor((th + an) / (2.0 * an));
    let q = length(p) * vec2<f32>(cos(bn), abs(sin(bn)));
    let tip = vec2<f32>(r, 0.0);
    let e = vec2<f32>(cos(an), sin(an)) * (r * inner) - tip;
    let w = q - tip;
    let t = clamp(dot(w, e) / dot(e, e), 0.0, 1.0);
    let d = length(w - e * t);
    return select(d, -d, e.x * w.y - e.y * w.x > 0.0);
}

// How far `p` is outside a leaf (two arcs meeting in points at its ends)
// along y, `half` its half width and half length.
fn bit_leaf(p: vec2<f32>, half: vec2<f32>) -> f32 {
    let w = max(half.x, 0.5);
    return bit_vesica(p, vec2<f32>(w, max(half.y, w)));
}

// How far `p` is outside a teardrop: round at the bottom, `half` its half
// width and half height, coming to a rounded point `tip` across at the top.
fn bit_drop(p: vec2<f32>, half: vec2<f32>, tip: f32) -> f32 {
    let r1 = min(half.x, half.y);
    let r2 = min(tip, r1 * 0.9);
    let h = max(2.0 * half.y - r1 - r2, 1e-3);
    // From the round end's middle, the point upwards (+y here).
    let q = vec2<f32>(abs(p.x), (half.y - r1) - p.y);
    let b = (r1 - r2) / h;
    let a = sqrt(max(1.0 - b * b, 0.0));
    let k = dot(q, vec2<f32>(-b, a));
    if k < 0.0 {
        return length(q) - r1;
    }
    if k > a * h {
        return length(q - vec2<f32>(0.0, h)) - r2;
    }
    return dot(q, vec2<f32>(a, b)) - r1;
}

// Where pixel `l` (from a beach ball's middle, in its half sizes) is on
// it, the ball turned `spin` about its pole: how near the eye the sphere
// is there (0 at its rim, 1 facing it), which of its six gores (0 to 5),
// how far from the nearest seam (radii along the sphere; under 0 where
// that seam is the gore's first), how far outside its valve's cap (radii
// along the sphere; under 0 within it).
fn bit_ball(l: vec2<f32>, spin: f32) -> vec4<f32> {
    let s = bit_ball_sphere(l);
    let ring = length(s.xy);
    let g = (angle(s.y, s.x) - spin) * 6.0 / BIT_TAU;
    let f = g - floor(g);
    let gore = floor(g) - 6.0 * floor(floor(g) / 6.0);
    let seam = select(1.0 - f, -f, f < 0.5) * (BIT_TAU / 6.0) * ring;
    let cap = angle(ring, s.z) - BIT_BALL_CAP;
    return vec4<f32>(s.w, gore, seam, cap);
}

// Where pixel `l` (from a beach ball's middle, in its half sizes) is on
// its sphere, unturned: across its pole two ways and along it (the gores
// go round the first two), and how near the eye (0 at its rim, 1 facing
// it).
fn bit_ball_sphere(l: vec2<f32>) -> vec4<f32> {
    let e = dot(l, l);
    let z = sqrt(max(1.0 - e, 0.0));
    let k = select(1.0, inverseSqrt(max(e, 1e-12)), e > 1.0);
    let n = vec3<f32>(l * k, z);
    let w = normalize(BIT_BALL_POLE);
    let u = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), w));
    let v = cross(w, u);
    return vec4<f32>(dot(n, u), dot(n, v), dot(n, w), z);
}

// Where a beach ball's clay at `l` (from its middle, in its half sizes) was
// before it turned `spin` about its pole, in radii: round its pole as far
// as along the sphere from it, turned back by its spin. Its prints are
// pressed into its skin there, so they turn with its gores, its light
// staying where it is.
fn bit_ball_print(l: vec2<f32>, spin: f32) -> vec2<f32> {
    let s = bit_ball_sphere(l);
    let ring = length(s.xy);
    let out = angle(ring, s.z) / max(ring, 1e-6);
    let cs = vec2<f32>(cos(spin), sin(spin));
    return vec2<f32>(cs.x * s.x + cs.y * s.y, -cs.y * s.x + cs.x * s.y) * out;
}

// How far `p` is outside a beach ball `half` its size (squashed, an
// ellipse): near enough its distance for its edge and its shade.
fn bit_ball_edge(p: vec2<f32>, half: vec2<f32>) -> f32 {
    let hm = max(half, vec2<f32>(1e-3));
    return (length(p / hm) - 1.0) * min(hm.x, hm.y);
}

// A beach ball's body at `rel` (its own frame, `half` its size), `spin`
// how far it has turned, `scale` pixels a point: how high it stands
// (pixels: a sphere's dome, its seams pressed in where two gores of clay
// were joined, its valve's cap standing a little proud) and how much
// darker it is there (down in a seam).
fn bit_ball_body(rel: vec2<f32>, half: vec2<f32>, spin: f32, scale: f32) -> vec2<f32> {
    let r0 = min(half.x, half.y);
    let g = bit_ball(rel / max(half, vec2<f32>(1.0)), spin);
    let cap = g.w * r0;
    let open = smoothstep(0.0, scale, cap);
    let groove = (1.0 - smoothstep(0.0, BIT_BALL_SEAM * scale, abs(g.z) * r0)) * open;
    let capped = 1.0 - smoothstep(-scale, 0.0, cap);
    let h = r0 * BIT_BALL_DOME * g.x - groove * BIT_BALL_DIP * scale + capped * BIT_BALL_RISE * scale;
    return vec2<f32>(h, groove * BIT_BALL_DARK);
}

// A beach ball's colour at `rel` (its own frame, `half` its size), `spin`
// how far it has turned, `scale` pixels a point: its gore's
// (`BIT_BALL_GORES`), half its neighbour's along a seam, its valve's cap
// in `cap` (its fill).
fn bit_ball_fill(rel: vec2<f32>, half: vec2<f32>, spin: f32, cap: vec3<f32>, scale: f32) -> vec3<f32> {
    let r0 = min(half.x, half.y);
    let g = bit_ball(rel / max(half, vec2<f32>(1.0)), spin);
    let i = u32(g.y + 0.5) % 6u;
    let next = select(i + 1u, i + 5u, g.z < 0.0) % 6u;
    var gores = BIT_BALL_GORES;
    let across = 0.5 * (1.0 - smoothstep(0.0, scale, abs(g.z) * r0));
    let c = mix(gores[i], gores[next], across);
    return mix(c, cap, 1.0 - smoothstep(-0.6 * scale, 0.6 * scale, g.w * r0));
}

// Where bit `pc`'s felt or clay at `rel` (its own frame) is, its outline
// `outline` with `form`: points, fixed to the piece (as `surface_made`
// takes them); a ball's on its skin, turning with it (`bit_ball_print`).
fn bit_swatch(pc: PieceIn, rel: vec2<f32>, outline: u32, form: f32) -> vec2<f32> {
    if outline == BIT_BALL {
        let r0 = min(pc.half.x, pc.half.y);
        let at = bit_ball_print(rel / max(pc.half, vec2<f32>(1.0)), form);
        return (at * r0 + pc.half) / pc.scale;
    }
    return (rel + pc.half) / pc.scale;
}

// How far `p` (from its middle, unturned) is outside a bit `half` its
// size, its outline `outline` with its own number `form`.
fn bit_outline(p: vec2<f32>, half: vec2<f32>, outline: u32, form: f32) -> f32 {
    if outline == BIT_BALL {
        return bit_ball_edge(p, half);
    }
    if outline == BIT_STAR {
        let n = max(floor(form), 3.0);
        let inner = clamp(form - n, 0.1, 0.95);
        let r = min(half.x, half.y);
        let round = r * 0.1;
        return bit_star(p, r - round, n, inner) - round;
    }
    if outline == BIT_LEAF {
        let round = min(half.x, half.y) * 0.12;
        return bit_leaf(p, half - vec2<f32>(round)) - round;
    }
    if outline == BIT_DROP {
        return bit_drop(p, half, min(half.x, half.y) * 0.18);
    }
    if outline == BIT_SEAL {
        return bit_seal(p, min(half.x, half.y) * SEAL_CORE, form);
    }
    if outline == BIT_BUTTON {
        return length(p) - min(half.x, half.y);
    }
    return round_box(p, half, min(form, min(half.x, half.y)));
}

// `v` turned back by the turn whose cosine and sine are `cs` (the frame's
// pixels into the bit's own).
fn bit_turned(v: vec2<f32>, cs: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(cs.x * v.x + cs.y * v.y, -cs.y * v.x + cs.x * v.y);
}

// A bit's body at a point: how far outside its hand-made edge, how high it
// stands there without its swatch and the wobble (`b`, as `surface_made`
// takes it), and how much darker its relief makes it there (`dark`).
struct BitBody {
    b: vec3<f32>,
    dark: f32,
};

// Bit `pc`'s body at `rel` (its own frame), its outline `outline` with
// `form`, `d0` how far outside the outline (no wobble), its relief in it
// (none outside its edge, where it would not show).
fn bit_body(pc: PieceIn, rel: vec2<f32>, d0: f32, outline: u32, form: f32) -> BitBody {
    let scale = pc.scale;
    var wob = 0.0;
    if pc.hand.x > 0.0 {
        wob = wobble(rel / max(pc.half, vec2<f32>(1.0)), pc.seed, pc.hand.x);
    }
    let d = d0 + wob;
    if outline == BIT_BALL {
        // A ball's dome is its own (its sphere), its edge where it is.
        let ball = bit_ball_body(rel, pc.half, form, scale);
        return BitBody(vec3<f32>(d, ball.x, wob), ball.y);
    }
    // Its bevel within what its outline holds (a star's arms, a leaf's
    // width).
    var room = min(pc.half.x, pc.half.y);
    if outline == BIT_STAR {
        room = room * clamp(form - floor(form), 0.1, 0.95);
    }
    var bevel = 5.0 * scale;
    if pc.kind != PLATE_FELT {
        bevel = min(room * 0.95, 14.0 * scale);
    }
    if pc.height < 0.0 {
        bevel = min(room, 4.0 * scale);
    }
    var roll = pc.hand.y;
    var r = BitRelief(0.0, 0.0, -1.0, 0.0);
    if d <= 0.0 {
        r = bit_relief(rel, pc.half, outline, form);
    }
    if r.bevel >= 0.0 {
        // The relief stands on a flat top: its own bevel, no rolled edge.
        bevel = room * r.bevel;
        roll = 0.0;
    }
    return BitBody(vec3<f32>(d, pc.height * (profile(-d, bevel, roll) + r.h), wob), r.darken * r.deep);
}

// Bit `pc`'s stitch at `rel` (its own frame), `d` outside its edge: a
// leaf's down its middle (its vein), any other's round its outline (by its
// angle round its middle, fitted to a whole number); none without thread.
fn bit_stitch(pc: PieceIn, rel: vec2<f32>, d: f32, outline: u32) -> vec4<f32> {
    if pc.thread.a <= 0.0 {
        return vec4<f32>(0.0);
    }
    if outline == BIT_LEAF {
        let span = pc.half.y * 0.78;
        let off = max(abs(rel.y) - span, 0.0);
        return stitch_at(length(vec2<f32>(rel.x, off)), vec2<f32>(rel.y + span, 2.0 * span), pc.scale);
    }
    let rho = sqrt(pc.half.x * pc.half.y);
    let along = (angle(rel.y, rel.x) + BIT_PI) * rho;
    return stitch_at(d + pc.hand.w, vec2<f32>(along, BIT_TAU * rho), pc.scale);
}

// Bit `pc`'s height at `rel` (its own frame), its swatch and its stitches
// in it: as `surface_made` has it, for a neighbour of a pixel whose normal
// is worked out (no colour, no shade, no glow).
fn bit_height(pc: PieceIn, rel: vec2<f32>, outline: u32, form: f32) -> f32 {
    let b = bit_body(pc, rel, bit_outline(rel, pc.half, outline, form), outline, form).b;
    let q = bit_swatch(pc, rel, outline, form);
    var h = b.y;
    if pc.kind == PLATE_FELT {
        h = h + felt_detail(q, pc.seed).x * 0.55 * pc.scale;
    } else {
        h = clay_surface(q, pc.seed, pc.fill.rgb, h, pc.scale).h;
    }
    if pc.thread.a > 0.0 {
        let st = bit_stitch(pc, rel, b.x, outline);
        h = h + sqrt(st.y) * 0.9 * pc.scale * st.x;
    }
    return h;
}

// Bit `pc` at `rel` (its own frame), `d0` outside its outline, the shade's
// drop `drop` turned into its frame: darker where its relief sinks.
fn bit_surface(piece: PieceIn, rel: vec2<f32>, d0: f32, drop: vec2<f32>, outline: u32, form: f32) -> Surf {
    var pc = piece;
    if outline == BIT_BALL {
        // A ball's colour is its gore's (the whole vector set, as Metal
        // wants it).
        let c = bit_ball_fill(rel, pc.half, form, pc.fill.rgb, pc.scale);
        pc.fill = vec4<f32>(c, pc.fill.a);
    }
    let body = bit_body(pc, rel, d0, outline, form);
    let b = body.b;
    let st = bit_stitch(pc, rel, b.x, outline);
    var shaded = 0.0;
    if pc.height >= 0.0 && pc.shade.a > 0.0 {
        let soft = bit_outline(rel - drop, pc.half, outline, form);
        let tight = bit_outline(rel - drop * 0.25, pc.half, outline, form);
        shaded = cast_shade(soft, tight, pc.blur, pc.height, pc.shade.a, pc.scale);
    }
    var s = surface_made(pc, bit_swatch(pc, rel, outline, form), b, st, shaded);
    s.albedo = s.albedo * (1.0 - body.dark);
    return s;
}

// A bit of felt (`felt`) or clay (matte, or satin: `satin`) at `p`.
fn made_bit(o: Out, p: vec2<f32>, felt: bool) -> vec4<f32> {
    var pc = made_piece(o, felt);
    let coded = u32(o.params.w + 0.5);
    pc.seed = coded % 65536u;
    // No thumb's dent: its lane holds the turn (the whole vector set, as
    // Metal wants it).
    pc.hand = vec4<f32>(pc.hand.x, pc.hand.y, 0.0, pc.hand.w);
    let outline = (coded / 65536u) % 8u;
    let satin = coded / 65536u >= 8u;
    let form = o.params.y;
    let cs = vec2<f32>(cos(o.uv.z), sin(o.uv.z));
    let rel = bit_turned(p - pc.c, cs);
    let d0 = bit_outline(rel, pc.half, outline, form);
    // Nothing past its shade's and its glow's reach (a turned bit's quad
    // is mostly air at its corners).
    let shade_reach = max(2.0 * pc.blur + abs(pc.drop), 2.2 * pc.scale * pc.fuzz);
    let glow_reach = select(0.0, 10.0 * pc.scale, pc.glow.a > 0.0);
    if d0 > max(shade_reach, glow_reach) + 3.0 * pc.scale + 2.0 * pc.hand.x {
        return vec4<f32>(0.0);
    }
    var s0 = bit_surface(pc, rel, d0, bit_turned(vec2<f32>(0.0, pc.drop), cs), outline, form);
    if satin {
        s0.spec = SATIN_SPEC;
        s0.shin = SATIN_SHIN;
    }
    if outline == BIT_BALL {
        s0.spec = BIT_BALL_SPEC;
        s0.shin = BIT_BALL_SHIN;
    }
    if s0.alpha <= 0.0 {
        // Its shade and glow alone: no face to light.
        return surface_out(vec3<f32>(0.0), 0.0, s0.under, s0.add, screen.srgb > 0.5);
    }
    // The normal from its height a pixel across and a pixel down.
    let hx = bit_height(pc, rel + bit_turned(vec2<f32>(1.0, 0.0), cs), outline, form);
    let hy = bit_height(pc, rel + bit_turned(vec2<f32>(0.0, 1.0), cs), outline, form);
    let n = normalize(vec3<f32>(s0.h - hx, s0.h - hy, 1.0));
    return surface_colour(pc, s0, n, screen.srgb > 0.5);
}
