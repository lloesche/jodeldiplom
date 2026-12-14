// The words' dough strings and their labels on the stage (`dough.rs`): a
// flattened string of matte clay of even width with rounded ends along a
// word's middle line (its notes' pitches joined by eased S's: `snake.rs`),
// drawn by the menus' clay (`clay_surface`, `cast_shade`, `surface_out`,
// `profile`, the light: `plate/shape.wgsl`, `plate/surface.wgsl`), its
// colour, sparkles and confetti read from the word's dough as the
// kneading left it (`knead.wgsl`) at the pixel's place along the strip
// (`s`, half widths along its strip as it was stirred, round ends and
// all: `dough_place`) and across it (`t`, -1 to 1); and its labels, a glyph each, each inked by the dough under
// it. The dough's numbers (`DYE_S`, `DYE_T`, `ZONE`, the grid's) and the
// word's record (`struct DoughWord`, `doughs`, `dye`) come before it.

// A word's dough at a place: its share of the new dough read between the
// cells, and how fast it changes there, per cell along and across.
struct DyeAt {
    c: f32,
    slope: vec2<f32>,
};

fn dough_cell(w: DoughWord, i: u32, j: u32) -> f32 {
    return bitcast<f32>(dye[((u32(w.slot) * 3u + w.layer) * DYE_T + j) * DYE_S + i]);
}

// Word `w`'s share of the new dough between its cells at (`x`, `y`)
// cells, linearly, its edges held.
fn dough_share(w: DoughWord, x0: f32, y0: f32) -> f32 {
    let x = clamp(x0, 0.0, f32(DYE_S - 1u));
    let y = clamp(y0, 0.0, f32(DYE_T - 1u));
    let i0 = u32(floor(x));
    let j0 = u32(floor(y));
    let i1 = min(i0 + 1u, DYE_S - 1u);
    let j1 = min(j0 + 1u, DYE_T - 1u);
    let f = vec2<f32>(x - f32(i0), y - f32(j0));
    let top = mix(dough_cell(w, i0, j0), dough_cell(w, i1, j0), f.x);
    let bottom = mix(dough_cell(w, i0, j1), dough_cell(w, i1, j1), f.x);
    return mix(top, bottom, f.y);
}

// The cell coordinates of strip place (`s`, `t`).
fn dough_cells(w: DoughWord, s: f32, t: f32) -> vec2<f32> {
    return vec2<f32>(s / max(w.strip, 1e-3) * f32(DYE_S) - 0.5, (t + 1.0) * 0.5 * f32(DYE_T) - 0.5);
}

// Word `w`'s dough at strip place (`s`, `t`), and how it changes there
// (over a cell either way: smooth, so the crease it makes is too); all
// the background dough where it has no strip on the GPU.
fn dough_at(w: DoughWord, s: f32, t: f32) -> DyeAt {
    var out: DyeAt;
    out.c = 0.0;
    out.slope = vec2<f32>(0.0);
    if w.slot < 0 {
        return out;
    }
    let at = dough_cells(w, s, t);
    out.c = dough_share(w, at.x, at.y);
    out.slope = 0.5 * vec2<f32>(dough_share(w, at.x + 1.0, at.y) - dough_share(w, at.x - 1.0, at.y), dough_share(w, at.x, at.y + 1.0) - dough_share(w, at.x, at.y - 1.0));
    return out;
}

// The length of word `w`'s middle line as its strip was stirred (half
// widths): the strip less its round ends.
fn dough_stirred(w: DoughWord) -> f32 {
    return max(w.strip - 2.0 * DOUGH_CAP, 1e-3);
}

// Where on the strip a place `x` half widths along word `w`'s line as it
// is drawn now (from its start; less than 0 on its round start, more than
// its length on its round end) reads its dough: on the line, its share of
// it laid on the strip's middle line as it was stirred (the word drawn at
// another length keeps its dough); on a round end, as far on from the
// line's end into the strip's round end. Measured from the start all the
// way, round ends and all, so it only ever grows along the word: a place
// ahead of the push's front reads the strip ahead of it, never dough
// pushed behind it. Held to the strip only past its round ends' reach,
// where no pixel of a string lies (`dough.rs`).
fn dough_place(w: DoughWord, x: f32) -> f32 {
    let long = max(w.length, 1e-3);
    let on = clamp(x, 0.0, long) * dough_stirred(w) / long;
    let past = min(x, 0.0) + max(x - long, 0.0);
    return clamp(DOUGH_CAP + on + past, 0.0, w.strip);
}

// Where on the strip a pixel `arc` pixels along word `w`'s line (past an
// end, along its end piece) reads its dough (`dough_place`).
fn dough_along(w: DoughWord, arc: f32) -> f32 {
    return dough_place(w, arc / max(w.radius, 1e-3));
}

// The nearest point of a string's middle line to `p` (points `first` on,
// `n` of them, looked for within `reach` across): as `tube_near` finds it
// on the line's polyline, then on the smooth curve through its points (a
// cubic through each piece, its slopes along its neighbours', found by a
// few Newton steps): how far, where across, which side, how far along.
// The polyline's distance creases on the inside of every bend (a facet of
// light at each of its points); the curve's has no crease.
fn dough_near(p: vec2<f32>, first: u32, n: u32, reach: f32) -> vec4<f32> {
    let near = tube_near(p, first, n, reach);
    if near.x > 1e8 || n < 3u {
        return near;
    }
    // The piece the polyline's nearest point is on, its points taken the
    // way they run across (falling on a lane running right to left).
    let dir = select(1.0, -1.0, path_point(first + n - 1u).x < path_point(first).x);
    var lo = 0u;
    var hi = n - 1u;
    loop {
        if lo + 1u >= hi {
            break;
        }
        let m = (lo + hi) / 2u;
        if dir * path_point(first + m).x <= dir * near.y {
            lo = m;
        } else {
            hi = m;
        }
    }
    let i = lo;
    let pa = path_point(first + i);
    let a = pa.xy;
    let b = path_point(first + i + 1u).xy;
    let h = dot(p - a, b - a) / max(dot(b - a, b - a), 1e-6);
    // Past an end: its round cap, as the polyline has it.
    if (i == 0u && h < 0.0) || (i + 2u == n && h > 1.0) {
        return near;
    }
    var before = a - (b - a);
    if i > 0u {
        before = path_point(first + i - 1u).xy;
    }
    var after = b + (b - a);
    if i + 2u < n {
        after = path_point(first + i + 2u).xy;
    }
    // Each end's slope along the line through its neighbours, as long as
    // this piece (a long straight run beside a short piece of a bend
    // never throws the bend's curve out).
    let len = length(b - a);
    let ta = normalize(b - before + vec2<f32>(1e-6, 0.0)) * len;
    let tb = normalize(after - a + vec2<f32>(1e-6, 0.0)) * len;
    var u = clamp(h, 0.0, 1.0);
    for (var k = 0; k < 3; k = k + 1) {
        let u2 = u * u;
        let c = (2.0 * u2 * u - 3.0 * u2 + 1.0) * a + (u2 * u - 2.0 * u2 + u) * ta + (-2.0 * u2 * u + 3.0 * u2) * b + (u2 * u - u2) * tb;
        let d1 = (6.0 * u2 - 6.0 * u) * a + (3.0 * u2 - 4.0 * u + 1.0) * ta + (-6.0 * u2 + 6.0 * u) * b + (3.0 * u2 - 2.0 * u) * tb;
        let d2 = (12.0 * u - 6.0) * a + (6.0 * u - 4.0) * ta + (-12.0 * u + 6.0) * b + (6.0 * u - 2.0) * tb;
        let e = c - p;
        let f1 = dot(e, d1);
        let f2 = dot(d1, d1) + dot(e, d2);
        u = clamp(u - f1 / max(f2, 1e-6), 0.0, 1.0);
    }
    let u2 = u * u;
    let c = (2.0 * u2 * u - 3.0 * u2 + 1.0) * a + (u2 * u - 2.0 * u2 + u) * ta + (-2.0 * u2 * u + 3.0 * u2) * b + (u2 * u - u2) * tb;
    let d1 = (6.0 * u2 - 6.0 * u) * a + (3.0 * u2 - 4.0 * u + 1.0) * ta + (-6.0 * u2 + 6.0 * u) * b + (3.0 * u2 - 2.0 * u) * tb;
    let q = p - c;
    let d = length(q);
    var side = d;
    if dir * (d1.x * q.y - d1.y * q.x) < 0.0 {
        side = -d;
    }
    return vec4<f32>(d, c.x, side, pa.z + len * u);
}

// Colours mixed as pigments: each channel's absorbance (minus the log of
// its linear light) mixed by `share` of `b`, back to light. The
// processor's `dough::colour::mix`.
fn dough_mix(a: vec3<f32>, b: vec3<f32>, share: f32) -> vec3<f32> {
    let la = -log(max(a, vec3<f32>(DOUGH_LEAST_LIGHT)));
    let lb = -log(max(b, vec3<f32>(DOUGH_LEAST_LIGHT)));
    return exp(-mix(la, lb, clamp(share, 0.0, 1.0)));
}

// How much wider the string is at strip place `s` on its `side` (1 the
// upper, -1 the lower, 0 its middle line; a share of its width): where
// the source pushes now (more as the voice presses it, its thumb, leaning
// to the side the voice is off its note), and part of it kept where it
// has passed (lumpy by the word's own noise, the same on both sides),
// never sprung back. Its exponent held off the fast maths' huge
// arguments.
fn dough_swell(w: DoughWord, s: f32, side: f32) -> f32 {
    let x = (s - w.source) / (0.5 * ZONE);
    let near = exp(max(-x * x, -60.0));
    var kept = 1.0;
    if s > w.source {
        kept = near;
    }
    let lump = 0.6 + 0.8 * plate_noise(vec2<f32>(s / 3.0, 0.5), w.seed + 17u);
    let lean = 1.0 + DOUGH_LEAN * w.lean * side;
    var now = near * (1.0 + w.thumb) * lean;
    if w.progress >= 1.0 {
        now = 0.0;
    }
    return w.swell * (0.4 * lump * kept + now);
}

// The bits carried in the dough round strip place (`s`, `t`) (`along` and
// `across` the pixels a step of each is): how much of a sparkle lies on
// it and how much of it flashes; how much of a chip, which of the pair's
// chips, and whether it lies under the dough. Each bit is read from the
// word's grid round the pixel's cell; whether it shows and how it looks
// is by its own number (never by the cell it is in: a bit moving across
// cells keeps its look).
struct Bits {
    speck: f32,
    flash: f32,
    chip: f32,
    which: u32,
    under: f32,
};

fn dough_bits(w: DoughWord, s: f32, t: f32, along: f32, across: f32) -> Bits {
    var b: Bits;
    b.speck = 0.0;
    b.flash = 0.0;
    b.chip = 0.0;
    b.which = 0u;
    b.under = 0.0;
    if w.slot < 0 || (w.sparkle <= 0.0 && w.confetti <= 0.0) {
        return b;
    }
    let long = max(w.strip, 1e-3);
    let n_along = grid_along(long);
    let cell = long / f32(n_along);
    let fi = clamp(s / long, 0.0, 0.99999) * f32(n_along);
    let fj = clamp((t + 1.0) * 0.5, 0.0, 0.99999) * f32(BITS_T);
    let ci = i32(fi);
    let cj = i32(fj);
    let base = GRID_BASE + u32(w.slot) * GRID_CELLS;
    for (var dj = -1; dj <= 1; dj = dj + 1) {
        for (var di = -1; di <= 1; di = di + 1) {
            let i = ci + di;
            let j = cj + dj;
            if i < 0 || j < 0 || i >= i32(n_along) || j >= i32(BITS_T) {
                continue;
            }
            let v = dye[base + u32(j) * BITS_ALONG + u32(i)];
            if v == 0u {
                continue;
            }
            let chip = (v >> 31u) == 1u;
            let k = (v >> 18u) & 8191u;
            let at_s = (f32(i) + f32((v >> 9u) & 511u) / 512.0) * cell;
            let at_t = -1.0 + (f32(j) + f32(v & 511u) / 512.0) * 2.0 / f32(BITS_T);
            let px = vec2<f32>((s - at_s) * along, (t - at_t) * across);
            let h = h4(vec2<i32>(i32(k), i32(w.seed % 65521u)), 92u);
            if chip {
                if h.x >= w.confetti || w.chip_count < 1u {
                    continue;
                }
                let turn = h.y * 3.14159265;
                let q = vec2<f32>(px.x * cos(turn) + px.y * sin(turn), -px.x * sin(turn) + px.y * cos(turn));
                let side = w.chip_side * vec2<f32>(1.0 + 0.4 * h.z, 0.9 + 0.3 * h.w);
                let e = abs(q) / side;
                // A square, its corners only a little soft.
                let sq = pow(pow(max(e.x, 1e-4), 8.0) + pow(max(e.y, 1e-4), 8.0), 0.125) - 1.0;
                let a = 1.0 - smoothstep(-0.12, 0.12, sq);
                if a > b.chip {
                    b.chip = a;
                    b.which = min(u32(fract(h.w * 7.31 + h.z) * f32(w.chip_count)), min(w.chip_count, DOUGH_CHIPS) - 1u);
                    b.under = select(0.0, 1.0, fract(h.z * 3.7) < w.under);
                }
            } else {
                if h.x >= w.sparkle {
                    continue;
                }
                let d = length(px) / max(w.speck, 0.3);
                if d < 1.0 {
                    let fall = 1.0 - d;
                    b.speck = max(b.speck, fall);
                    if h.y < w.twinkle {
                        let rate = 2.0 + 4.0 * h.z;
                        let ph = 6.2831853 * h.w;
                        let beat = 0.5 + 0.5 * clamp(music.beat.z, 0.0, 1.0);
                        let f = pow(max(sin(rate * screen.time + ph), 1e-4), 10.0) * beat;
                        b.flash = max(b.flash, f * fall);
                    }
                }
            }
        }
    }
    return b;
}

// A word's string at `p`: its clay, the dough's colour, its sparkles and
// confetti, lit; its shade under it, its glow round it. Everything is
// worked out at every pixel (no early way out), so the slopes the light
// needs are taken in uniform control flow.
fn dough_string(o: Out, p: vec2<f32>) -> vec4<f32> {
    let w = doughs[u32(o.shape.x)];
    let r = max(w.radius, 0.5);
    let unit = max(w.unit, 0.5);
    let reach = r * DOUGH_SWOLLEN + 2.0 * w.blur + abs(w.drop) + 12.0 * unit;
    let n = dough_near(p, w.first, w.count, reach);
    let s = dough_along(w, n.w);
    // The strip's half widths to the pixels: along (as the word's line is
    // drawn now) and across.
    let along = r * w.length / dough_stirred(w);
    // How far up the pixel is, 1 a half width or more above the middle
    // line to -1 as far below it: its offset across the line (the line's
    // normal points below it as it runs, so on a bend too), on a round end
    // across the end piece's axis; through 0 on the line, so the press's
    // lean has no step there nor on an end.
    let beyond = max(max(-n.w, n.w - w.length * r), 0.0);
    let across = sign(n.z) * sqrt(max(n.x * n.x - beyond * beyond, 0.0));
    let swell = dough_swell(w, s, -clamp(across / r, -1.0, 1.0));
    let half = r * (1.0 + swell);
    // Hand-made: the edge wobbles a little along the length.
    let wob = (sin(n.w * 0.021 / unit + f32(w.seed % 97u)) * 0.6 + sin(n.w * 0.047 / unit + f32(w.seed % 89u) * 1.7) * 0.4) * 0.6 * unit;
    let d = n.x - half + wob;
    // Where across the strip it reads its dough: `across`, not the side's
    // whole distance, which on a round end counts how far past the end too
    // and would read every cap pixel off the strip's top or bottom edge, a
    // seam along the cap's middle.
    let t = clamp(across / half, -1.0, 1.0);
    let dough = dough_at(w, s, t);
    let c = dough.c;
    let bits = dough_bits(w, s, t, along, half);
    // The dough's colour mixed as pigments, as clay (its prints, mottled
    // where it was kneaded), its height the rolled edge's. Its prints are
    // read in points from its middle line's first point, so they ride with
    // the word as the lane moves it (pure translation, pixel for pixel),
    // and never in half widths: they would slide and breathe along it as
    // its radius pumps, swells or shrinks. Never at the frame's own pixel
    // either: prints fixed to the screen stood still as every word slid by.
    let height = w.height;
    let bevel = min(half * 0.95, 14.0 * unit);
    let roll = min(2.0 * r * 0.16, 6.5 * unit);
    let clay = clay_surface((p - path_point(w.first).xy) / unit, w.seed, dough_mix(w.unsung, w.pushed, c), height * profile(-d, bevel, roll), unit);
    var albedo = clay.albedo;
    // A chip: crisp, matte; under the dough, seen faintly through it.
    albedo = mix(albedo, w.chips[bits.which].rgb, bits.chip * mix(1.0, 0.45, bits.under));
    // A speck: silvery, a little of the dough's colour in it.
    let silver = mix(vec3<f32>(0.9, 0.91, 0.93), albedo, w.tint);
    albedo = mix(albedo, silver, 0.55 * bits.speck);
    // A faint crease where the folded layers meet; a chip at the surface
    // standing a little proud.
    let ds_px = along * w.strip / f32(DYE_S);
    let dt_px = 2.0 * half / f32(DYE_T);
    let crease = smoothstep(0.0, 1.5, (abs(dough.slope.x) / max(ds_px, 1e-3) * 3.0 + abs(dough.slope.y) / max(dt_px, 1e-3) * 2.0) * unit);
    let h = clay.h - 0.35 * crease * unit + 0.3 * unit * bits.chip * (1.0 - bits.under);
    let cover = clamp(0.5 - d, 0.0, 1.0);
    // The light, from the height's slope; the shade, from the distance's
    // (dropped along it).
    let nrm = normalize(vec3<f32>(-dpdxFine(h), -dpdyFine(h), 1.0));
    let gd = vec2<f32>(dpdxFine(d), dpdyFine(d));
    var col = plate_shine(albedo, nrm, CLAY_SPEC, CLAY_SHIN, 0.0);
    col = lamp(col, albedo, w.emit * c, h / max(height, 1e-3));
    let shaded = cast_shade(d - w.drop * gd.y, d - 0.25 * w.drop * gd.y, w.blur, height, w.shade, unit);
    // The glow round it, and the sparkles' flashes, light added.
    var add = w.glow * (plate_glowing(d, cover, unit) * w.glow_strength);
    add = add + silver * (1.8 * bits.flash * cover);
    return surface_out(col, cover, vec4<f32>(0.0, 0.0, 0.0, shaded), add, screen.srgb > 0.5);
}

// A glyph of a word's label: the mean share of the new dough over the
// glyph's stretch of the strip (`s0` to `s1` half widths along the word as
// drawn now) and the band across the label sits in; worked out once a
// glyph (in its vertex stage).
fn dough_glyph(idx: u32, s0: f32, s1: f32) -> f32 {
    let w = doughs[idx];
    if w.slot < 0 {
        return 0.0;
    }
    var sum = 0.0;
    for (var i = 0; i < 8; i = i + 1) {
        let s = dough_place(w, mix(s0, s1, (f32(i) + 0.5) / 8.0));
        for (var j = 0; j < 4; j = j + 1) {
            let t = mix(-0.45, 0.45, (f32(j) + 0.5) / 4.0);
            let at = dough_cells(w, s, t);
            sum = sum + dough_share(w, at.x, at.y);
        }
    }
    return sum / 32.0;
}

// A glyph's letter's coverage at atlas texel `at`: its own letter's alone
// (`own` its texels across), nothing outside its label's run (`run`).
fn glyph_cover(at: vec2<f32>, own: vec2<f32>, run: vec4<f32>) -> f32 {
    if at.x < own.x || at.x > own.y || at.y < run.y || at.y > run.w {
        return 0.0;
    }
    let lo = run.xy + vec2<f32>(0.5);
    let hi = run.zw - vec2<f32>(0.5);
    return textureSampleLevel(atlas, soft, clamp(at, lo, hi) / screen.atlas, 0.0).r;
}

// A glyph of a word's label at `p`: its halo (`shape.w` 0) or its letter
// (1), every halo drawn under every letter. The letter from the atlas in
// one ink, dark on light dough and light on dark (`DOUGH_INK_SPLIT`,
// eased over `DOUGH_INK_EASE` of it either way: as the front sweeps under
// a glyph its mean moves, and the ink crosses over smoothly); its halo a
// soft one in the other ink, always there (`DOUGH_HALO`, stronger while
// the ink crosses over), so a letter reads mid-way too. `strain.x` is the
// glyph's mean share of the new dough (`dough_glyph`), `color.xy` its own
// letter's texels across, `color2` its label's run's texels.
fn dough_ink(o: Out, p: vec2<f32>) -> vec4<f32> {
    let w = doughs[u32(o.shape.x)];
    let unit = max(w.unit, 1.0);
    let size = max(o.quad.zw - o.quad.xy, vec2<f32>(1.0));
    let tq = (p - o.quad.xy) / size;
    let texels = o.uv.zw - o.uv.xy;
    let at = mix(o.uv.xy, o.uv.zw, tq);
    let own = o.color.xy;
    let run = o.color2;
    let a = glyph_cover(at, own, run);
    let lum = dot(dough_mix(w.unsung, w.pushed, o.strain.x), vec3<f32>(0.2126, 0.7152, 0.0722));
    let dark = smoothstep(DOUGH_INK_SPLIT * (1.0 - DOUGH_INK_EASE), DOUGH_INK_SPLIT * (1.0 + DOUGH_INK_EASE), lum);
    if o.shape.w > 0.5 {
        let ink = mix(DOUGH_INK_LIGHT, DOUGH_INK_DARK, dark);
        return surface_out(ink, a, vec4<f32>(0.0), vec3<f32>(0.0), screen.srgb > 0.5);
    }
    // Full strength and grown wider wherever the ink is greyed by the
    // cross-over, easing back only near a full ink.
    let crossing = min(1.0, 3.0 * (1.0 - abs(2.0 * dark - 1.0)));
    // The halo: the letter grown about a point and a half (more while it
    // crosses over), round it.
    let grow = mix(DOUGH_HALO_GROW.x, DOUGH_HALO_GROW.y, crossing) * unit * texels.x / size.x;
    var ring = 0.0;
    for (var k = 0; k < 12; k = k + 1) {
        let ang = f32(k) * 0.5235988;
        for (var g = 1; g <= 2; g = g + 1) {
            let off = vec2<f32>(cos(ang), sin(ang)) * grow * f32(g) * 0.5;
            ring = max(ring, glyph_cover(at + off, own, run));
        }
    }
    // The halo's ink: whichever stands further from the letter's ink as
    // it is (mid-way over, a grey: dark round it while the grey is lighter
    // than the split, light once darker), crossing over between the two in
    // a narrow band of the grey round the split, never in one frame.
    let ink = mix(DOUGH_INK_LIGHT, DOUGH_INK_DARK, dark);
    let grey = dot(ink, vec3<f32>(0.2126, 0.7152, 0.0722));
    let to_dark = smoothstep(DOUGH_INK_SPLIT * (1.0 - DOUGH_HALO_BAND), DOUGH_INK_SPLIT * (1.0 + DOUGH_HALO_BAND), grey);
    let halo_ink = mix(DOUGH_INK_LIGHT, DOUGH_INK_DARK, to_dark);
    let halo = ring * (1.0 - a) * mix(DOUGH_HALO, 1.0, crossing);
    return surface_out(halo_ink, halo, vec4<f32>(0.0), vec3<f32>(0.0), screen.srgb > 0.5);
}