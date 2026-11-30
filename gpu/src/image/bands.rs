//! The decoder's last two stages in bands of rows, for a drawer whose room
//! does not hold them whole ([`super::vae::Fit::Bands`]): each stage is
//! the upsampling's convolution (the input doubled) and the block's three
//! resnets, the last one with the output's norm and convolution too. Whole,
//! the last stage of a picture of 1344 × 768 held 2 GiB of maps (the
//! upsampling's output, 256 channels at full size, and the resnets' maps
//! of 128); in bands its maps are a band's rows, and the stage's input and
//! output are held whole (at 1344 × 768, the 256 channels at half size:
//! 252 MiB).
//!
//! Every resnet takes a group norm whose statistics are the whole map's, so
//! a band cannot be finished before the maps before it are whole. A stage
//! is planned in passes, one for each group norm, over every band in turn:
//! each band's maps worked out from the stage's input (a band of its rows,
//! with as many rows above and below as the convolutions on the way
//! reach), as far as the map the norm is of, and the norm's partial sums
//! taken of the band's own pixels; then the sums merged. The last pass
//! works the bands out to the end and copies each one's own rows into the
//! stage's output. The values are the whole stage's, bit for bit:
//!
//! - a band's convolutions read their rows above and below where they
//!   are, so every row a band keeps is made from the rows it is made from
//!   whole (a convolution pads a band's edge with zeros, as it pads the
//!   picture's; the rows that touches, as many as there are convolutions
//!   on the way, are not kept);
//! - a band starts where a tile of the matrix multiply (128 pixels) starts
//!   whole, so each pixel's products are added as whole;
//! - the norm's partial sums are taken a chunk of [`GN_CHUNK`] pixels at a
//!   time, each chunk's where the whole map's are, the band reaching a
//!   chunk's end past its own rows; they are merged in one dispatch, as
//!   whole.
//!
//! The price is the passes: a stage's convolutions are made again for
//! each norm after them (seven norms in the last stage, six in the one
//! before), about six times the two stages' work (at 1344 × 768 39 TFLOP
//! more, a picture's 148 TFLOP become 187: on the RTX 5080 it takes 4.9 s
//! where it takes 3.6 s whole). The decoder before them runs whole, its maps at
//! most 126 MiB there: the middle block's attention over every latent
//! pixel (its scores a band of queries at a time, each row's its own) and
//! the first two blocks, at an eighth and a quarter of the picture's size.

use super::plan::{At, Conv, Mat, Norm, Plan, Tail, GN_CHUNK};
use super::vae::{padded, Map, Resnet, Slots, EPS, GROUPS};

/// A band's maps: the upsampling's output, a resnet's inner map (its first
/// convolution's output) and its output. The last convolution writes into
/// the upsampling's (no longer read by then).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Up = 0,
    Inner = 1,
    Out = 2,
}

const ROLES: [Role; 3] = [Role::Up, Role::Inner, Role::Out];

/// A convolution of a stage: its weights, the map it reads (`None`: the
/// stage's input, doubled) and writes, its size, what becomes of its
/// products, the group norm (and SiLU) taken on its input, and how many 3 × 3
/// convolutions its output is from the stage's input (one row lost at a
/// band's edge each).
struct Step<'v> {
    w: &'v Mat,
    from: Option<Role>,
    to: Role,
    size: usize,
    tail: Tail,
    norm: Option<StepNorm>,
    depth: usize,
}

/// The group norm a step takes on its input: the norm's number in the
/// stage, its weights' and biases' places.
#[derive(Clone, Copy)]
struct StepNorm {
    index: usize,
    weights: (usize, usize),
}

/// A group norm of a stage: the map it is of, and the step that made it.
struct Group {
    of: Role,
    after: usize,
}

/// A stage: its steps, its group norms, each map's channels, and the map
/// it ends in.
pub(crate) struct Stage<'v> {
    steps: Vec<Step<'v>>,
    groups: Vec<Group>,
    channels: [usize; 3],
    out: Role,
}

impl<'v> Stage<'v> {
    /// The upsampling `up` (`cin` channels) and `resnets`, then, where
    /// given, the output's norm and convolution (`last`).
    pub(crate) fn new(
        up: &'v Mat,
        cin: usize,
        resnets: &'v [Resnet],
        last: Option<((usize, usize), &'v Mat)>,
    ) -> Stage<'v> {
        let cout = resnets.last().map_or(cin, |r| r.cout);
        let mut s = Stage {
            steps: Vec::new(),
            groups: Vec::new(),
            channels: [cin, cout, cout],
            out: Role::Up,
        };
        s.step(up, None, Role::Up, 3, Tail::Store, None);
        let mut x = Role::Up;
        for r in resnets {
            let n1 = s.group(x, r.norm1);
            s.step(&r.conv1, Some(x), Role::Inner, 3, Tail::Store, Some(n1));
            let n2 = s.group(Role::Inner, r.norm2);
            let out = match &r.shortcut {
                Some(sc) => {
                    assert_eq!(x, Role::Up, "a shortcut only out of the upsampling");
                    s.step(sc, Some(x), Role::Out, 1, Tail::Store, None);
                    Role::Out
                }
                None => x,
            };
            s.step(&r.conv2, Some(Role::Inner), out, 3, Tail::Add, Some(n2));
            x = out;
        }
        if let Some((norm, conv)) = last {
            assert_eq!(
                x,
                Role::Out,
                "the last convolution into the upsampling's map"
            );
            let n = s.group(x, norm);
            s.step(conv, Some(x), Role::Up, 3, Tail::Store, Some(n));
            s.channels[0] = cin.max(conv.n);
            x = Role::Up;
        }
        s.out = x;
        s
    }

    /// The group norm of `of` as it is now, with its weights and biases.
    fn group(&mut self, of: Role, weights: (usize, usize)) -> StepNorm {
        let after = self.steps.len() - 1;
        self.groups.push(Group { of, after });
        StepNorm {
            index: self.groups.len() - 1,
            weights,
        }
    }

    fn step(
        &mut self,
        w: &'v Mat,
        from: Option<Role>,
        to: Role,
        size: usize,
        tail: Tail,
        norm: Option<StepNorm>,
    ) {
        let reach = usize::from(size == 3);
        let depth = from.map_or(0, |f| self.depth_of(f)) + reach;
        self.steps.push(Step {
            w,
            from,
            to,
            size,
            tail,
            norm,
            depth,
        });
    }

    /// The depth of the map `role` as the steps so far leave it.
    fn depth_of(&self, role: Role) -> usize {
        (self.steps.iter().rev())
            .find(|s| s.to == role)
            .map_or(0, |s| s.depth)
    }

    /// The channels of `role`'s map.
    fn channels(&self, role: Role) -> usize {
        self.channels[role as usize]
    }

    /// The channels it ends in.
    pub(crate) fn out_channels(&self) -> usize {
        self.steps.last().expect("a step").w.n
    }
}

/// What a pass does with each band once its steps are made: the partial
/// sums of a group norm (its number), or its own rows copied out.
#[derive(Clone, Copy)]
enum Then {
    Stats(usize),
    Copy(At),
}

/// The rows of a band at the least ([`plan_stage`] with no rows given).
const LEAST_ROWS: usize = 8;

/// Plans `stage` in bands into `p`: from `input` (whole) to `output`
/// (whole: the stage's output map's rows one after another), its bands'
/// maps in `free` (slots of the plan, each taken as large as it is where
/// that holds a band of [`LEAST_ROWS`] rows, else made larger), its norms'
/// statistics through `s`. Each pass's bands are as tall as its maps fit
/// those slots, or `rows` tall where given.
pub(crate) fn plan_stage(
    p: &mut Plan,
    s: Slots,
    stage: &Stage,
    (input, output): (Map, At),
    free: &[u8],
    rows: Option<usize>,
) {
    let (h, w) = (2 * input.h, 2 * input.w);
    p.need(output.slot, output.off + h * w * stage.out_channels());
    let chunks = (h * w).div_ceil(GN_CHUNK);
    p.need(s.stats, stage.groups.len() * 2 * GROUPS);
    let mut planner = Bands {
        p,
        stage,
        input,
        h,
        w,
        rows,
        stats: s.stats,
    };
    for (k, g) in stage.groups.iter().enumerate() {
        let slots = planner.slots(g.after + 1, free);
        planner.pass(g.after + 1, &slots, Then::Stats(k), s.part);
        planner.p.gn_reduce(
            chunks,
            At::new(s.part, 0),
            At::new(s.stats, k * 2 * GROUPS),
            EPS,
        );
    }
    // The last pass: the output's slot is not a band's.
    let free: Vec<u8> = (free.iter().copied())
        .filter(|&f| f != output.slot)
        .collect();
    let all = stage.steps.len();
    let slots = planner.slots(all, &free);
    planner.pass(all, &slots, Then::Copy(output), s.part);
}

/// A stage being planned in bands: its input, its maps' rows and columns,
/// the band height asked for, where its norms' statistics go.
struct Bands<'p, 's, 'v> {
    p: &'p mut Plan,
    stage: &'s Stage<'v>,
    input: Map,
    h: usize,
    w: usize,
    rows: Option<usize>,
    stats: u8,
}

impl Bands<'_, '_, '_> {
    /// The f32s a row of `role`'s map takes.
    fn row(&self, role: Role) -> usize {
        self.w * padded(self.stage.channels(role))
    }

    /// Each role the first `upto` steps write, and the slot of `free`
    /// its band is in: the largest maps in the largest slots.
    fn slots(&self, upto: usize, free: &[u8]) -> Vec<(Role, u8)> {
        let mut roles: Vec<Role> = ROLES
            .into_iter()
            .filter(|r| self.stage.steps[..upto].iter().any(|s| s.to == *r))
            .collect();
        roles.sort_by_key(|&r| std::cmp::Reverse(self.row(r)));
        let mut slots = free.to_vec();
        slots.sort_by_key(|&f| std::cmp::Reverse(self.p.slots[usize::from(f)]));
        assert!(slots.len() >= roles.len(), "a slot for each band's map");
        roles.into_iter().zip(slots).collect()
    }

    /// A pass over every band: the first `upto` steps, then `then`; each
    /// band's maps in `slots`, the norm's partial sums in `part`.
    fn pass(&mut self, upto: usize, slots: &[(Role, u8)], then: Then, part: u8) {
        let (h, w) = (self.h, self.w);
        let depth = self.stage.steps[..upto]
            .iter()
            .map(|s| s.depth)
            .max()
            .unwrap_or(0);
        // The rows a band reaches past its own: the convolutions' on the
        // way, and for a norm's sums the rest of the chunk its last pixel
        // is in.
        let slack = match then {
            Then::Stats(_) => (GN_CHUNK - 1).div_ceil(w),
            Then::Copy(_) => 0,
        };
        // A band's first row: whole tiles of 128 pixels before it, and even
        // (its input's rows are half its own).
        let align = lcm(2, 128 / gcd(w, 128));
        let fits = slots
            .iter()
            .map(|&(role, slot)| self.p.slots[usize::from(slot)] / self.row(role))
            .min()
            .unwrap_or(h);
        let own = self
            .rows
            .unwrap_or_else(|| fits.saturating_sub(2 * depth + slack + align))
            .max(LEAST_ROWS)
            .min(h);
        let slot = |role: Role| -> u8 {
            slots
                .iter()
                .find(|(r, _)| *r == role)
                .map(|&(_, s)| s)
                .expect("a slot for the role")
        };
        for first in (0..h).step_by(own) {
            let last = (first + own).min(h);
            let top = first.saturating_sub(depth) / align * align;
            let bottom = (last + depth + slack).next_multiple_of(2).min(h);
            let rows = bottom - top;
            for &(role, s) in slots {
                self.p.need(s, rows * self.row(role));
            }
            for step in &self.stage.steps[..upto] {
                self.conv(step, (top, rows), &slot);
            }
            match then {
                Then::Stats(k) => {
                    let of = self.stage.groups[k].of;
                    let c = self.stage.channels(of);
                    let c0 = (first * w).div_ceil(GN_CHUNK);
                    let c1 = (last * w).div_ceil(GN_CHUNK);
                    if c1 > c0 {
                        let (p0, p1) = (c0 * GN_CHUNK, (c1 * GN_CHUNK).min(h * w));
                        // The chunks' pixels all made right in this band:
                        // what holds the values to the whole map's.
                        let made = if bottom < h { bottom - depth } else { h };
                        assert!(p1 <= made * w, "a chunk past the band's rows");
                        self.p.gn_part(
                            (p1 - p0, c),
                            At::new(slot(of), (p0 - top * w) * c),
                            At::new(part, 0),
                            c0,
                        );
                    }
                }
                Then::Copy(to) => {
                    // The last convolution writes its rows `out_channels`
                    // apart, as the output holds them.
                    let out = self.stage.out;
                    let width = w * self.stage.out_channels();
                    self.p.copy(
                        last - first,
                        width,
                        (At::new(slot(out), (first - top) * width), width),
                        (to.plus(first * width), width),
                    );
                }
            }
        }
    }

    /// `step` over the band of `rows` rows from row `top` (its maps' slots
    /// by `slot`).
    fn conv(&mut self, step: &Step, (top, rows): (usize, usize), slot: &dyn Fn(Role) -> u8) {
        let conv = match step.from {
            None => {
                let i = self.input;
                Conv {
                    input: At::new(i.slot, (top / 2) * i.w * padded(i.c)),
                    h: rows / 2,
                    w: i.w,
                    cin: padded(i.c),
                    size: step.size,
                    stride: 1,
                    pad: 1,
                    trail: 1,
                    up: true,
                }
            }
            Some(role) => {
                let pad = step.size / 2;
                Conv {
                    input: At::new(slot(role), 0),
                    h: rows,
                    w: self.w,
                    cin: padded(self.stage.channels(role)),
                    size: step.size,
                    stride: 1,
                    pad,
                    trail: pad,
                    up: false,
                }
            }
        };
        let norm = step.norm.map(|StepNorm { index, weights }| {
            let c = step.from.map_or(self.input.c, |r| self.stage.channels(r));
            Norm {
                stats: At::new(self.stats, index * 2 * GROUPS),
                weight: weights.0,
                bias: weights.1,
                group: c / GROUPS,
                silu: true,
            }
        });
        self.p
            .conv(conv, step.w, At::new(slot(step.to), 0), step.tail, norm);
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a, b) * b
}
