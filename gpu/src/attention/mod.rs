//! The flash attention the picture models and the vision network share
//! (an online softmax over tiles of keys, the scores never stored), over
//! heads of up to 128 values: `attention.wgsl` on f32 multiply-adds, and
//! where the GPU has cooperative matrices ([`Tiles`]) `attention_coop.wgsl`
//! on 16 × 16 or `attention8.wgsl` on Apple's 8 × 8 (`matrix8.wgsl`), their
//! inputs rounded to f16 ([`Flash`]). Like the shared multiply
//! ([`crate::gemm`]) they read and write through the program's tail (four
//! values of the queries' buffer, of the keys' and values', one value
//! written) and take their numbers by name ([`NUMBERS`]); where the
//! operands lie is in those numbers ([`Attention`]), so the picture models'
//! heads laid out one after another and the vision network's side by side
//! in each token's row are read by the same kernels.

use crate::gemm::Tiles;

/// The attention's numbers in their places (`attention.wgsl` says what each
/// is); a program declares them for its kernels
/// ([`crate::engine::wgsl_numbers`]). The dispatch's first block of
/// queries is [`X0`]'s.
pub(crate) const NUMBERS: [&str; 19] = [
    "fa_queries",
    "fa_keys",
    "fa_heads",
    "fa_group",
    "fa_q_at",
    "fa_k_at",
    "fa_v_at",
    "fa_out_at",
    "fa_out_ld",
    "fa_scale",
    "fa_causal",
    "fa_counted",
    "fa_x0",
    "fa_q_row",
    "fa_q_head",
    "fa_kv_row",
    "fa_kv_head",
    "fa_out_head",
    "fa_width",
];

/// The place of the queries' count (a dispatch's workgroups are counted
/// by it, [`Attention::groups`]).
pub(crate) const QUERIES: usize = 0;

/// The place of the dispatch's first block of queries (a dispatch cut into
/// slices along them).
pub(crate) const X0: usize = 12;

/// The widest head the kernels take.
pub(crate) const WIDEST: usize = 128;

/// Where one of an attention's operands lies: its first value, then a
/// token's row apart and a head's apart.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    pub(crate) at: usize,
    pub(crate) row: usize,
    pub(crate) head: usize,
}

/// An attention: `heads` heads of `width` values (a multiple of 4, at most
/// [`WIDEST`]), each of `queries` queries against `keys` keys (the first
/// `counted` of them seen; all of them before its own where `causal`), a
/// key head serving `group` query heads; the values lie as the keys do
/// from `values`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Attention {
    pub(crate) queries: usize,
    pub(crate) keys: usize,
    pub(crate) counted: usize,
    pub(crate) heads: usize,
    pub(crate) group: usize,
    pub(crate) width: usize,
    pub(crate) q: Layout,
    pub(crate) k: Layout,
    pub(crate) values: usize,
    pub(crate) out: Layout,
    pub(crate) scale: f32,
    pub(crate) causal: bool,
}

impl Attention {
    /// Its numbers, in [`NUMBERS`]' places (the first block of queries 0).
    pub(crate) fn numbers(&self) -> [usize; 19] {
        assert!(
            self.width.is_multiple_of(4) && self.width <= WIDEST,
            "heads of {} values",
            self.width
        );
        [
            self.queries,
            self.keys,
            self.heads,
            self.group,
            self.q.at,
            self.k.at,
            self.values,
            self.out.at,
            self.out.row,
            self.scale.to_bits() as usize,
            usize::from(self.causal),
            self.counted,
            0,
            self.q.row,
            self.q.head,
            self.k.row,
            self.k.head,
            self.out.head,
            self.width,
        ]
    }

    /// Its workgroups on `flash`'s kernel.
    pub(crate) fn groups(&self, flash: Flash) -> [u32; 3] {
        [
            self.queries.div_ceil(flash.queries()) as u32,
            self.heads as u32,
            1,
        ]
    }
}

/// The attention's kernels: on f32 multiply-adds, or on cooperative
/// matrices of 16 × 16 or of 8 × 8.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Flash {
    F32,
    Sixteen,
    Eight,
}

impl Flash {
    /// The kernel on `coop`'s tiles: on 16 × 16 the multiply's tiles'
    /// (`attention_coop.wgsl`); on Apple's 8 × 8 a kernel of their own
    /// (`attention8.wgsl`: the 16 × 16 one's shape there took 334 s of a
    /// 350 s picture on the M4 Max, and was wrong); without, the f32 one.
    pub(crate) fn on(coop: Option<Tiles>) -> Flash {
        match coop {
            Some(Tiles::Sixteen) => Flash::Sixteen,
            Some(Tiles::Eight) => Flash::Eight,
            None => Flash::F32,
        }
    }

    /// Its entry point.
    pub(crate) fn entry(self) -> &'static str {
        match self {
            Flash::F32 => "attention",
            Flash::Sixteen => "attention_coop",
            Flash::Eight => "attention8",
        }
    }

    /// The queries a workgroup takes.
    pub(crate) fn queries(self) -> usize {
        match self {
            Flash::F32 => 64,
            Flash::Sixteen => 128,
            Flash::Eight => 32,
        }
    }
}

/// The attention's kernels for `coop`'s tiles: the f32 one, and on tiles
/// [`Flash::on`]'s. A program puts them after the shared multiply's
/// ([`crate::gemm::kernels`]: the 16 × 16 kernel is made of its tiles).
pub(crate) fn kernels(coop: Option<Tiles>) -> Vec<String> {
    let mut parts = vec![include_str!("attention.wgsl").to_owned()];
    match coop {
        Some(tiles @ Tiles::Sixteen) => {
            parts.push(tiles.kernel(include_str!("attention_coop.wgsl")))
        }
        Some(Tiles::Eight) => {
            parts.push(include_str!("matrix8.wgsl").to_owned());
            parts.push(include_str!("attention8.wgsl").to_owned());
        }
        None => {}
    }
    parts
}

/// The 8 × 8 kernel on its matrices written out on f32s
/// (`matrix8_emulated.wgsl`), with the f32 one it shares its functions
/// with: for the tests, where the GPU has no 8 × 8 matrices of its own.
#[cfg(test)]
pub(crate) fn emulated_eight() -> [&'static str; 3] {
    [
        include_str!("attention.wgsl"),
        include_str!("matrix8_emulated.wgsl"),
        include_str!("attention8.wgsl"),
    ]
}
