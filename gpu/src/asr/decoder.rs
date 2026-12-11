//! The decoder's dispatches for pieces heard together, a sequence each:
//! the prompts all at once ([`Inner::prompt_ops`]), then a token a step
//! for each ([`Inner::step_ops`]).
//!
//! A step is five dispatches a layer: the row normed through its queries,
//! key and value (`qa_rows`); those normed and turned, into the cache and
//! attending in chunks of 128 positions (`qa_dec_attend`, a workgroup for
//! each row, key/value head and chunk); the chunks put together through
//! the output matrix, added to the row; the row normed through gate and
//! up to their product; and that through the down matrix, added to the
//! row. Then the last norm, the head (each workgroup's largest logit with
//! it), and each row's next token with its embedding: 143 dispatches a
//! step, where the kernels one at a time took 340. Each sums as those did
//! (a matrix's columns lane by lane, then in a tree; the attention in
//! chunks, then put together), so a step's tokens are theirs, whatever the
//! rows with it. While calibrating, which counts the matrices' inputs, a
//! step goes through the prompt's kernels instead ([`Inner::unfused_ops`]).

use super::ops::{blocks, each, matmul, matmul_cut, per_row, rows, After, Before, Mul, Op};
use super::{parts, Buf, Inner, Kernel, Shape};
use crate::engine::params;

impl Inner {
    /// The decoder over the prompts of `shape`'s pieces (`shape.rows` rows
    /// each in `X`), their keys and values into the cache, then each one's
    /// first token ([`Inner::next_ops`]).
    pub(super) fn prompt_ops(&self, ops: &mut Vec<Op>, shape: &Shape) {
        let r = shape.rows;
        self.unfused_ops(ops, shape, 0, r);
        self.next_ops(ops, shape, (r - 1, r), r);
    }

    /// One step for each of `shape`'s pieces: the token at `pos` (its
    /// embedding in `X`, a row each) through the decoder, the next at
    /// `pos + 1`.
    pub(super) fn step_ops(&self, ops: &mut Vec<Op>, shape: &Shape, pos: usize) {
        if self.stats.on {
            self.unfused_ops(ops, shape, pos, 1);
        } else {
            self.fused_ops(ops, shape, pos);
        }
        self.next_ops(ops, shape, (0, 1), pos + 1);
    }

    /// The decoder's layers for a step, fused (see the module's doc).
    pub(super) fn fused_ops(&self, ops: &mut Vec<Op>, shape: &Shape, pos: usize) {
        let (b, d) = (shape.pieces, &self.d);
        let (dim, ff, kv) = (d.dim, d.ff, d.kv());
        let seq = shape.cache();
        let chunk_at = b * seq;
        let chunks = (pos + 1).div_ceil(128);
        for (l, layer) in self.tensors.dec.iter().enumerate() {
            rows(
                ops,
                &Mul::dense(
                    Buf::X,
                    Buf::QkvD,
                    (b, d.qkv(), dim),
                    layer.qkv,
                    None,
                    After::Store,
                ),
                Before::Norm(layer.norm),
            );
            ops.push(Op {
                kernel: Kernel::DecAttend,
                buffers: [Buf::QkvD, Buf::Small, Buf::Cache, Buf::Spare],
                params: params(&[
                    pos,
                    l * shape.positions * kv,
                    seq,
                    shape.positions,
                    0,
                    0,
                    layer.q_norm,
                    layer.k_norm,
                    self.tensors.rope,
                    chunk_at,
                ]),
                groups: [b as u32, d.kv_heads as u32, chunks as u32],
                cost: crate::pace::Cost::UNESTIMATED,
            });
            rows(
                ops,
                &Mul {
                    from: (Buf::Cache, chunk_at, parts(d)),
                    ..Mul::dense(
                        Buf::Cache,
                        Buf::X,
                        (b, dim, d.heads * d.head),
                        layer.o,
                        None,
                        After::Add,
                    )
                },
                Before::Join { chunks },
            );
            rows(
                ops,
                &Mul {
                    to: (Buf::Act, 0, ff),
                    ..Mul::dense(
                        Buf::X,
                        Buf::Act,
                        (b, 2 * ff, dim),
                        layer.gate_up,
                        None,
                        After::SwiGlu,
                    )
                },
                Before::Norm(layer.post_norm),
            );
            rows(
                ops,
                &Mul::dense(Buf::Act, Buf::X, (b, dim, ff), layer.down, None, After::Add),
                Before::Plain,
            );
        }
    }

    /// The decoder's layers through the kernels one at a time, for `n`
    /// rows a piece of `shape`'s at positions from `start` (the prompts:
    /// from 0; a step: one): each matrix's input written out (what
    /// calibrating counts), the keys and values into the cache.
    pub(super) fn unfused_ops(&self, ops: &mut Vec<Op>, shape: &Shape, start: usize, n: usize) {
        let (b, d) = (shape.pieces, &self.d);
        let (dim, ff, kv, qkv, q) = (d.dim, d.ff, d.kv(), d.qkv(), d.heads * d.head);
        let rows = b * n;
        let seq = shape.cache();
        let rope = self.tensors.rope;
        for (l, layer) in self.tensors.dec.iter().enumerate() {
            per_row(
                ops,
                Kernel::RmsNorm,
                [Buf::X, Buf::Small, Buf::Xn],
                rows,
                &[rows, dim, layer.norm, 0, dim],
            );
            matmul(
                ops,
                &Mul::dense(
                    Buf::Xn,
                    Buf::QkvD,
                    (rows, qkv, dim),
                    layer.qkv,
                    None,
                    After::Store,
                ),
                n,
            );
            each(
                ops,
                Kernel::HeadNormRope,
                [Buf::Small, Buf::Small, Buf::QkvD],
                rows * d.heads,
                &[rows, qkv, 0, d.heads, layer.q_norm, start, rope, n],
            );
            each(
                ops,
                Kernel::HeadNormRope,
                [Buf::Small, Buf::Small, Buf::QkvD],
                rows * d.kv_heads,
                &[rows, qkv, q, d.kv_heads, layer.k_norm, start, rope, n],
            );
            // The keys as qa_dec_attention keeps them (each of a key's
            // values the positions' side by side), then the values.
            let (cache, positions) = (l * shape.positions * kv, shape.positions);
            let width = kv / 2;
            each(
                ops,
                Kernel::Copy,
                [Buf::QkvD, Buf::Small, Buf::Cache],
                rows * width,
                &[rows, width, q, qkv, cache + start, 1, n, seq, positions],
            );
            each(
                ops,
                Kernel::Copy,
                [Buf::QkvD, Buf::Small, Buf::Cache],
                rows * width,
                &[
                    rows,
                    width,
                    q + width,
                    qkv,
                    cache + positions * width + start * width,
                    width,
                    n,
                    seq,
                ],
            );
            ops.push(Op {
                kernel: Kernel::DecAttention,
                buffers: [Buf::QkvD, Buf::Cache, Buf::AttnD, Buf::Spare],
                params: params(&[n, start, cache, seq, positions]),
                groups: [n.div_ceil(64) as u32, d.heads as u32, b as u32],
                cost: crate::pace::Cost::UNESTIMATED,
            });
            // Long matrices cut in parts (their sums in `Gu`, unused
            // here).
            matmul_cut(
                ops,
                &Mul::dense(
                    Buf::AttnD,
                    Buf::X,
                    (rows, dim, q),
                    layer.o,
                    None,
                    After::Add,
                ),
                n,
                Buf::Gu,
            );
            per_row(
                ops,
                Kernel::RmsNorm,
                [Buf::X, Buf::Small, Buf::Xn],
                rows,
                &[rows, dim, layer.post_norm, 0, dim],
            );
            matmul(
                ops,
                &Mul::dense(
                    Buf::Xn,
                    Buf::Gu,
                    (rows, 2 * ff, dim),
                    layer.gate_up,
                    None,
                    After::Store,
                ),
                n,
            );
            each(
                ops,
                Kernel::SwiGlu,
                [Buf::Gu, Buf::Small, Buf::Act],
                rows * ff,
                &[rows],
            );
            matmul_cut(
                ops,
                &Mul::dense(
                    Buf::Act,
                    Buf::X,
                    (rows, dim, ff),
                    layer.down,
                    None,
                    After::Add,
                ),
                n,
                Buf::Gu,
            );
        }
    }

    /// Each piece's next token from its row `last` of `X` (`stride` rows
    /// a piece): the last norm, the head, and the token (to its place
    /// `place` in `Tokens`, its embedding to `X`'s first rows, a row a
    /// piece).
    pub(super) fn next_ops(
        &self,
        ops: &mut Vec<Op>,
        shape: &Shape,
        (last, stride): (usize, usize),
        place: usize,
    ) {
        let (b, d) = (shape.pieces, &self.d);
        let (dim, blocks) = (d.dim, blocks(d));
        per_row(
            ops,
            Kernel::RmsNorm,
            [Buf::X, Buf::Small, Buf::Last],
            b,
            &[b, dim, self.tensors.norm, last * dim, stride * dim],
        );
        rows(
            ops,
            &Mul::dense(
                Buf::Last,
                Buf::Logits,
                (b, d.vocab, dim),
                self.tensors.head,
                None,
                After::Argmax { stride: 2 * blocks },
            ),
            Before::Plain,
        );
        ops.push(Op {
            kernel: Kernel::ArgmaxEmbed,
            buffers: [Buf::Best, Buf::Small, Buf::Tokens, Buf::X],
            params: params(&[
                blocks,
                place,
                shape.positions,
                self.tensors.embed.at,
                self.tensors.embed.format.bits() as usize,
            ]),
            groups: [b as u32, 1, 1],
            cost: crate::pace::Cost::UNESTIMATED,
        });
    }
}
