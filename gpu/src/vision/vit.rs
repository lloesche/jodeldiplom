//! A DINOv2 transformer block, as Depth Anything 3's, Depth Pro's and
//! InfiniSplat's encoders have it: LayerNorm, attention, a layer scale;
//! LayerNorm, an MLP, a layer scale (the scales folded into the layers
//! before them).

use jodel_tensors::Tensors;

use super::ops::{Attend, Img, Plan, ADD, GELU};
use super::{At, Named};

/// Block `prefix`'s weights (`prefix.norm1`, `.attn.qkv`, `.attn.proj`,
/// `.norm2`, `.mlp.fc1`, `.mlp.fc2`, the layer scales `.ls1`, `.ls2`),
/// `c` wide.
pub(super) fn block_weights(
    t: &dyn Tensors,
    w: &mut Named,
    prefix: &str,
    c: usize,
) -> Result<(), String> {
    let n = |s: &str| format!("{prefix}.{s}");
    for norm in ["norm1", "norm2"] {
        w.vector(t, &n(&format!("{norm}.weight")), c)?;
        w.vector(t, &n(&format!("{norm}.bias")), c)?;
    }
    w.linear(t, &n("attn.qkv"), (c, 3 * c), true, None)?;
    let ls1 = t.get(&n("ls1.gamma"), &[c])?;
    let ls2 = t.get(&n("ls2.gamma"), &[c])?;
    w.linear(t, &n("attn.proj"), (c, c), true, Some(&ls1))?;
    w.linear(t, &n("mlp.fc1"), (c, 4 * c), true, None)?;
    w.linear(t, &n("mlp.fc2"), (4 * c, c), true, Some(&ls2))
}

/// The buffers a block works in, for `n` tokens `c` wide: the tokens
/// (changed in place), them normed, the queries, keys and values side by
/// side, the attention's output, the MLP's hidden layer. The tokens are
/// `views` pictures' one after another, `n / views` each, and attend only
/// within their own picture.
#[derive(Clone, Copy, Debug)]
pub(super) struct Buffers {
    pub x: usize,
    pub xn: usize,
    pub qkv: usize,
    pub att: usize,
    pub up: usize,
    pub n: usize,
    pub c: usize,
    pub views: usize,
}

impl Buffers {
    /// The buffers for `n` tokens `c` wide (one picture's), made in `p`.
    pub(super) fn new(p: &mut Plan, n: usize, c: usize) -> Buffers {
        Buffers {
            x: p.buffer(n * c),
            xn: p.buffer(n * c),
            qkv: p.buffer(n * 3 * c),
            att: p.buffer(n * c),
            up: p.buffer(n * 4 * c),
            n,
            c,
            views: 1,
        }
    }

    /// Buffer `buf` as the tokens, `c` wide.
    pub(super) fn rows(&self, buf: usize, c: usize) -> Img {
        Img::rows(buf, self.n, c)
    }
}

/// The tokens in `b` through block `prefix` (`heads` of 64, LayerNorms of
/// `eps`); `turn` is given the queries, keys and values (side by side in
/// `b.qkv`) before they attend (Depth Anything 3's per-head norms and
/// rotary positions).
pub(super) fn block(
    p: &mut Plan,
    w: &dyn At,
    prefix: &str,
    b: &Buffers,
    (heads, eps): (usize, f32),
    turn: impl FnOnce(&mut Plan),
) {
    let at = |s: &str| w.at(&format!("{prefix}.{s}"));
    let (c, n) = (b.c, b.n);
    let (x, xn) = (b.rows(b.x, c), b.rows(b.xn, c));
    let qkv = b.rows(b.qkv, 3 * c);
    p.layernorm(x, xn, at("norm1.weight"), at("norm1.bias"), eps);
    p.linear(xn, at("attn.qkv.weight"), Some(at("attn.qkv.bias")), qkv, 0);
    turn(p);
    assert_eq!(c % heads, 0, "a width the heads share");
    assert_eq!(n % b.views, 0, "the pictures' tokens alike");
    let d = c / heads;
    let per = n / b.views;
    for view in 0..b.views {
        let view_rows = |img: Img| img.tokens(view * per, per);
        p.attend(&Attend {
            q: view_rows(qkv),
            k: view_rows(Img { off: c, ..qkv }),
            v: view_rows(Img { off: 2 * c, ..qkv }),
            out: view_rows(b.rows(b.att, c)),
            nq: per,
            nk: per,
            heads,
            d,
            scale: (d as f32).powf(-0.5),
        });
    }
    let proj = (at("attn.proj.weight"), Some(at("attn.proj.bias")));
    p.linear(b.rows(b.att, c), proj.0, proj.1, x, ADD);
    p.layernorm(x, xn, at("norm2.weight"), at("norm2.bias"), eps);
    let up = b.rows(b.up, 4 * c);
    p.linear(xn, at("mlp.fc1.weight"), Some(at("mlp.fc1.bias")), up, GELU);
    p.linear(up, at("mlp.fc2.weight"), Some(at("mlp.fc2.bias")), x, ADD);
}
