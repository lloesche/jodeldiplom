//! The vision kernels through naga's validation and its Metal writer
//! (on any machine); the matrix multiplies (convolutions, linear layers,
//! attention) against the processor on both precisions (where there is a
//! usable GPU); and a checkpoint of ones for the plans' checks.

use super::net::Net;
use super::ops::{self, Attend, ConvW, Img};
use super::*;
use crate::engine::{Input, Output};
use crate::Precision;

#[test]
fn the_kernels_validate_and_write_for_metal() {
    crate::gemm::tests::check_sources(
        source,
        |coop| Kernel::on(coop).iter().map(|k| k.entry()).collect(),
        &[
            "gemm_coop",
            "gemm_coop_rows",
            "attention_coop",
            "attention8",
        ],
    );
}

/// Values in -1..1, the same sequence for the same seed.
fn values(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as f32 / u32::MAX as f32 * 2.0 - 1.0
        })
        .collect()
}

/// GELU with the error function (Abramowitz and Stegun's 7.1.26, as the
/// kernels take it), in f64.
fn gelu(x: f64) -> f64 {
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf = x.signum() * (1.0 - poly * (-z * z).exp());
    0.5 * x * (1.0 + erf)
}

/// A plan `build` makes (given its input's buffer, it gives back its
/// output's buffer) on the weights `weights`, `input` written first and
/// `count` f32s of the output read back; `None` without a usable GPU.
fn run(
    weights: &[f32],
    precision: Precision,
    input: &[f32],
    count: usize,
    build: impl FnOnce(&mut Plan, usize) -> usize,
) -> Option<Vec<f32>> {
    run_packed((weights, false), precision, input, count, build)
}

/// [`run`] on weights whose matrices are f16 where `weights.1` (a halving
/// packer's: [`Net::new`]).
fn run_packed(
    weights: (&[f32], bool),
    precision: Precision,
    input: &[f32],
    count: usize,
    build: impl FnOnce(&mut Plan, usize) -> usize,
) -> Option<Vec<f32>> {
    if let Err(e) = &crate::chosen().adapter {
        eprintln!("no usable GPU ({e}): skipped");
        return None;
    }
    let mut net = Net::new("vision test", weights, 0, precision).unwrap();
    let mut plan = Plan::new();
    let x = plan.buffer(input.len());
    let out = build(&mut plan, x);
    net.plan(&plan, &[], count).unwrap();
    let input = Input {
        buf: x,
        at: 0,
        values: input,
    };
    let output = Output {
        buf: out,
        first: 0,
        count,
    };
    Some(net.run(input, output).unwrap())
}

/// `got` against `want`: at most `tolerance` off over `want`'s largest
/// value (f16's inputs on the fast path: their rounding, 2⁻¹¹ of each, adds
/// up over a sum, but stays far below a hundredth).
fn close(what: &str, got: &[f32], want: &[f64], precision: Precision) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-9);
    let worst = (got.iter().zip(want))
        .map(|(&g, &w)| (f64::from(g) - w).abs())
        .fold(0f64, f64::max)
        / scale;
    let tolerance = match precision {
        Precision::Fast => 1e-2,
        Precision::Full => 1e-5,
    };
    assert!(
        worst <= tolerance,
        "{what} on {precision:?}: {worst:e} off over the largest"
    );
}

/// A convolution on the processor: `x` (views × h × w × cin) by `w`
/// (`[(ky·size + kx)·cin + ci][cout]`), its bias, as `ops` flags say.
#[allow(clippy::too_many_arguments)]
fn conv_cpu(
    x: &[f32],
    (views, h, w, cin): (usize, usize, usize, usize),
    wts: &[f32],
    bias: &[f32],
    (cout, size, stride, pad): (usize, usize, usize, usize),
    flags: u32,
    before: &[f32],
) -> Vec<f64> {
    let oh = (h + 2 * pad - size) / stride + 1;
    let ow = (w + 2 * pad - size) / stride + 1;
    let at = |i: isize, n: usize| -> Option<usize> {
        let i = if flags & ops::REFLECT != 0 {
            if i < 0 {
                -i
            } else if i >= n as isize {
                2 * n as isize - 2 - i
            } else {
                i
            }
        } else {
            i
        };
        (0..n as isize).contains(&i).then_some(i as usize)
    };
    let mut out = Vec::with_capacity(views * oh * ow * cout);
    for v in 0..views {
        for oy in 0..oh {
            for ox in 0..ow {
                for c in 0..cout {
                    let mut s = bias.get(c).map_or(0.0, |&b| f64::from(b));
                    for ky in 0..size {
                        for kx in 0..size {
                            let iy = at((oy * stride + ky) as isize - pad as isize, h);
                            let ix = at((ox * stride + kx) as isize - pad as isize, w);
                            let (Some(iy), Some(ix)) = (iy, ix) else {
                                continue;
                            };
                            for ci in 0..cin {
                                let mut a = x[((v * h + iy) * w + ix) * cin + ci];
                                if flags & ops::RELU_IN != 0 {
                                    a = a.max(0.0);
                                }
                                let k = (ky * size + kx) * cin + ci;
                                s += f64::from(a) * f64::from(wts[k * cout + c]);
                            }
                        }
                    }
                    if flags & ops::ADD != 0 {
                        s += f64::from(before[out.len()]);
                    }
                    if flags & ops::GELU != 0 {
                        s = gelu(s);
                    }
                    if flags & ops::RELU != 0 {
                        s = s.max(0.0);
                    }
                    out.push(s);
                }
            }
        }
    }
    out
}

/// Convolutions with their patches read where they lie (three channels a
/// pixel, the edge reflected, stride 2; eight channels, zeros past the
/// edge, two views, columns past one tile, added to what is there), a
/// linear layer (a 1 × 1 one) with GELU, and a transposed convolution of
/// stride 2, each against the processor.
#[test]
fn convolutions_match_the_processor() {
    for precision in [Precision::Full, Precision::Fast] {
        // Three channels, stride 2, reflected, ReLU on the way in.
        let (h, w, cin, cout) = (13, 11, 3, 10);
        let x = values(h * w * cin, 1);
        let wts = values(9 * cin * cout, 2);
        let bias = values(cout, 3);
        let mut weights = wts.clone();
        weights.extend(&bias);
        let flags = ops::REFLECT | ops::RELU_IN;
        let want = conv_cpu(&x, (1, h, w, cin), &wts, &bias, (cout, 3, 2, 1), flags, &[]);
        let Some(got) = run(&weights, precision, &x, want.len(), |p, xb| {
            let cw = ConvW {
                at: 0,
                bias: Some(wts.len()),
                cin,
                cout,
                k: 3,
                stride: 2,
                pad: 1,
                up: 1,
            };
            let out = p.buffer(want.len());
            p.conv(
                Img::new(xb, 1, h, w, cin),
                &cw,
                Img::new(out, 1, 7, 6, cout),
                flags,
            );
            out
        }) else {
            return;
        };
        close("3 channels, stride 2, reflected", &got, &want, precision);

        // Eight channels, two views, 130 columns, added to what is there.
        let (views, h, w, cin, cout) = (2, 9, 10, 8, 130);
        let pixels = views * h * w;
        let mut input = values(pixels * cin, 4);
        let before = values(pixels * cout, 5);
        input.extend(&before);
        let wts = values(9 * cin * cout, 6);
        let flags = ops::ADD | ops::RELU;
        let want = conv_cpu(
            &input,
            (views, h, w, cin),
            &wts,
            &[],
            (cout, 3, 1, 1),
            flags,
            &before,
        );
        let got = run(&wts, precision, &input, want.len(), |p, xb| {
            let cw = ConvW {
                at: 0,
                bias: None,
                cin,
                cout,
                k: 3,
                stride: 1,
                pad: 1,
                up: 1,
            };
            let out = p.buffer(want.len());
            let into = Img::new(out, views, h, w, cout);
            let first = Img {
                off: pixels * cin,
                ..into
            };
            p.copy_img(Img { buf: xb, ..first }, into, false);
            p.conv(Img::new(xb, views, h, w, cin), &cw, into, flags);
            out
        })
        .unwrap();
        close("8 channels, added", &got, &want, precision);

        // A linear layer: 300 rows of 72 (a stride of 80) into 40, GELU.
        let (rows, ins, ld, outs) = (300, 72, 80, 40);
        let x = values(rows * ld, 7);
        let wts = values(ins * outs, 8);
        let bias = values(outs, 9);
        let mut weights = wts.clone();
        weights.extend(&bias);
        let dense: Vec<f32> = (0..rows * ins).map(|i| x[i / ins * ld + i % ins]).collect();
        let want = conv_cpu(
            &dense,
            (1, 1, rows, ins),
            &wts,
            &bias,
            (outs, 1, 1, 0),
            ops::GELU,
            &[],
        );
        let got = run(&weights, precision, &x, want.len(), |p, xb| {
            let out = p.buffer(want.len());
            let from = Img {
                ld,
                ..Img::rows(xb, rows, ins)
            };
            p.linear(
                from,
                0,
                Some(wts.len()),
                Img::rows(out, rows, outs),
                ops::GELU,
            );
            out
        })
        .unwrap();
        close("linear, GELU", &got, &want, precision);

        // A transposed convolution, stride 2: 5 × 6 of 12 into 10 × 12 of 7.
        let (h, w, cin, cout, up) = (5, 6, 12, 7, 2);
        let x = values(h * w * cin, 10);
        let wts = values(cin * cout * up * up, 11);
        let bias = values(cout, 12);
        let mut weights = wts.clone();
        weights.extend(&bias);
        let mut want = vec![0f64; h * up * w * up * cout];
        for y in 0..h * up {
            for xx in 0..w * up {
                for c in 0..cout {
                    let col = ((y % up) * up + xx % up) * cout + c;
                    let px = (y / up) * w + xx / up;
                    let s: f64 = (0..cin)
                        .map(|ci| {
                            f64::from(x[px * cin + ci]) * f64::from(wts[ci * cout * up * up + col])
                        })
                        .sum();
                    want[(y * w * up + xx) * cout + c] = s + f64::from(bias[c]);
                }
            }
        }
        let got = run(&weights, precision, &x, want.len(), |p, xb| {
            let cw = ConvW {
                at: 0,
                bias: Some(wts.len()),
                cin,
                cout,
                k: 1,
                stride: 1,
                pad: 0,
                up,
            };
            let out = p.buffer(want.len());
            let into = Img::new(out, 1, h * up, w * up, cout);
            p.conv(Img::new(xb, 1, h, w, cin), &cw, into, 0);
            out
        })
        .unwrap();
        close("transposed", &got, &want, precision);
    }
}

/// A convolution and a linear layer on the tensor cores with their weights
/// packed in f16 (a halving packer's, `Packer::matrix`) give the same
/// values to the bit as with them in f32, which the multiply rounds to f16
/// as it reads them: the packer's rounding (to the nearest, ties to even,
/// clamped to f16's range) is the GPU's. The weights span f16's range and
/// past it both ways (subnormals, values that round to 0, values past
/// 65504), k is odd (a block of eight rows cut short).
#[test]
fn half_weights_give_the_same_values() {
    if !super::net::halves(Precision::Fast) {
        eprintln!("no tensor cores (or no usable GPU): the weights stay f32");
        return;
    }
    // Each weight scaled by a power of ten from 1e-8 to 1e5.
    let spread = |v: Vec<f32>| -> Vec<f32> {
        (v.iter().enumerate())
            .map(|(i, x)| x * 10f32.powi((i % 14) as i32 - 8))
            .collect()
    };
    let (h, w, cin, cout) = (9, 10, 37, 130);
    let x = values(h * w * cin, 21);
    let wts = spread(values(cout * cin * 9, 22));
    let bias = values(cout, 23);
    let (rows, ins, outs) = (300, 75, 40);
    let xl = values(rows * ins, 24);
    let lin = spread(values(outs * ins, 25));
    let mut got = Vec::new();
    for mut packer in [Packer::default(), Packer::halving()] {
        let conv = packer.conv(&wts, cout, cin, 3);
        let conv_bias = packer.push(&bias);
        let linear = packer.linear(&lin, outs, ins);
        let weights = (packer.data.as_slice(), packer.halves());
        let mut input = x.clone();
        input.extend(&xl);
        let count = h * w * cout + rows * outs;
        let out = run_packed(weights, Precision::Fast, &input, count, |p, xb| {
            let out = p.buffer(count);
            let cw = ConvW {
                at: conv,
                bias: Some(conv_bias),
                cin,
                cout,
                k: 3,
                stride: 1,
                pad: 1,
                up: 1,
            };
            p.conv(
                Img::new(xb, 1, h, w, cin),
                &cw,
                Img::new(out, 1, h, w, cout),
                0,
            );
            let from = Img {
                off: h * w * cin,
                ..Img::rows(xb, rows, ins)
            };
            let into = Img {
                off: h * w * cout,
                ..Img::rows(out, rows, outs)
            };
            p.linear(from, linear, None, into, 0);
            out
        })
        .unwrap();
        got.push(out);
    }
    let differ = (got[0].iter().zip(&got[1]))
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(differ, 0, "{differ} of {} values differ", got[0].len());
}

/// Attention on the processor: `n` tokens of q, k, v (`heads` of `d` each,
/// side by side in rows of 3·heads·d), token `t`'s head `h` against keys
/// `keys(t)` (their heads `head(h)`).
fn attention_cpu(qkv: &[f32], (n, heads, d): (usize, usize, usize), across: bool) -> Vec<f64> {
    let ld = 3 * heads * d;
    let scale = (d as f64).powf(-0.5);
    let mut out = vec![0f64; n * heads * d];
    for t in 0..n {
        for h in 0..heads {
            let q = &qkv[t * ld + h * d..][..d];
            // The keys a query sees: every token's same head, or (across)
            // its own token's every head.
            let keys: Vec<usize> = if across {
                (0..heads).map(|j| t * ld + j * d).collect()
            } else {
                (0..n).map(|j| j * ld + h * d).collect()
            };
            let scores: Vec<f64> = (keys.iter())
                .map(|&k| {
                    let k = &qkv[heads * d + k..][..d];
                    q.iter()
                        .zip(k)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let most = scores.iter().copied().fold(f64::MIN, f64::max);
            let e: Vec<f64> = scores.iter().map(|s| (s - most).exp()).collect();
            let total: f64 = e.iter().sum();
            for (&k, e) in keys.iter().zip(&e) {
                let v = &qkv[2 * heads * d + k..][..d];
                for (o, &v) in out[(t * heads + h) * d..][..d].iter_mut().zip(v) {
                    *o += e / total * f64::from(v);
                }
            }
        }
    }
    out
}

/// Attention over the tokens (300 of them, past two tiles of queries: two
/// heads of 64, on the flash attention, and one of 160, on two multiplies)
/// and across each token's heads, against the processor.
#[test]
fn attention_matches_the_processor() {
    let n = 300;
    // The flash attention's heads, and wider ones (two multiplies).
    for (heads, d) in [(2, 64), (1, 160)] {
        let c = heads * d;
        // Scores of a few units: a softmax that is neither flat nor one-hot.
        let qkv: Vec<f32> = values(n * 3 * c, 13).iter().map(|v| v * 2.0).collect();
        for precision in [Precision::Full, Precision::Fast] {
            for across in [false, true] {
                let want = attention_cpu(&qkv, (n, heads, d), across);
                let Some(got) = run(&[0.0], precision, &qkv, want.len(), |p, xb| {
                    let out = p.buffer(want.len());
                    let rows = Img {
                        ld: 3 * c,
                        ..Img::rows(xb, n, c)
                    };
                    let a = Attend {
                        q: rows,
                        k: Img { off: c, ..rows },
                        v: Img { off: 2 * c, ..rows },
                        out: Img::rows(out, n, c),
                        nq: n,
                        nk: n,
                        heads,
                        d,
                        scale: (d as f32).powf(-0.5),
                    };
                    if across {
                        p.attend_heads(&a);
                    } else {
                        p.attend(&a);
                    }
                    out
                }) else {
                    return;
                };
                close(
                    &format!("attention, across {across}"),
                    &got,
                    &want,
                    precision,
                );
            }
        }
    }
}

/// The vision networks' largest matrix multiplies (from SHARP's,
/// InfiniSplat's and Depth Pro's plans), each timed on the GPU on the fast
/// path: a name, m (or the convolution's input side), n, k (or the input
/// channels), the kernel's size (1: a linear layer) and the flags.
const RATE_SHAPES: [(&str, usize, usize, usize, usize, u32); 9] = [
    (
        "DINOv3 gate, 22464 x 1024 x 2048",
        22_464,
        1024,
        2048,
        1,
        ops::SIGMOID,
    ),
    (
        "ViT-L fc1, 20195 x 4096 x 1024",
        20_195,
        4096,
        1024,
        1,
        ops::GELU,
    ),
    (
        "ViT-L fc2, 20195 x 1024 x 4096",
        20_195,
        1024,
        4096,
        1,
        ops::ADD,
    ),
    ("ViT-L qkv, 20195 x 3072 x 1024", 20_195, 3072, 1024, 1, 0),
    (
        "DINOv3 1024, 22464 x 1024 x 1024",
        22_464,
        1024,
        1024,
        1,
        ops::RELU,
    ),
    (
        "3 x 3 conv 768^2, 256 -> 256",
        768,
        256,
        256,
        3,
        ops::RELU_IN,
    ),
    ("3 x 3 conv 768^2, 256 -> 128", 768, 128, 256, 3, 0),
    ("3 x 3 conv 768^2, 128 -> 32", 768, 32, 128, 3, ops::RELU),
    ("3 x 3 conv 768^2, 64 -> 64", 768, 64, 64, 3, 0),
];

/// Each of [`RATE_SHAPES`] timed on the fast path (the median of a few
/// dispatches, from the GPU's stamps), its rate printed. Not a check: run
/// it alone, `--ignored --nocapture`, on an idle GPU.
#[test]
#[ignore]
fn matmul_rates() {
    const REPEATS: usize = 8;
    for (name, side, n, k, size, flags) in RATE_SHAPES {
        let (m, ins) = if size == 1 {
            (side, k)
        } else {
            (side * side, k * size * size)
        };
        // Packed as the networks pack them on the fast path.
        let mut packer = super::net::packing(Precision::Fast).packer;
        let at = packer.matrix(|| values(ins * n, 1), ins, n);
        let bias = packer.push(&values(n, 2));
        let input = values(m * k, 3);
        let weights = (packer.data.as_slice(), packer.halves());
        let mut net = Net::new("vision rates", weights, 0, Precision::Fast).unwrap();
        let mut plan = Plan::new();
        let x = plan.buffer(input.len());
        let out = plan.buffer(m * n);
        for _ in 0..REPEATS {
            if size == 1 {
                plan.linear(
                    Img::rows(x, m, k),
                    at,
                    Some(bias),
                    Img::rows(out, m, n),
                    flags,
                );
            } else {
                let cw = ConvW {
                    at,
                    bias: Some(bias),
                    cin: k,
                    cout: n,
                    k: size,
                    stride: 1,
                    pad: size / 2,
                    up: 1,
                };
                let into = Img::new(out, 1, side, side, n);
                plan.conv(Img::new(x, 1, side, side, k), &cw, into, flags);
            }
        }
        net.plan(&plan, &[], 1).unwrap();
        let go = |net: &mut Net| {
            let input = Input {
                buf: x,
                at: 0,
                values: &input,
            };
            let output = Output {
                buf: out,
                first: 0,
                count: 1,
            };
            net.run(input, output).unwrap();
        };
        go(&mut net);
        crate::profile::start(crate::profile::Detail::Kernels);
        go(&mut net);
        let found = crate::profile::take();
        let gemm = (found.shapes.iter())
            .find(|s| s.kernel.starts_with("gemm"))
            .unwrap();
        let each = gemm.typical.as_secs_f64() / gemm.calls as f64;
        let flop = 2.0 * (m * n * ins) as f64;
        println!(
            "RATE {name:<36} {:>8.3} ms {:>6.1} TFLOP/s ({})",
            each * 1e3,
            flop / each / 1e12,
            gemm.kernel
        );
    }
}

/// A checkpoint whose every tensor is there, all ones, in the shape asked:
/// to read a network's weights without its file.
pub(super) struct Ones;

impl jodel_tensors::Tensors for Ones {
    fn raw(&self, name: &str) -> Result<(&jodel_tensors::DType, &[usize], &[u8]), String> {
        Err(format!("no stored tensor {name}"))
    }

    fn get(&self, _: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        Ok(vec![1.0; shape.iter().product()])
    }
}
