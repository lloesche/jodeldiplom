//! The decoder in bands (`bands.rs`) against the decoder whole, bit for
//! bit, on the GPU: the autoencoder's shapes with made-up weights, two
//! small pictures, its last two stages forced into two and three bands (and into
//! bands as its buffers make them, and into the smallest), on f32 and
//! (where the GPU has them) tensor cores. Where there is no usable GPU,
//! it says so and passes.

use std::sync::mpsc::RecvTimeoutError;
use std::time::Duration;

use jodel_tensors::SafeTensors;

use super::drawer::decoder_plan;
use super::gpu::{Gpu, Loaded, Made, Tiles};
use super::tests::safetensors;
use super::vae::{Fit, Vae, LATENT};
use super::weights::{Packing, Source};
use super::Kernel;
use crate::engine::{Input, Output};

/// The decoder's tensors as the checkpoint names them, with their shapes
/// (diffusers' `AutoencoderKLFlux2`, the decoder alone): what
/// [`Vae::pack`] reads.
fn decoder_tensors() -> Vec<(String, Vec<usize>)> {
    type All = Vec<(String, Vec<usize>)>;
    fn conv(all: &mut All, name: &str, (cin, cout, size): (usize, usize, usize)) {
        all.push((format!("{name}.weight"), vec![cout, cin, size, size]));
        all.push((format!("{name}.bias"), vec![cout]));
    }
    fn norm(all: &mut All, name: &str, c: usize) {
        all.push((format!("{name}.weight"), vec![c]));
        all.push((format!("{name}.bias"), vec![c]));
    }
    fn resnet(all: &mut All, name: &str, cin: usize, cout: usize) {
        norm(all, &format!("{name}.norm1"), cin);
        conv(all, &format!("{name}.conv1"), (cin, cout, 3));
        norm(all, &format!("{name}.norm2"), cout);
        conv(all, &format!("{name}.conv2"), (cout, cout, 3));
        if cin != cout {
            conv(all, &format!("{name}.conv_shortcut"), (cin, cout, 1));
        }
    }
    let mut all = All::new();
    conv(&mut all, "post_quant_conv", (LATENT, LATENT, 1));
    conv(&mut all, "decoder.conv_in", (LATENT, 512, 3));
    let mid = "decoder.mid_block";
    for i in 0..2 {
        resnet(&mut all, &format!("{mid}.resnets.{i}"), 512, 512);
    }
    let a = format!("{mid}.attentions.0");
    norm(&mut all, &format!("{a}.group_norm"), 512);
    for m in ["to_q", "to_k", "to_v", "to_out.0"] {
        all.push((format!("{a}.{m}.weight"), vec![512, 512]));
        all.push((format!("{a}.{m}.bias"), vec![512]));
    }
    let mut cin = 512;
    for (i, c) in [512, 512, 256, 128].into_iter().enumerate() {
        let b = format!("decoder.up_blocks.{i}");
        for j in 0..3 {
            let from = if j == 0 { cin } else { c };
            resnet(&mut all, &format!("{b}.resnets.{j}"), from, c);
        }
        if i < 3 {
            conv(&mut all, &format!("{b}.upsamplers.0.conv"), (c, c, 3));
        }
        cin = c;
    }
    norm(&mut all, "decoder.conv_norm_out", 128);
    conv(&mut all, "decoder.conv_out", (128, 3, 3));
    all.push(("bn.running_mean".into(), vec![4 * LATENT]));
    all.push(("bn.running_var".into(), vec![4 * LATENT]));
    all
}

/// Values in -1..1 from `seed`.
fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// The decoder's checkpoint with made-up bf16 weights: a weight's values
/// scaled by its inputs (so the maps stay near 1), a norm's weights about
/// 1, the batch norm's spreads positive.
fn checkpoint() -> SafeTensors {
    let tensors: Vec<(String, Vec<usize>, Vec<u8>)> = (decoder_tensors().into_iter())
        .enumerate()
        .map(|(i, (name, shape))| {
            let n: usize = shape.iter().product();
            let fan_in: usize = shape[1..].iter().product::<usize>().max(1);
            let v = values(i as u64 + 1, n);
            let v: Vec<f32> = if name.ends_with("running_var") {
                v.iter().map(|x| x.abs() + 0.5).collect()
            } else if shape.len() == 1 && name.contains("norm") && name.ends_with("weight") {
                v.iter().map(|x| 1.0 + 0.2 * x).collect()
            } else if shape.len() == 1 {
                v.iter().map(|x| 0.1 * x).collect()
            } else {
                let scale = 1.5 / (fan_in as f32).sqrt();
                v.iter().map(|x| x * scale).collect()
            };
            let bytes = (v.iter())
                .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            (name, shape, bytes)
        })
        .collect();
    let list: Vec<(&str, &str, &[usize], Vec<u8>)> = (tensors.iter())
        .map(|(n, s, b)| (n.as_str(), "BF16", s.as_slice(), b.clone()))
        .collect();
    SafeTensors::parse(safetensors(&list)).unwrap()
}

/// How long a decode may take: past it the run faulted or timed out.
const DEADLINE: Duration = Duration::from_secs(60);

/// The decoder planned as `fit` says over `tokens` (a picture of
/// `size`), on `coop`'s tiles: the picture's values.
fn decode(
    vae: &Vae,
    loaded: &Loaded,
    (size, fit, coop): ((usize, usize), Fit, Option<Tiles>),
    tokens: &[f32],
) -> Vec<f32> {
    let (p, lat, picture) = decoder_plan(vae, size, fit, coop);
    let count = size.0 * size.1 * 3;
    let mut made = Made::new(loaded, &p, count).unwrap();
    let (loaded, tokens) = (loaded.clone(), tokens.to_vec());
    let (done, result) = std::sync::mpsc::channel();
    let thread = std::thread::spawn(move || {
        let inputs = [Input {
            buf: lat,
            at: 0,
            values: tokens.as_slice(),
        }];
        let output = Output {
            buf: picture,
            first: 0,
            count,
        };
        let _ = done.send(made.run(&loaded, &inputs, output));
    });
    match result.recv_timeout(DEADLINE) {
        Ok(got) => got.unwrap(),
        Err(RecvTimeoutError::Timeout) => panic!("the decode did not finish in {DEADLINE:?}"),
        Err(RecvTimeoutError::Disconnected) => {
            std::panic::resume_unwind(thread.join().expect_err("no result"))
        }
    }
}

/// Pictures decoded whole and in bands: the same values, bit for bit. At
/// 256 × 128 (the stages 128 and 256 wide: bands on every even row, a
/// norm's chunks whole rows) and at 208 × 128 (104 and 208 wide: a band's
/// first row a multiple of 16 at half size and of 8 at full size, the
/// chunks starting partway through rows). Their last stages' bands forced
/// to 48 rows (two of the half size's 64 rows, three of the 128), as the
/// buffers make them, and the smallest (8 rows: many bands, a norm's chunk
/// past a band's rows).
#[test]
fn a_decode_in_bands_is_the_decode_whole_bit_for_bit() {
    if let Err(e) = &crate::chosen().adapter {
        eprintln!("no GPU for the picture kernels: {e}");
        return;
    }
    let gpu = Gpu::shared().expect("the picture kernels set up on the GPU");
    let file = checkpoint();
    let mut pack = Packing::new();
    let vae = Vae::pack(Source::Checkpoint(&file), &mut pack).unwrap();
    let loaded = pack.upload("band test").unwrap();
    for size in [(256, 128), (208, 128)] {
        let tokens = values(99, (size.0 / 16) * (size.1 / 16) * 128);
        // Bands of 48 rows: two of the first stage's 64, three of the
        // last's 128, each band's rows copied out once.
        let (p, _, _) = decoder_plan(&vae, size, Fit::Bands { rows: Some(48) }, None);
        let copies = p.ops.iter().filter(|op| op.kernel == Kernel::Copy).count();
        assert_eq!(copies, 2 + 3, "{size:?}");
        for coop in [None, gpu.coop] {
            let whole = decode(&vae, &loaded, (size, Fit::Whole, coop), &tokens);
            assert!(whole.iter().all(|v| v.is_finite()), "{coop:?}: finite");
            let spread = whole.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(spread > 1e-3, "{coop:?}: a picture, not zeros ({spread})");
            for rows in [Some(48), None, Some(8)] {
                let fit = Fit::Bands { rows };
                let banded = decode(&vae, &loaded, (size, fit, coop), &tokens);
                let differ = (whole.iter().zip(&banded))
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                eprintln!("{size:?} on {coop:?}, bands of {rows:?} rows: {differ} differ");
                assert_eq!(differ, 0, "{size:?} on {coop:?}, bands of {rows:?} rows");
            }
            if gpu.coop.is_none() {
                break;
            }
        }
    }
}
