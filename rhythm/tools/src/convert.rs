//! The authors' checkpoints turned into the weights files `jodel-rhythm`
//! builds in (`BTW1`, [`jodel_rhythm::nn::weights::encode`]), read with
//! `jodel-tensors`' own readers: a PyTorch checkpoint without PyTorch and
//! without running anything in it ([`TorchFile`]), a safetensors file
//! ([`SafeTensors`]). The `convert` binary runs them; each function below
//! says which file it was used for and how.
//!
//! Every value is worked in double precision and rounded once, as it is
//! written: a folded normalisation's scale is `w / √(var + ε)` from the
//! checkpoint's singles, not from a rounded single of `var + ε`.

use jodel_rhythm::nn::weights::Named;
use jodel_tensors::{SafeTensors, Tensors, TorchFile};

/// The batch normalisations' epsilon (PyTorch's default).
pub const EPS: f64 = 1e-5;

/// The tensors of `file` whose names `keep` maps to a name (`None`: left
/// out), in the checkpoint's order, in double precision.
pub fn torch_tensors(
    file: &TorchFile,
    keep: impl Fn(&str) -> Option<String>,
) -> Result<Vec<Named>, String> {
    let mut out = Vec::new();
    for name in file.names() {
        let Some(new) = keep(name) else { continue };
        let shape = file
            .shape(name)
            .ok_or(format!("no tensor {name}"))?
            .to_vec();
        let values = file.get(name, &shape)?;
        out.push(Named {
            name: new,
            shape,
            values: values.into_iter().map(f64::from).collect(),
        });
    }
    Ok(out)
}

/// Every batch normalisation of `state` (a tensor `NAME.running_mean`
/// beside it) folded into `NAME.scale = weight / √(running_var + ε)` and
/// `NAME.shift = bias - running_mean · scale`, where its weight was; every
/// other tensor kept as it is, in order.
pub fn fold_batch_norms(state: &[Named]) -> Result<Vec<Named>, String> {
    let find = |name: &str| state.iter().find(|t| t.name == name);
    let mut out = Vec::new();
    for t in state {
        let (base, leaf) = t.name.rsplit_once('.').unwrap_or(("", &t.name));
        if find(&format!("{base}.running_mean")).is_none() {
            out.push(t.clone());
            continue;
        }
        if leaf != "weight" {
            continue;
        }
        let part = |leaf: &str| {
            find(&format!("{base}.{leaf}"))
                .map(|t| &t.values)
                .ok_or(format!("{base}: no {leaf}"))
        };
        let (bias, mean, var) = (part("bias")?, part("running_mean")?, part("running_var")?);
        let n = t.values.len();
        if [bias.len(), mean.len(), var.len()] != [n; 3] {
            return Err(format!("{base}: its parts' lengths differ"));
        }
        let scale: Vec<f64> = (t.values.iter().zip(var))
            .map(|(w, v)| w / (v + EPS).sqrt())
            .collect();
        let shift = (bias.iter().zip(mean).zip(&scale))
            .map(|((b, m), s)| b - m * s)
            .collect();
        out.push(Named {
            name: format!("{base}.scale"),
            shape: t.shape.clone(),
            values: scale,
        });
        out.push(Named {
            name: format!("{base}.shift"),
            shape: t.shape.clone(),
            values: shift,
        });
    }
    Ok(out)
}

/// Beat This! (`small0.ckpt` from the authors' share,
/// <https://cloud.cp.jku.at/index.php/s/7ik4RrBKTS273gp>, SHA-256
/// `6074be2c4d490c5f6101fcc374a1ec72ae93456e23bb6019783b849f5dc7d47b`; at
/// single precision for `models/beat_this_small.bin`): the Lightning
/// checkpoint's state dict, names without their `model.` prefix (and
/// without `_orig_mod.`, a compiled model's), the batch counters and the
/// rotary frequencies (ours are computed) left out, every batch
/// normalisation folded.
pub fn beat_this(file: &TorchFile) -> Result<Vec<Named>, String> {
    let state = torch_tensors(file, |name| {
        let name = name.strip_prefix("state_dict.")?;
        let name = name
            .strip_prefix("model.")
            .unwrap_or(name)
            .replace("_orig_mod.", "");
        let skip = name.ends_with("num_batches_tracked") || name.ends_with("rotary_embed.freqs");
        (!skip).then_some(name)
    })?;
    fold_batch_norms(&state)
}

/// MusicalKeyCNN's KeyNet (`checkpoints/keynet.pt` of
/// <https://github.com/a1ex90/MusicalKeyCNN> at 61d8fc1, SHA-256
/// `fc92072f1b9b19552ce3b74a9c8ce0cecb97633a12ae524ac0d93c05800e354e`; at
/// single precision for `models/keynet.bin`): the state dict, names as
/// they are, batch counters left out, every batch normalisation folded.
pub fn keynet(file: &TorchFile) -> Result<Vec<Named>, String> {
    let state = torch_tensors(file, |name| {
        (!name.ends_with("num_batches_tracked")).then(|| name.to_owned())
    })?;
    fold_batch_norms(&state)
}

/// FCPE (`torchfcpe/assets/fcpe_c_v001.pt` of the torchfcpe 0.0.4 wheel,
/// <https://github.com/CNChTu/FCPE>, SHA-256
/// `b9aeaeb673436eeda50ceafd632aa681aa63417e52eae4207503d180c9b10015`; at
/// single precision the input of `pitch_pack`, which packs
/// `models/pitch.bin`): the convolution-only model's tensors, names as they
/// are. Left out: what inference does not use (the per-layer norms of the
/// attention this model was trained without, and a training mask). The
/// output layer's weight norm is folded into `output_proj.weight`, each
/// row `g · v / |v|`, written last.
///
/// The checkpoint's settings are not read (`TorchFile` reads tensors
/// only): a model with attention is told by its tensors, any under an
/// encoder layer but its convolution and norm, and refused.
pub fn fcpe(file: &TorchFile) -> Result<Vec<Named>, String> {
    for name in file.names() {
        if let Some(rest) = name.strip_prefix("model.net.encoder_layers.") {
            let part = rest.split_once('.').map_or("", |(_, p)| p);
            if !part.starts_with("conformer.") && !part.starts_with("norm.") {
                return Err(format!(
                    "{name}: this converter is for the convolution-only model"
                ));
            }
        }
    }
    let mut tensors = torch_tensors(file, |name| {
        let name = name.strip_prefix("model.")?;
        let unused = name == "gaussian_blurred_cent_mask"
            || (name.contains(".encoder_layers.") && name.contains(".norm."))
            || name.starts_with("output_proj.weight_");
        (!unused).then(|| name.to_owned())
    })?;
    let read = |name: &str| -> Result<(Vec<usize>, Vec<f64>), String> {
        let full = format!("model.{name}");
        let shape = file
            .shape(&full)
            .ok_or(format!("no tensor {full}"))?
            .to_vec();
        let values = file.get(&full, &shape)?;
        Ok((shape, values.into_iter().map(f64::from).collect()))
    };
    let (_, g) = read("output_proj.weight_g")?;
    let (shape, v) = read("output_proj.weight_v")?;
    let &[rows, cols] = shape.as_slice() else {
        return Err(format!("output_proj.weight_v is {shape:?}, not a matrix"));
    };
    if g.len() != rows {
        return Err(format!(
            "output_proj.weight_g has {} values for {rows} rows",
            g.len()
        ));
    }
    tensors.push(Named {
        name: "output_proj.weight".into(),
        shape: vec![rows, cols],
        values: fold_weight_norm(&g, &v, cols),
    });
    Ok(tensors)
}

/// A weight norm's matrix, each row of `v` (`cols` long) scaled to the
/// length its `g` gives: `g · v / |v|`. The squares are summed as the
/// reference converter summed them, by Neumaier's compensated sum (that
/// of Python's `sum` of floats), so the lengths agree to the bit.
pub fn fold_weight_norm(g: &[f64], v: &[f64], cols: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(v.len());
    for (row, &g) in v.chunks_exact(cols).zip(g) {
        let scale = g / neumaier_sum(row.iter().map(|x| x * x)).sqrt();
        out.extend(row.iter().map(|x| x * scale));
    }
    out
}

/// The sum of `values` with Neumaier's compensation: each addition's lost
/// low part gathered and added at the end.
pub fn neumaier_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut sum, mut lost) = (0.0f64, 0.0f64);
    for x in values {
        let t = sum + x;
        lost += if sum.abs() >= x.abs() {
            (sum - t) + x
        } else {
            (x - t) + sum
        };
        sum = t;
    }
    if lost != 0.0 && lost.is_finite() {
        sum += lost;
    }
    sum
}

/// Mini-BS-RoFormer-18M (`model.safetensors` of
/// <https://huggingface.co/HiDolen/Mini-BS-RoFormer-18M>, SHA-256
/// `61b54904c702c3a4ff52f761bab8ad364554179f493df468439b4fc3a3930d6e`; at
/// single precision for `models/mini_bs_roformer.bin`): every tensor by
/// name in sorted order, names as they are, the rotary frequencies
/// (`model.rotary_emb.inv_freq`, ours are computed) left out. Every tensor
/// must be single precision.
pub fn mini_bs_roformer(file: &SafeTensors) -> Result<Vec<Named>, String> {
    let mut names: Vec<&str> = file.names().collect();
    names.sort_unstable();
    let mut out = Vec::new();
    for name in names {
        if name == "model.rotary_emb.inv_freq" {
            continue;
        }
        let (dtype, shape, _) = file.raw(name)?;
        if *dtype != jodel_tensors::DType::F32 {
            return Err(format!("{name}: {dtype:?}, expected F32"));
        }
        let shape = shape.to_vec();
        let values = file.get(name, &shape)?;
        out.push(Named {
            name: name.to_owned(),
            shape,
            values: values.into_iter().map(f64::from).collect(),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(name: &str, values: &[f64]) -> Named {
        Named {
            name: name.into(),
            shape: vec![values.len()],
            values: values.to_vec(),
        }
    }

    #[test]
    fn batch_norms_fold_into_a_scale_and_shift_where_their_weight_was() {
        let state = vec![
            named("conv.weight", &[1.0, 2.0]),
            named("bn.weight", &[2.0, 3.0]),
            named("bn.bias", &[0.5, -1.0]),
            named("bn.running_mean", &[1.0, 2.0]),
            named("bn.running_var", &[4.0 - EPS, 9.0 - EPS]),
            named("head.bias", &[7.0]),
        ];
        let out = fold_batch_norms(&state).unwrap();
        let names: Vec<&str> = out.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["conv.weight", "bn.scale", "bn.shift", "head.bias"]);
        let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-12);
        assert!(close(&out[1].values, &[1.0, 1.0]), "{:?}", out[1].values);
        assert!(close(&out[2].values, &[-0.5, -3.0]), "{:?}", out[2].values);
        let broken = vec![named("bn.weight", &[1.0]), named("bn.running_mean", &[0.0])];
        assert!(fold_batch_norms(&broken).is_err());
    }

    #[test]
    fn a_weight_norm_folds_each_row_to_its_length() {
        let w = fold_weight_norm(&[10.0, 10.0], &[3.0, 4.0, 0.0, -1.0], 2);
        assert_eq!(w, [6.0, 8.0, 0.0, -10.0]);
    }

    #[test]
    fn the_compensated_sum_keeps_what_a_plain_sum_loses() {
        let values = [1.0, 1e100, 1.0, -1e100];
        assert_eq!(values.iter().sum::<f64>(), 0.0);
        assert_eq!(neumaier_sum(values), 2.0);
        assert_eq!(neumaier_sum([0.1; 10]), 1.0);
        assert_eq!(neumaier_sum([]), 0.0);
    }
}
