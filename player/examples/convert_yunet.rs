//! Turns YuNet (OpenCV Zoo's face detector) into the weights file the
//! player builds in for finding faces on the story's scenes
//! (`src/work/scenes/faces.rs`):
//!
//! ```text
//! cargo run --release -p jodeldiplom --example convert_yunet -- \
//!     face_detection_yunet_2023mar.onnx player/models/yunet.bin
//! ```
//!
//! The ONNX file is read with `jodel_tensors::onnx` (its graph's
//! convolutions in their order, each with its weight and bias; its batch
//! normalisations are already folded in the export). Nothing in it is run.
//! The output is `jodel-rhythm`'s weights file (`BTW1`, single precision;
//! the network is small), the convolutions named by what they are:
//!
//! ```text
//! stem                            3×3 stride 2
//! b{B}.{P}.pw, b{B}.{P}.dw        backbone block B (0 to 5), pair P: a 1×1
//!                                 convolution, then a depthwise 3×3 (ReLU after)
//! lateral{L}.pw, lateral{L}.dw    the neck, strides 8, 16, 32
//! {cls,bbox,obj,kps}{L}.c1, .c2   the heads at stride 8, 16, 32
//! ```
//!
//! Used for `models/yunet.bin`: `face_detection_yunet_2023mar.onnx` of
//! <https://huggingface.co/opencv/face_detection_yunet> at
//! 3cc26e7f1014a5ee5d74a42acee58bafc9d0a310 (MIT, see
//! `models/LICENSE-yunet`), SHA-256
//! 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4.

use std::path::Path;

use jodel_rhythm::nn::weights::{encode, Named};
use jodel_tensors::{OnnxFile, Tensors};

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

/// The convolutions' names, in the graph's order.
fn names() -> Vec<String> {
    let mut pairs = vec!["b0.0".to_owned()];
    for block in 1..6 {
        pairs.extend([format!("b{block}.0"), format!("b{block}.1")]);
    }
    pairs.extend(["lateral2", "lateral1", "lateral0"].map(String::from));
    let mut names = vec!["stem".to_owned()];
    for pair in pairs {
        names.extend([format!("{pair}.pw"), format!("{pair}.dw")]);
    }
    for head in ["cls", "bbox", "obj", "kps"] {
        for level in 0..3 {
            names.extend([format!("{head}{level}.c1"), format!("{head}{level}.c2")]);
        }
    }
    names
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = args.as_slice() else {
        return Err("usage: convert_yunet MODEL.onnx OUTPUT".into());
    };
    let model = OnnxFile::open(Path::new(input))?;
    let convs: Vec<&[String]> = (model.nodes().iter())
        .filter(|n| n.op == "Conv")
        .map(|n| n.inputs.as_slice())
        .collect();
    let names = names();
    if names.len() != convs.len() {
        return Err(format!(
            "{} convolutions, expected {}",
            convs.len(),
            names.len()
        ));
    }
    let mut tensors = Vec::new();
    for (name, inputs) in names.iter().zip(convs) {
        let [_, weight, bias] = inputs else {
            return Err(format!("{name}: a convolution without its weight and bias"));
        };
        for (leaf, from) in [("weight", weight), ("bias", bias)] {
            let shape = model.shape(from).ok_or(format!("no initializer {from}"))?;
            let shape = shape.to_vec();
            let values = model.get(from, &shape)?;
            tensors.push(Named {
                name: format!("{name}.{leaf}"),
                shape,
                values: values.into_iter().map(f64::from).collect(),
            });
        }
    }
    let bytes = encode(&tensors, 4)?;
    durable::write_atomic(Path::new(output), &bytes).map_err(|e| format!("{output}: {e}"))?;
    let count: usize = tensors.iter().map(|t| t.values.len()).sum();
    eprintln!("{} tensors, {count} values", tensors.len());
    Ok(())
}
