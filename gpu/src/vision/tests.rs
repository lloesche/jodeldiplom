//! The vision kernels through naga's validation and its Metal writer
//! (on any machine), and a checkpoint of ones for the plans' checks.

use super::*;

#[test]
fn the_kernels_validate_and_write_for_metal() {
    let entries: Vec<&str> = Kernel::ALL.iter().map(|k| k.entry()).collect();
    crate::engine::check_source(&source(), naga::valid::Capabilities::empty(), &entries);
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
