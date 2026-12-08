//! What the vision networks' fixture tests share: a fixture folder and a
//! checkpoint each named by an environment variable (the test skipped,
//! with a note, where one is not set), the fixture's arrays, PyTorch's
//! channels-first layouts turned channels-last, and a stage's check.

use std::path::{Path, PathBuf};

use jodel_gpu::vision::check::{self, precision, stats};
use jodel_gpu::Precision;
use jodel_tensors::TorchFile;

/// The fixture folder `var` names.
pub fn fixture(var: &str) -> Option<PathBuf> {
    let dir = std::env::var_os(var).map(PathBuf::from);
    if dir.is_none() {
        eprintln!("no {var}: skipped");
    }
    dir
}

/// The checkpoint `var` names.
pub fn checkpoint(var: &str) -> Option<TorchFile> {
    let Some(path) = std::env::var_os(var) else {
        eprintln!("no {var}: skipped");
        return None;
    };
    Some(TorchFile::open(&PathBuf::from(path)).unwrap())
}

/// A model on the GPU, or `None` (with a note) where there is no usable
/// one; with `JODEL_REQUIRE_GPU=1` that fails the test.
pub fn on_gpu<T>(made: Result<T, String>) -> Option<T> {
    match made {
        Ok(m) => Some(m),
        Err(e) => {
            assert!(
                std::env::var_os("JODEL_REQUIRE_GPU").is_none_or(|v| v != "1"),
                "{e}"
            );
            eprintln!("no usable GPU ({e}): skipped");
            None
        }
    }
}

/// The fixture's array `name`: its shape and values.
pub fn npy(dir: &Path, name: &str) -> (Vec<usize>, Vec<f32>) {
    check::npy(&dir.join(format!("{name}.npy"))).unwrap()
}

/// Channels-first (c × n) as each of the n's channels side by side.
pub fn last(values: &[f32], c: usize) -> Vec<f32> {
    let n = values.len() / c;
    (0..n * c).map(|i| values[(i % c) * n + i / c]).collect()
}

/// What a stage is held to (its correlation at least, its largest
/// difference over the reference's range at most): `exact` on f32
/// multiply-adds; on the fast path (f16 inputs on tensor cores, the
/// default: `jodel_gpu::vision::check::precision`) `fast`, which is never
/// looser than what the authors' own code reaches against the same f32
/// fixture in the precision it runs in by default (f16, bf16, or TF32's
/// convolutions; each test's numbers say where they were measured).
pub fn held(exact: (f64, f64), fast: (f64, f64)) -> (f64, f64) {
    match precision() {
        Precision::Fast => fast,
        Precision::Full => exact,
    }
}

/// `ours` against `reference`: at least `correlation`, at most `max_rel`
/// off over the reference's range.
pub fn check(what: &str, ours: &[f32], reference: &[f32], (correlation, max_rel): (f64, f64)) {
    assert_eq!(ours.len(), reference.len(), "{what}: lengths");
    let s = stats(ours, reference);
    eprintln!("{what}: {s:?}");
    assert!(s.correlation > correlation, "{what}: {s:?}");
    assert!(s.max_rel < max_rel, "{what}: {s:?}");
}
