//! GPU stage tests that embed the shipped fonts (`EMBEDDED_FONTS`) and call
//! `gui::fonts::use_fonts`, isolated from `gpu.rs` so the process-global font
//! registry does not alter fontless stage tests.

use std::ops::{Deref, DerefMut};

use jodeldiplom::gui::present::Offscreen;

// The fonts build.rs found: `EMBEDDED_FONTS` (embedded once for this binary).
include!(concat!(env!("OUT_DIR"), "/fonts.rs"));

/// An offscreen renderer holding this process's [`jodel_testkit::GpuTurn`]
/// (dropped after the renderer).
pub(crate) struct HeldOffscreen {
    gpu: Offscreen,
    _turn: jodel_testkit::GpuTurn,
}

impl Deref for HeldOffscreen {
    type Target = Offscreen;

    fn deref(&self) -> &Self::Target {
        &self.gpu
    }
}

impl DerefMut for HeldOffscreen {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.gpu
    }
}

/// The window's offscreen frames with the shipped fonts registered (none:
/// skipped, or failed where a GPU is required).
pub(crate) fn offscreen() -> Option<HeldOffscreen> {
    let turn = jodel_testkit::gpu_turn();
    jodeldiplom::gui::fonts::use_fonts(EMBEDDED_FONTS);
    match Offscreen::new(false) {
        Ok(gpu) => Some(HeldOffscreen { gpu, _turn: turn }),
        Err(e) => {
            drop(turn);
            jodel_testkit::needs::no_gpu(e);
            None
        }
    }
}

#[path = "suite/dough.rs"]
mod dough;
#[path = "suite/slam_edges.rs"]
mod slam_edges;
