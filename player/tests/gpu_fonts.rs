//! GPU stage tests that embed the shipped fonts (`EMBEDDED_FONTS`) and call
//! `gui::fonts::use_fonts`, isolated from `gpu.rs` so the process-global font
//! registry does not alter fontless stage tests.

#[path = "suite/dough.rs"]
mod dough;
#[path = "suite/slam_edges.rs"]
mod slam_edges;
