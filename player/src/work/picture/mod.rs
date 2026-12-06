//! The picture tools a story's scenes are worked with ([`super::scenes`]):
//! pictures as float planes (blurred, resized: [`planes`]), masks on them
//! ([`mask`]), depth as nearness ([`NearMap`], [`nearness`]), a picture's
//! main colours ([`palette`]), and how they are kept ([`codec`]).

pub mod codec;
pub mod mask;
mod near;
mod palette;
pub mod planes;

pub use near::{nearness, NearMap};
pub use palette::{palette, Swatch};
pub use planes::{box_blur, resize, rgba, Planes};
