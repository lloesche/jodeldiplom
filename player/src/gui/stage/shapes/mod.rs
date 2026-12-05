//! The shapes the stage's shader draws beside its pills and text, each with
//! its twin on the processor that the shader is held to
//! ([`crate::gui::shader_check`]): the word bubbles ([`pop`]: a capsule
//! snaking through a word's notes, [`snake`], filled with its liquid,
//! [`liquid`]), the score meter and the shine's other looks ([`glory`]),
//! the rays behind the result diploma ([`rays`]), the stage's own pieces
//! of felt and clay ([`made`]), which the diploma is made of, the themes'
//! sprites' bits of them, shaped and turned ([`bits`]), and the words'
//! strings of dough ([`dough`]).

pub mod bits;
pub mod dough;
pub mod glory;
pub mod liquid;
pub mod made;
pub mod pop;
pub mod rays;
pub mod snake;
