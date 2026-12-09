//! The shared widgets every native screen is built from, in the look of
//! [`super::look`]: buttons, surfaces (a raised piece of felt or clay
//! drawn as a [`plate`]), the progress bar, the track (a
//! seek bar's or a slider's), the spectrum, the icons, the covers, a
//! list's rows and the tabs; a card's items that take a click and
//! segmented controls, switches and checks, a value that opens a list
//! and the list under it, key hints, tips under the pointer, links, a text
//! field; keeping what the keys are on in view; an area that takes the
//! pointer over what something else draws; an envelope's curve, a
//! piano keyboard and a waveform with its beats; a song's moods (their
//! curves over time and their wheel); a moment's sequencer (its steps and
//! its piano roll). A screen that needs one
//! that is not here adds it here, made generically, and never makes its
//! own.

pub mod area;
pub mod button;
pub mod choices;
pub mod cover;
pub mod dropdown;
pub mod envelope;
pub mod felt;
pub mod field;
pub mod hide;
pub mod hints;
pub mod icons;
pub mod item;
pub mod link;
pub mod moods;
pub mod panel;
pub mod piano;
pub mod plate;
pub mod pressed;
pub mod progress;
pub mod reveal;
pub mod rows;
pub mod sequencer;
pub mod spectrum;
pub mod switch;
pub mod tabs;
pub mod thumbs;
pub mod tip;
pub mod track;
pub mod wave;

pub use area::area;
pub use button::{chip, ghost, primary, round, secondary};
pub use envelope::envelope;
pub use felt::{bar, ground, plated};
pub use field::{field, search_well, sunk};
pub use hide::hide_pointer;
pub use hints::hints;
pub use icons::{icon, Icon};
pub use item::{item, segment, segmented, segmented_wrap};
pub use link::link;
pub use panel::{badge, card, key, led, leds, lit_tag, named_tag, note, panel, tag, title};
pub use piano::piano;
pub use plate::Piece;
pub use progress::progress;
pub use reveal::Reveal;
pub use rows::list_row;
pub use spectrum::spectrum;
pub use switch::{check, switch};
pub use tabs::{tabs, Tab};
pub use tip::tip;
pub use track::track;
pub use wave::wave;
