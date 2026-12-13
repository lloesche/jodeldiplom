//! Karaoke in the window's own widgets: the tab ([`tab`]), and the mode
//! over the whole window ([`mode`]), Edit Mode's over it ([`edit`]).

pub mod edit;
pub mod mode;
pub mod tab;

use crate::core::karaoke::TakeName;

/// A timing of a song's lyrics as the window names it, wherever it is
/// named (the takes' list, Edit Mode's band, Inspect's rows).
pub(crate) fn take_name(take: TakeName) -> String {
    match take {
        TakeName::Audited => "Audited".into(),
        TakeName::Saved => "Saved".into(),
        TakeName::Aligner(version) => format!("Aligner v{version}"),
        TakeName::Original => "Original".into(),
    }
}
