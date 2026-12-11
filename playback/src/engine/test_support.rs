//! What the engine's unit tests share.

use jodel_output::lanes::Parts;

/// Whether `words` keep the promise of [`Parts`], a mixer's switch being
/// `e` frames: no `None` right after `Present`, and at least `e` frames of
/// `Ending` before a `None` after one.
pub(super) fn kept(words: &[Parts], e: u64) -> Result<(), String> {
    let mut run = 0;
    for (i, w) in words.iter().enumerate() {
        match (i.checked_sub(1).map(|j| words[j]), w) {
            (Some(Parts::Present), Parts::None) => {
                return Err(format!("None after Present at {i}"))
            }
            (Some(Parts::Ending), Parts::None) if run < e => {
                return Err(format!("None after {run} frames of Ending at {i}"))
            }
            _ => {}
        }
        run = if *w == Parts::Ending { run + 1 } else { 0 };
    }
    Ok(())
}
