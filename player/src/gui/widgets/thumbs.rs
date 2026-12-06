//! Small pictures made ready for the GPU once ([`handle`]): a story's
//! pictures as the queue's pictures icon shows them, each kept by its
//! picture while anything else holds it, so a tip shown again (or a frame
//! drawn again) neither copies its pixels nor sends them to the GPU anew.

use std::sync::{Arc, Mutex};

use iced::advanced::image::Handle;

/// The handles made, each by its picture.
static MADE: Mutex<Vec<(Arc<image::RgbaImage>, Handle)>> = Mutex::new(Vec::new());

/// `picture`'s handle: the one made for it before, else made now (those
/// whose pictures no one else holds any more let go).
pub fn handle(picture: &Arc<image::RgbaImage>) -> Handle {
    let mut made = MADE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, h)) = made.iter().find(|(p, _)| Arc::ptr_eq(p, picture)) {
        return h.clone();
    }
    made.retain(|(p, _)| Arc::strong_count(p) > 1);
    let (w, h) = picture.dimensions();
    let handle = Handle::from_rgba(w, h, picture.as_raw().clone());
    made.push((Arc::clone(picture), handle.clone()));
    handle
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture's handle is made once: asked again, the same one.
    #[test]
    fn a_picture_s_handle_is_made_once() {
        let picture = Arc::new(image::RgbaImage::new(4, 3));
        let first = handle(&picture);
        assert_eq!(handle(&picture).id(), first.id());
        let other = Arc::new(image::RgbaImage::new(4, 3));
        assert_ne!(handle(&other).id(), first.id());
    }
}
