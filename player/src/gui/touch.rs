//! A finger as the mouse's main button, in one place: a finger pressed is
//! the main button pressed, lifted (or lost to the system) released, and
//! moved the pointer moved. iced moves its cursor to a finger already, so
//! every widget that takes clicks or drags (buttons, sliders, the timeline,
//! lists, the sequencer's grid and piano roll, the keyboard) and the
//! window's own hold on the pointer ([`super::pointer`]) take touch through
//! their one press, release and hover code ([`as_mouse`]).

use std::borrow::Cow;

use iced::{mouse, touch, Event};

/// `event` with a finger's turned into the mouse's (any other as it is).
pub fn as_mouse(event: &Event) -> Cow<'_, Event> {
    let mouse = match event {
        Event::Touch(touch::Event::FingerPressed { .. }) => {
            mouse::Event::ButtonPressed(mouse::Button::Left)
        }
        Event::Touch(touch::Event::FingerLifted { .. } | touch::Event::FingerLost { .. }) => {
            mouse::Event::ButtonReleased(mouse::Button::Left)
        }
        Event::Touch(touch::Event::FingerMoved { position, .. }) => mouse::Event::CursorMoved {
            position: *position,
        },
        _ => return Cow::Borrowed(event),
    };
    Cow::Owned(Event::Mouse(mouse))
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced::Point;

    #[test]
    fn a_finger_is_the_main_button() {
        let id = touch::Finger(7);
        let at = Point::new(3.0, 4.0);
        let mouse = Event::Mouse;
        assert_eq!(
            *as_mouse(&Event::Touch(touch::Event::FingerPressed {
                id,
                position: at
            })),
            mouse(mouse::Event::ButtonPressed(mouse::Button::Left))
        );
        for up in [
            touch::Event::FingerLifted { id, position: at },
            touch::Event::FingerLost { id, position: at },
        ] {
            assert_eq!(
                *as_mouse(&Event::Touch(up)),
                mouse(mouse::Event::ButtonReleased(mouse::Button::Left))
            );
        }
        assert_eq!(
            *as_mouse(&Event::Touch(touch::Event::FingerMoved {
                id,
                position: at
            })),
            mouse(mouse::Event::CursorMoved { position: at })
        );
        let wheel = mouse(mouse::Event::CursorLeft);
        assert!(matches!(as_mouse(&wheel), Cow::Borrowed(_)));
    }
}
