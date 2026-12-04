//! The keyboard as the core sees it: an iced key press as a [`Key`]
//! ([`core::keymap`](crate::core::keymap) says what it does), and the setup
//! screen's names for its keys.

use iced::keyboard::{key::Named, Key as IcedKey, Modifiers};

use crate::core::keymap::{self, Key, KeyCode, Op};

/// The keys that with Cmd on a Mac are the player's, as with ctrl
/// elsewhere: `v` (paste), `z` and `y` (undo, redo). Never `c`: ctrl+c
/// quits, and Cmd+C is the system's copy.
const MAC_CMD_AS_CTRL: &[char] = &['v', 'z', 'y'];

/// An iced key as the core's [`Key`], with `modifiers` held. A key with
/// the logo key held (Cmd on a Mac, the Windows key) is the system's (its
/// screenshots: Cmd+Shift+3 or 4, Win+Shift+S): none, but on a Mac those of
/// [`MAC_CMD_AS_CTRL`], as with ctrl (Cmd+V pastes). With ctrl, shift is
/// said apart (`ctrl+shift+z`).
pub fn key(key: &IcedKey, modifiers: Modifiers) -> Option<Key> {
    let code = match key {
        IcedKey::Named(named) => match named {
            Named::Enter => KeyCode::Enter,
            Named::Escape => KeyCode::Esc,
            Named::Backspace => KeyCode::Backspace,
            Named::Tab => KeyCode::Tab,
            Named::ArrowUp => KeyCode::Up,
            Named::ArrowDown => KeyCode::Down,
            Named::ArrowLeft => KeyCode::Left,
            Named::ArrowRight => KeyCode::Right,
            Named::PageUp => KeyCode::PageUp,
            Named::PageDown => KeyCode::PageDown,
            Named::Home => KeyCode::Home,
            Named::End => KeyCode::End,
            Named::Delete => KeyCode::Delete,
            Named::Space => KeyCode::Char(' '),
            _ => return None,
        },
        IcedKey::Character(text) => KeyCode::Char(text.chars().next()?),
        IcedKey::Unidentified => return None,
    };
    let as_ctrl = cfg!(target_os = "macos")
        && modifiers.logo()
        && matches!(code, KeyCode::Char(c) if MAC_CMD_AS_CTRL.contains(&c));
    if modifiers.logo() && !as_ctrl {
        return None;
    }
    let ctrl = modifiers.control() || as_ctrl;
    Some(Key {
        code,
        ctrl,
        alt: modifiers.alt(),
        shift: modifiers.shift() && (ctrl || !matches!(code, KeyCode::Char(_))),
    })
}

/// A key press as the core's [`Key`]: `plain` is the key without the
/// modifiers, `logical` with them (as the layout makes it). With alt, ctrl
/// or Cmd the key as if alone (Option+1 on a Mac is 1, ctrl+shift+z is no
/// `Z`, caps lock or not); a digit with shift is that digit, shifted
/// (whatever symbol the layout puts there).
pub fn pressed(plain: &IcedKey, logical: &IcedKey, modifiers: Modifiers) -> Option<Key> {
    let digit = matches!(plain, IcedKey::Character(t) if t.chars().next().is_some_and(|c| c.is_ascii_digit()));
    let shifted_digit = modifiers.shift() && digit;
    let held = modifiers.alt() || modifiers.control() || modifiers.logo();
    let which = if held || shifted_digit {
        plain
    } else {
        logical
    };
    key(which, modifiers).map(|mut k| {
        k.shift |= shifted_digit;
        k
    })
}

/// What `key` let go of ends ([`keymap::released`]): the ops of the held
/// rows it is a key of (the demo's, a key of the Synth tab's keyboard),
/// the key alone, whatever is held with it now or shows; each is let go
/// of by [`crate::core::Action::Released`].
pub fn released(key: &IcedKey) -> Vec<Op> {
    self::key(key, Modifiers::empty()).map_or_else(Vec::new, |k| keymap::released(k).collect())
}

/// The key's name as the setup screen takes it: one character, `"enter"`
/// or `"esc"` ([`crate::view::setup::choice`]).
pub fn setup_name(key: &IcedKey) -> String {
    match key {
        IcedKey::Named(Named::Enter) => "enter".to_owned(),
        IcedKey::Named(Named::Escape) => "esc".to_owned(),
        IcedKey::Character(text) => text.to_string(),
        _ => String::new(),
    }
}

/// Ctrl alone held (not AltGr, which is ctrl+alt): held in the browser it
/// previews the file selected.
pub fn ctrl_alone(modifiers: Modifiers) -> bool {
    modifiers.control() && !modifiers.alt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ch(c: &str) -> IcedKey {
        IcedKey::Character(c.into())
    }

    #[test]
    fn shifted_digits_and_alt_keys_are_the_plain_key_with_its_modifier() {
        let shift = Modifiers::SHIFT;
        // Shift+1 on a German layout is "!": the digit, shifted.
        let k = pressed(&ch("1"), &ch("!"), shift).unwrap();
        assert_eq!((k.code, k.shift), (KeyCode::Char('1'), true));
        // A capital is its letter, no shift.
        let k = pressed(&ch("v"), &ch("V"), shift).unwrap();
        assert_eq!((k.code, k.shift), (KeyCode::Char('V'), false));
        // Option+1 on a Mac makes "¡": the 1, with alt.
        let k = pressed(&ch("1"), &ch("¡"), Modifiers::ALT).unwrap();
        assert_eq!((k.code, k.alt), (KeyCode::Char('1'), true));
        let k = key(&IcedKey::Named(Named::ArrowUp), shift).unwrap();
        assert_eq!((k.code, k.shift), (KeyCode::Up, true));
        assert!(key(&IcedKey::Named(Named::F1), Modifiers::empty()).is_none());
    }

    /// The system's shortcuts with the logo key held reach nothing: the
    /// Mac's screenshots (Cmd+Shift+3 or 4, Control too for the
    /// clipboard), whatever the layout makes of the digit, are no shifted
    /// digit, and no key of Karaoke mode; Cmd+V on a Mac still pastes.
    #[test]
    fn keys_with_the_logo_key_held_are_the_system_s() {
        let cmd_shift = Modifiers::LOGO | Modifiers::SHIFT;
        let all = cmd_shift | Modifiers::CTRL;
        for digit in ["3", "4"] {
            for logical in [digit, "#", "§", "$"] {
                for held in [cmd_shift, all] {
                    assert_eq!(pressed(&ch(digit), &ch(logical), held), None);
                }
            }
        }
        assert_eq!(key(&IcedKey::Named(Named::Escape), Modifiers::LOGO), None);
        assert_eq!(pressed(&ch("p"), &ch("p"), Modifiers::LOGO), None);
        // Cmd+C is the system's copy, never ctrl+c (quit).
        assert_eq!(key(&ch("c"), Modifiers::LOGO), None);
        let paste = key(&ch("v"), Modifiers::LOGO);
        if cfg!(target_os = "macos") {
            assert_eq!(paste, Some(Key::ctrl('v')));
        } else {
            assert_eq!(paste, None);
        }
        // Let go of, a key still ends what it held (the demo's `p`).
        assert!(released(&ch("p")).contains(&Op::KaraokeDemo));
    }

    /// Undo and redo: ctrl+z whatever caps lock makes of the letter,
    /// ctrl+shift+z apart from it; Cmd for ctrl on a Mac alone.
    #[test]
    fn undo_and_redo_keys_are_the_letter_with_its_modifiers() {
        let ctrl = Modifiers::CTRL;
        assert_eq!(pressed(&ch("z"), &ch("z"), ctrl), Some(Key::ctrl('z')));
        assert_eq!(pressed(&ch("z"), &ch("Z"), ctrl), Some(Key::ctrl('z')));
        let redo = pressed(&ch("z"), &ch("Z"), ctrl | Modifiers::SHIFT);
        assert_eq!(redo, Some(Key::ctrl_shift('z')));
        let cmd = pressed(&ch("z"), &ch("Z"), Modifiers::LOGO | Modifiers::SHIFT);
        if cfg!(target_os = "macos") {
            assert_eq!(cmd, Some(Key::ctrl_shift('z')));
        } else {
            assert_eq!(cmd, None);
        }
    }
}
