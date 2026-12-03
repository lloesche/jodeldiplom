//! The Themes tab's Sounds section: every role of the theme a row on a
//! scrolled panel (the atoms', then the layered ones' under their own
//! heading), each its name, the sound it plays on a chip of the muted
//! clay that opens the sound library's list ([`picker`], floating over
//! the section's right), ▶ to hear it, where its mapping comes from in
//! faint words (a broken one's fallback in the accent's), and a set-back
//! for the user's own mapping.

use iced::widget::{container, mouse_area, row, scrollable, text, Column, Space};
use iced::{Alignment, Element, Fill, Length, Padding, Widget as _};

use crate::core::themes_tab::ThemesAction;
use crate::core::Action;
use crate::gui::look::{self, size, space, Tone};
use crate::gui::widgets::{self, choices, Icon};
use crate::gui::window::Message;
use crate::view::themes::{Picker, RoleRow, ThemesView};

/// The id of the scrollable the roles are in.
pub const ROLES: &str = "themes-roles";
/// The id of the sound list's scrollable.
pub const PICKER: &str = "themes-picker";
/// The id prefix of the sound list's entries (`role-pick-<k>`).
pub const PICK: &str = "role-pick";

/// A role's row, in points: a small button's height and a little.
const ROW: f32 = 46.0;
/// The role's name's column.
const NAME: f32 = 150.0;
/// The sound's chip's column.
const SOUND: f32 = 230.0;

/// The id of role `k`'s row.
pub fn role_id(k: usize) -> String {
    format!("role-{k}")
}

/// The id of role `k`'s sound chip (it opens the list).
pub fn sound_id(k: usize) -> String {
    format!("role-sound-{k}")
}

/// The id of role `k`'s ▶.
pub fn hear_id(k: usize) -> String {
    format!("role-hear-{k}")
}

/// The id of role `k`'s set-back.
pub fn reset_id(k: usize) -> String {
    format!("role-reset-{k}")
}

/// The id of the sound list's entry `k`.
pub fn pick_id(k: usize) -> String {
    format!("{PICK}-{k}")
}

fn act(a: ThemesAction) -> Message {
    Message::Act(Action::Themes(a))
}

/// A heading over a group of rows.
fn heading<'a>(said: &'static str, first: bool) -> Element<'a, Message> {
    container(
        text(said)
            .size(size::CAPTION)
            .font(look::font::label())
            .color(look::faint_ink()),
    )
    .padding(Padding {
        top: if first { space::XS } else { space::M },
        bottom: space::XS,
        left: space::M,
        right: 0.0,
    })
    .boxed()
}

/// The roles in a scrolled panel, the atoms' first.
pub fn view<'a>(m: &ThemesView) -> Element<'a, Message> {
    let mut list = Column::<Element<'a, Message>>::new().spacing(2.0);
    list = list.push(heading("ROLES THE GAME PLAYS", true));
    let mut layered = false;
    for r in &m.roles {
        if r.layered && !layered {
            layered = true;
            list = list.push(heading("LAYERED ROLES (THE MOMENTS' INSTRUMENTS)", false));
        }
        list = list.push(role_row(r));
    }
    widgets::panel(
        scrollable(list.padding(Padding::from([space::XS, 0.0])))
            .id(ROLES)
            .height(Fill),
    )
    .padding(widgets::panel::ROWS_INSET)
    .width(Fill)
    .height(Fill)
    .boxed()
}

/// A role's row: the selected one's bead, its name, its sound's chip, ▶,
/// where it comes from, its set-back.
fn role_row<'a>(r: &RoleRow) -> Element<'a, Message> {
    let k = r.k;
    let bead: Element<'a, Message> = if r.selected {
        widgets::led(8.0, look::accent(), 1.0)
    } else {
        Space::new().width(8.0).boxed()
    };
    let name = text(r.role.clone())
        .size(size::BODY)
        .font(if r.selected {
            look::font::label()
        } else {
            look::font::body()
        })
        .style(if r.selected { Tone::Ink } else { Tone::Dim }.text())
        .wrapping(text::Wrapping::None)
        .width(NAME);
    let chip = mouse_area(choices::opener::<Message>(
        r.sound.clone(),
        text::Ellipsis::End,
    ))
    .on_press(act(ThemesAction::Sounds(r.role.clone())))
    .interaction(iced::mouse::Interaction::Pointer);
    // Its id on the chip itself (a click on its middle opens it), the
    // column its own width.
    let chip = container(container(chip).id(sound_id(k))).width(SOUND);
    let hear = widgets::button::icon(Icon::Play)
        .small()
        .id(hear_id(k))
        .on_press(act(ThemesAction::Hear(r.role.clone())));
    let from: Element<'a, Message> = match &r.broken {
        Some(said) => text(format!("{} · {said}", r.from))
            .size(size::CAPTION)
            .color(look::accent())
            .wrapping(text::Wrapping::None)
            .ellipsis(text::Ellipsis::End)
            .width(Fill)
            .boxed(),
        None => text(r.from.clone())
            .size(size::CAPTION)
            .color(look::faint_ink())
            .wrapping(text::Wrapping::None)
            .ellipsis(text::Ellipsis::End)
            .width(Fill)
            .boxed(),
    };
    let mut line = row![bead, name, chip, Element::from(hear), from]
        .spacing(space::S)
        .align_y(Alignment::Center);
    if r.resettable {
        line = line.push(Element::from(
            widgets::ghost("Set back")
                .small()
                .id(reset_id(k))
                .on_press(act(ThemesAction::Map {
                    role: r.role.clone(),
                    sound: None,
                })),
        ));
    }
    container(line.padding(Padding::from([0.0, space::M])))
        .id(role_id(k))
        .height(ROW)
        .center_y(ROW)
        .width(Fill)
        .boxed()
}

/// The sound list open for a role, floating: its title, then the sounds
/// of its kind (the one it plays lit), each choosing itself, scrolled.
pub fn picker<'a>(p: &Picker, height: f32) -> Element<'a, Message> {
    let role = p.role.clone();
    let list = choices::list(&p.list, 0.0, PICK, move |e| {
        act(ThemesAction::Map {
            role: role.clone(),
            sound: Some(e.name.clone()),
        })
    });
    let head = row![
        text(format!("The sound {} plays", p.role))
            .size(size::LABEL)
            .font(look::font::label())
            .color(look::dim_ink())
            .width(Fill),
        Element::from(
            widgets::ghost("Close")
                .small()
                .id("themes-picker-close")
                .on_press(act(ThemesAction::Close)),
        ),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center)
    .padding(Padding::from([0.0, space::M]));
    let body = Column::<Element<'a, Message>>::new()
        .push(head.boxed())
        .push(scrollable(list).id(PICKER).height(Length::Fill).boxed())
        .spacing(space::XS)
        .height(height);
    choices::floating(body.boxed()).boxed()
}
