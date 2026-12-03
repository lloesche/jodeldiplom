//! The Themes tab in iced's widgets ([`crate::core::themes_tab`]), drawn
//! from its model ([`crate::view::themes::ThemesView`]) in the side pane
//! under the tabs, on its panel: across the top the switch between the
//! theme's sounds and its moments and the theme selected (its title, its
//! base, what it is); under it on the left the themes (each by its title,
//! its name and base under it, the one selected with the accent's bar),
//! with the moments shown the theme's moments under them; on the right
//! the section: the roles and their sounds ([`sounds`], the sound list
//! floating over its right while open), or the moments' sequencer
//! ([`seq`]).

pub mod seq;
pub mod sounds;

use iced::widget::{column, container, opaque, row, stack, text, Column, Space};
use iced::{Alignment, Element, Fill, Padding, Size, Widget as _};

use super::list;
use crate::core::themes_tab::{Section, ThemesAction};
use crate::core::{Action, State};
use crate::gui::look::{self, height, size, space, Tone};
use crate::gui::widgets::{self, Reveal};
use crate::gui::window::Message;
use crate::view::themes::{ThemeRow, ThemesView};

/// The left column's width, in points.
const LEFT: f32 = 260.0;
/// The sound list's width and how much of the section's height it takes
/// at most.
const PICKER_WIDTH: f32 = 380.0;
const PICKER_HEIGHT: f32 = 520.0;
/// The id of the themes' list.
pub const THEMES: &str = "themes-list";

/// The id of theme `name`'s row.
pub fn theme_id(name: &str) -> String {
    format!("theme-{name}")
}

/// The id of a section's segment.
pub fn section_id(section: Section) -> &'static str {
    match section {
        Section::Sounds => "themes-section-sounds",
        Section::Moments => "themes-section-moments",
    }
}

fn act(a: ThemesAction) -> Message {
    Message::Act(Action::Themes(a))
}

/// What keeps what the keys are on in view: the sound in the list while
/// it is open, else the role; with the moments shown, the chosen track's
/// row in the overview, else the moment in the list.
pub fn reveal(state: &State) -> Reveal {
    let tab = &state.themes_tab;
    if crate::core::sequencer::shown(state) {
        return match tab.seq.track {
            Some(_) => Reveal::new(seq::TRACKS, seq::CHOSEN),
            None => Reveal::new(seq::MOMENTS, seq::moment_id(tab.seq.moment)),
        };
    }
    match tab.picking {
        Some(k) => Reveal::new(sounds::PICKER, sounds::pick_id(k)),
        None => {
            let at = (crate::core::themes_tab::role(state)).and_then(|r| {
                crate::core::themes_tab::roles(state)
                    .iter()
                    .position(|x| x.role == r.role)
            });
            Reveal::new(sounds::ROLES, sounds::role_id(at.unwrap_or(0)))
        }
    }
}

/// The tab in a pane of `size`: its panel, and on it the header, the
/// themes and the section.
pub fn view<'a>(state: &State, size: Size) -> Element<'a, Message> {
    let m = ThemesView::of(state);
    let mut left = Column::<Element<'a, Message>>::new()
        .spacing(space::M)
        .width(LEFT)
        .height(Fill);
    left = left.push(themes(&m));
    let main: Element<'a, Message> = match (m.section, &m.seq) {
        (Section::Sounds, _) => sounds::view(&m),
        (Section::Moments, Some(s)) => {
            left = left.push(seq::list(s));
            seq::editor(s)
        }
        (Section::Moments, None) => container(
            text(format!(
                "The game plays the moments of its own themes so far: {}'s are edited \
                 here once it plays {} too.",
                m.title, m.title
            ))
            .size(size::BODY)
            .color(look::faint_ink()),
        )
        .padding(space::L)
        .boxed(),
    };
    let body = column![
        header(&m),
        row![left, container(main).width(Fill).height(Fill)]
            .spacing(space::L)
            .height(Fill),
    ]
    .spacing(space::M);
    let body = container(body)
        .padding(space::L)
        .width(size.width)
        .height(size.height);
    let mut layers = stack![list::ground(), body]
        .width(size.width)
        .height(size.height);
    // Over the section's right, under the header: the sound list while
    // open.
    if let Some(p) = &m.picker {
        let top = space::L + height::CONTROL + space::M;
        let h = PICKER_HEIGHT.min(size.height - top - space::L).max(160.0);
        let w = PICKER_WIDTH.min(size.width);
        layers = layers.push(
            container(row![
                Space::new().width(Fill),
                opaque(container(sounds::picker(p, h)).width(w))
            ])
            .padding(Padding {
                top,
                right: space::L,
                ..Padding::ZERO
            })
            .width(size.width)
            .boxed(),
        );
    }
    opaque(layers).boxed()
}

/// The header: the switch between the sounds and the moments, and the
/// theme selected (its title, its base, what it is).
fn header<'a>(m: &ThemesView) -> Element<'a, Message> {
    let segments =
        [(Section::Sounds, "Sounds"), (Section::Moments, "Moments")].map(|(section, name)| {
            widgets::segment(name)
                .selected(section == m.section)
                .id(section_id(section))
                .on_press(act(ThemesAction::Section(section)))
        });
    let switch = container(widgets::segmented(segments)).width(LEFT);
    let mut said = vec![m.name.clone()];
    if let Some(base) = &m.base {
        said.push(format!("based on {base}"));
    }
    if !m.played {
        said.push("not played by the game yet".to_owned());
    }
    let about = if m.about.is_empty() {
        said.join(" · ")
    } else {
        format!("{} · {}", said.join(" · "), m.about)
    };
    let mut line = row![
        switch,
        column![
            widgets::title(m.title.clone(), size::TITLE, look::ink()),
            text(about)
                .size(size::CAPTION)
                .color(look::faint_ink())
                .wrapping(text::Wrapping::None)
                .ellipsis(text::Ellipsis::End),
        ]
        .spacing(2.0)
        .width(Fill),
    ]
    .spacing(space::L)
    .height(height::CONTROL)
    .align_y(Alignment::Center);
    if m.read_only {
        line = line.push(
            text("The sound library is not written this session")
                .size(size::CAPTION)
                .color(look::accent())
                .boxed(),
        );
    }
    line.boxed()
}

/// The themes on a panel, a row each: its title, its name and base.
fn themes<'a>(m: &ThemesView) -> Element<'a, Message> {
    let rows = m.themes.iter().fold(
        Column::<Element<'a, Message>>::new().spacing(2.0),
        |c, t| c.push(theme_row(t)),
    );
    widgets::panel(
        container(rows)
            .id(THEMES)
            .padding(Padding::from([space::XS, 0.0])),
    )
    .padding(widgets::panel::ROWS_INSET)
    .width(Fill)
    .boxed()
}

/// A theme's row: its title, and in faint words its name, its base and
/// whose it is.
fn theme_row<'a>(t: &ThemeRow) -> Element<'a, Message> {
    let mut detail = Vec::new();
    if !t.title.eq_ignore_ascii_case(&t.name) {
        detail.push(t.name.clone());
    }
    if let Some(base) = &t.base {
        detail.push(format!("on {base}"));
    }
    if t.mine && !t.built_in {
        detail.push("yours".to_owned());
    } else if t.mine {
        detail.push("changed".to_owned());
    }
    let tone = if t.selected { Tone::Ink } else { Tone::Dim };
    let line = row![
        text(t.title.clone())
            .size(size::BODY)
            .style(tone.text())
            .wrapping(text::Wrapping::None)
            .width(Fill),
        text(detail.join(" · "))
            .size(size::CAPTION)
            .color(look::faint_ink())
            .wrapping(text::Wrapping::None),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center)
    .padding(Padding::from([0.0, space::M]));
    let r = widgets::list_row(line.boxed())
        .selected(t.selected)
        .on_press(act(ThemesAction::Theme(t.name.clone())));
    container(r).id(theme_id(&t.name)).boxed()
}
