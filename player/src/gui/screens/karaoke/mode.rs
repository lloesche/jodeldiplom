//! Karaoke mode in the window's own widgets: the stage over the whole
//! window ([`StageView`]: the lyrics, the lane, the count-in, the score,
//! Next, the result); Edit Mode over it while it shows ([`super::edit`]:
//! its band along the top, the voice's waveform under it, a text field, its
//! question); and its controls' bar over the bottom while
//! the pointer is near it ([`crate::core::karaoke::controls`]): the
//! transport, the time heard, the seek bar and the length, the voice
//! slider, the way out, and the keys under them. The bar is a band of the
//! panel's felt along the bottom (its top edge its own fray), fading in
//! and out as the core says ([`crate::core::karaoke::controls::handover`]);
//! the picture never moves for it.
//!
//! Every move of the pointer over the mode goes to the core (it shows the
//! pointer and, near the bottom, the controls); leaving the window, the
//! controls go. The pointer hides over all of it, controls too, while the
//! core says ([`crate::core::karaoke::pointer`]).
//!
//! A small caption in the top left corner says what the story's scenes are
//! drawn from ([`source`]), for a while after they are chosen, then fades
//! out. While the backdrop's loading screen shows
//! ([`crate::gui::backdrop::loading`]: the song's cover until its story's
//! scene is ready), a card of felt says the song's name and artist and what
//! it waits for ([`card`]), fading with it.

use iced::mouse::Cursor;
use iced::widget::{column, container, mouse_area, opaque, row, stack, text, Space};
use iced::Rectangle;
use iced::{Alignment, Color, Element, Fill, Padding, Widget as _};

use crate::core::karaoke::{self, controls};
use crate::core::keymap::Op;
use crate::core::sliders::Slider;
use crate::core::{Action, State};
use crate::gui::backdrop::loading::{Shown, Waits};
use crate::gui::backdrop::scenes::Source;
use crate::gui::look::{self, size, space};
use crate::gui::pointer::{Grab, WheelOn};
use crate::gui::stage_view::StageView;
use crate::gui::widgets::{self, Icon};
use crate::gui::window::Message;
use crate::view::bottom::Seek;

/// The controls' bar's height in points: what the stage keeps the line
/// under a result clear above
/// ([`crate::view::karaoke::KaraokePicture::bar`]).
pub const BAR: f32 = 96.0;
/// The room over it where the pointer brings it in, in points.
const RISE: f32 = 56.0;
/// Two lines of text, in points: how much further up than the bar the
/// pointer brings the controls ([`reach`]).
const TWO_LINES: f32 = 38.0;
/// The width the times take beside the seek bar, in points.
const TIME: f32 = 52.0;
/// The voice slider's track, in points.
const SLIDER: f32 = 160.0;
/// How opaque the bar's felt is, under its controls.
const BAND: f32 = 0.86;
/// The loading card's width, in points, and how opaque its felt is.
const CARD: f32 = 420.0;
const CARD_FELT: f32 = 0.9;
/// How far down the window the loading card sits, a share of its height:
/// clear of the lyrics and the lane.
const CARD_DOWN: f32 = 0.08;

/// The share of a window `height` points high the controls' bar takes,
/// from its bottom.
pub fn bar_share(height: f32) -> f32 {
    (BAR / height.max(1.0)).min(1.0)
}

/// The share of a window `height` points high, from its bottom, where the
/// pointer brings the controls up: the bar and two lines
/// ([`crate::core::Fit::controls_reach`]).
pub fn reach(height: f32) -> f32 {
    ((BAR + TWO_LINES) / height.max(1.0)).min(1.0)
}

/// Karaoke mode for `state`: the stage, Edit Mode's waveform (one of the
/// window's `lanes`) and the rest of it over it while it shows
/// ([`super::edit`]), the controls' bar over its bottom while they show,
/// the pointer heard everywhere over it (a chip carried from Edit Mode's
/// palette following it).
pub fn view<'a>(
    state: &'a State,
    (stage, carried): (&StageView, Option<crate::gui::pointer::Carried>),
    lanes: &'a crate::gui::lanes::Lanes,
) -> Element<'a, Message> {
    let size = stage.size();
    let picture = stage.view();
    let edit = super::edit::view(state, (stage, carried), size);
    let bar: Element<'a, Message> = if controls::shown(state) {
        let shown = controls::handover(controls::fade(state)).1 as f32;
        column![Space::new().height(Fill), self::bar(state, shown)].boxed()
    } else {
        Space::new().boxed()
    };
    let height = size.height.max(1.0);
    let named = karaoke::backdrop_named(state);
    let corner: Element<'a, Message> = match named > 0.0 {
        true => source(stage, named),
        false => Space::new().boxed(),
    };
    let card: Element<'a, Message> = match stage.loading() {
        Some(shown) => card(state, shown, height),
        None => Space::new().boxed(),
    };
    let strip = lanes.view(iced::Point::ORIGIN);
    let heard = mouse_area(stack![picture, strip, card, corner, edit, bar])
        .on_move(move |at| {
            Message::Act(Action::PointerMoved {
                from_bottom: ((height - at.y) / height).clamp(0.0, 1.0),
            })
        })
        .on_exit(Message::Act(Action::PointerLeft))
        .boxed();
    widgets::hide_pointer(heard, karaoke::pointer::hidden(state))
}

/// The loading screen's card (`shown`: how much of it shows, what it
/// waits for), in a window `height` points high: the song's name, its
/// artist and what the backdrop waits for, on a card of felt near the top,
/// as opaque as the loading screen shows.
fn card<'a>(state: &State, shown: Shown, height: f32) -> Element<'a, Message> {
    let a = shown.share.clamp(0.0, 1.0);
    let tone = |c: Color| look::alpha(c, c.a * a);
    let (title, artist) = karaoke::song_index(state)
        .map(|i| crate::view::karaoke::title_and_artist(state, i))
        .unwrap_or_default();
    let line = |s: String, size: f32, color: Color| {
        text(s)
            .size(size)
            .color(tone(color))
            .wrapping(text::Wrapping::None)
            .ellipsis(text::Ellipsis::End)
            .width(Fill)
            .align_x(Alignment::Center)
            .boxed()
    };
    let mut lines: Vec<Element<'a, Message>> = vec![line(title, size::TITLE, look::ink())];
    if !artist.is_empty() {
        lines.push(line(artist, size::BODY, look::dim_ink()));
    }
    if shown.waits != Waits::Nothing {
        lines.push(line(
            shown.waits.line().into(),
            size::CAPTION,
            look::faint_ink(),
        ));
    }
    let lines = iced::widget::Column::with_children(lines).spacing(space::XS);
    let body = widgets::plated(lines, move |b: Rectangle, _: Cursor| {
        let fill = look::alpha(look::panel(), CARD_FELT * a);
        vec![widgets::plate::Felt::new(b, look::radius::PANEL, fill)
            .height(0.6 * a)
            .piece()]
    })
    .padding(Padding::from([space::L, space::XL]))
    .width(CARD);
    column![Space::new().height(height * CARD_DOWN), body]
        .width(Fill)
        .align_x(Alignment::Center)
        .boxed()
}

/// The caption in the top left corner, `shown` of the way in (0 to 1: it
/// fades out a while after the backdrop is chosen): whose Gaussians the
/// scenes are drawn from, and how far zoomed in to cover the frame.
fn source<'a>(stage: &StageView, shown: f32) -> Element<'a, Message> {
    let said = stage
        .scene_source()
        .map_or_else(|| "no story scenes".to_owned(), |s| said(&s));
    let ink = look::dim_ink();
    let ink = Color {
        a: ink.a * shown,
        ..ink
    };
    container(text(said).size(size::CAPTION).color(ink))
        .padding(Padding::from([space::M, space::XL]))
        .width(Fill)
        .align_x(Alignment::Start)
        .boxed()
}

/// How the corner says what the scenes are drawn from (`source`).
fn said(source: &Source) -> String {
    let asked = source.asked.label();
    match source.cover {
        Some(cover) if cover > 1.0 => format!("{asked} (zoomed in ×{cover:.2})"),
        _ => asked.to_owned(),
    }
}
/// The controls' bar, `shown` of the way in (0 to 1): a band of felt
/// under its controls (the room over it, where the pointer brings it in,
/// clear).
fn bar<'a>(state: &State, shown: f32) -> Element<'a, Message> {
    let body = widgets::plated(
        column![controls_row(state, shown), hint(shown)].spacing(space::S),
        move |b: Rectangle, _: Cursor| {
            // Past the window's sides and bottom, so only its top frays.
            let past = iced::Rectangle {
                x: b.x - 8.0,
                width: b.width + 16.0,
                height: b.height + 8.0,
                ..b
            };
            let fill = look::alpha(look::panel(), BAND * shown);
            vec![widgets::plate::Felt::new(past, 0.0, fill)
                .height(0.6 * shown)
                .piece()]
        },
    )
    .padding(Padding::from([space::M, space::XL]))
    .height(BAR)
    .width(Fill)
    .align_y(Alignment::Center);
    column![Space::new().height(RISE), opaque(body)]
        .width(Fill)
        .boxed()
}
/// The transport, the time heard, the seek bar and the length, the voice
/// slider and the way out, `shown` of the way in.
fn controls_row<'a>(state: &State, shown: f32) -> Element<'a, Message> {
    let seek = Seek::of(state);
    let tone = |c: Color| look::alpha(c, c.a * shown);
    let time = |s: &str, color: Color| {
        text(s.to_owned())
            .size(size::CAPTION)
            .font(look::font::numbers())
            .color(tone(color))
    };
    let times = if seek.track {
        look::dim_ink()
    } else {
        look::faint_ink()
    };
    let mut track = widgets::track(seek.share)
        .held(seek.held)
        .opacity(shown)
        .id("karaoke-seek");
    if seek.track && !karaoke::seek_refused(state) {
        track = track.on_press(|bounds, at| Message::Grab(Grab::Seek(bounds), at));
    }
    row![
        transport(state, shown),
        time(&seek.elapsed, times)
            .width(TIME)
            .align_x(Alignment::End),
        Element::from(track),
        time(&seek.total, times).width(TIME),
        versions(state),
        voice(state, shown),
        Element::from(
            widgets::ghost("Leave")
                .leading(Icon::Cross)
                .opacity(shown)
                .id("karaoke-leave")
                .on_press(Message::Act(Action::Op(Op::Back)))
        ),
    ]
    .spacing(space::M)
    .align_y(Alignment::Center)
    .boxed()
}

fn versions<'a>(state: &State) -> Element<'a, Message> {
    let Some(path) = karaoke::song_index(state).and_then(|i| state.queue.paths.get(i)) else {
        return Space::new().boxed();
    };
    let Some(items) = state
        .karaoke
        .takes
        .get(path)
        .filter(|v| !v.is_empty() && !karaoke::edit::on(state))
    else {
        return Space::new().boxed();
    };
    let label = |l: &jodel_lyrics::Lyrics| super::take_name(karaoke::TakeName::of(l));
    let selected = match state.karaoke.lyrics.get(path) {
        Some(karaoke::SongLyrics::Found { shown, .. }) => Some(shown.clone()),
        _ => None,
    };
    let path = path.clone();
    iced::widget::pick_list(
        selected,
        items.clone(),
        move |l: &std::sync::Arc<jodel_lyrics::Lyrics>| label(l),
    )
    .on_select(move |choice| Message::Act(Action::Take(path.clone(), choice)))
    .on_open(Message::Act(Action::TakeMenu(true)))
    .on_close(Message::Act(Action::TakeMenu(false)))
    .text_size(size::CAPTION)
    .font(look::font::body())
    .boxed()
}

/// Previous and next (each holds that song for Next) round play or
/// pause: pause while a song is heard; otherwise play, greyed, for Next
/// is the stage's (the controls have none).
fn transport<'a>(state: &State, shown: f32) -> Element<'a, Message> {
    let act = |op| Message::Act(Action::Op(op));
    let play = if karaoke::pausable(state) {
        widgets::round(Icon::Pause)
            .id("pause")
            .on_press(act(Op::PlayPause))
    } else {
        widgets::round(Icon::Play).id("play")
    };
    row![
        Element::from(
            widgets::button::icon(Icon::Previous)
                .opacity(shown)
                .id("previous")
                .on_press(act(Op::Previous))
        ),
        Element::from(play.opacity(shown)),
        Element::from(
            widgets::button::icon(Icon::Next)
                .opacity(shown)
                .id("next")
                .on_press(act(Op::Skip))
        ),
    ]
    .spacing(space::XS)
    .align_y(Alignment::Center)
    .boxed()
}

/// The voice slider: its label, its track (a press grabs it, the wheel
/// steps it) and its level.
fn voice<'a>(state: &State, shown: f32) -> Element<'a, Message> {
    let slider = Slider::Voice;
    let tone = |c: Color| look::alpha(c, c.a * shown);
    let (label, value) = (look::dim_ink(), look::ink());
    let track = widgets::track(slider.share(state))
        .held(state.karaoke.dragging == Some(slider))
        .opacity(shown)
        .width(SLIDER)
        .id("karaoke-voice")
        .on_press(move |bounds, at| Message::Grab(Grab::Slider(slider, bounds), at));
    let parts = row![
        text(slider.label())
            .size(size::LABEL)
            .font(look::font::label())
            .color(tone(label)),
        Element::from(track),
        text(slider.text(state).trim().to_owned())
            .size(size::CAPTION)
            .font(look::font::numbers())
            .color(tone(value))
            .width(TIME),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    mouse_area(parts)
        .on_scroll(move |delta| {
            let step = |by| Action::KaraokeStep { slider, by };
            Message::Steps(
                WheelOn::Slider(slider),
                delta,
                Box::new((step(1), step(-1))),
            )
        })
        .boxed()
}

/// The keys, in a line under the controls.
fn hint<'a>(shown: f32) -> Element<'a, Message> {
    text(crate::view::karaoke::hint())
        .size(size::CAPTION)
        .font(look::font::body())
        .color(look::alpha(look::faint_ink(), shown))
        .wrapping(text::Wrapping::None)
        .ellipsis(text::Ellipsis::End)
        .width(Fill)
        .align_x(Alignment::Center)
        .boxed()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::karaoke::Backdrop;
    use crate::work::scenes::splats::Maker;

    /// The corner says whose Gaussians were asked for, and how far they
    /// are zoomed in where they are.
    #[test]
    fn the_corner_says_the_source_and_its_zoom() {
        let said_of = |asked, cover| said(&Source { asked, cover });
        let sharp = Backdrop(Maker::Sharp);
        assert_eq!(said_of(sharp, None), "SHARP");
        assert_eq!(said_of(sharp, Some(1.0)), "SHARP");
        assert_eq!(said_of(sharp, Some(1.25)), "SHARP (zoomed in ×1.25)");
        assert_eq!(said_of(Backdrop(Maker::InfiniSplat), None), "InfiniSplat");
    }
}
