//! The Story tab in iced's widgets ([`crate::core::story_tab`]), in the
//! side pane under the tabs: on the left the song's scenes as a strip of
//! thumbnails, the first at the top, a click selecting one; on the right,
//! above, the scene selected's span, the lyric lines it covers and the
//! prompts the story model wrote for it; below, its views as tabs
//! ([`View::all`]: one for each maker more), the picture and its depth
//! large, a maker's Gaussians in the viewer: Karaoke mode's stage
//! ([`StageView`]) drawing the scene, the main button's drag turning the
//! camera about the scene's middle, the secondary's moving it across
//! ([`Grab::Scene`]), the wheel moving it in; what it measured under it
//! with the game's turn for reference. The last view is the song's moods
//! ([`moods`]): its energy and brightness over time with its sections
//! marked (the scene selected lit), each section's best words, and the
//! song's wheel of moods with its best word in the middle; with no story
//! made, the moods alone fill the tab.

use std::fmt::Write as _;

use iced::widget::{
    column, container, opaque, responsive, row, scrollable, stack, text, Column, Space,
};
use iced::{Alignment, ContentFit, Element, Fill, FillPortion, Padding, Size, Widget as _};

use super::list;
use crate::core::keymap::{self, Context, Op};
use crate::core::story_limits::{Axis, THRESHOLD};
use crate::core::story_tab::WIDEST;
use crate::core::story_tab::{self, StoryAction, View};
use crate::core::{Action, State};
use crate::gui::look::{self, size, space};
use crate::gui::pointer::{Grab, WheelOn};
use crate::gui::stage_view::StageView;
use crate::gui::widgets;
use crate::gui::window::Message;
use crate::work::moods::panel::Panel;
use crate::work::story::inspect::Inspected;

/// The strip of thumbnails, in points.
const STRIP_WIDTH: f32 = 200.0;

/// The column of a section's span in the moods' list, in points.
const MOODS_SPAN: f32 = 84.0;
/// The column of a section's energy and brightness there.
const MOODS_AXES: f32 = 110.0;

/// The id of the scrollable the thumbnails are in.
const STRIP: &str = "story-scenes";

/// The id of scene `k`'s thumbnail.
pub fn scene_id(k: usize) -> String {
    format!("story-scene-{k}")
}

/// What keeps the scene selected in view.
pub fn reveal(state: &State) -> widgets::Reveal {
    widgets::Reveal::new(STRIP, scene_id(state.story_tab.scene))
}

fn act(a: StoryAction) -> Message {
    Message::Act(Action::Story(a))
}

/// `t` seconds as minutes and seconds.
fn clock(t: f64) -> String {
    let s = t.max(0.0).round() as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

/// A caption over a group.
fn caption<'a>(s: impl Into<String>) -> Element<'a, Message> {
    text(s.into())
        .size(size::CAPTION)
        .font(look::font::label())
        .color(look::faint_ink())
        .boxed()
}

/// The tab in a pane of `size`: the strip, the scene's words, its views.
pub fn view<'a>(state: &State, size: Size, stage: &StageView) -> Element<'a, Message> {
    let song = story_tab::song(state).map(|p| crate::core::shown_title(state, p));
    let title = song.unwrap_or_else(|| "No song".to_owned());
    let body: Element<'a, Message> = match story_tab::inspected(state) {
        Some(story) => row![
            container(strip(state, story))
                .width(STRIP_WIDTH)
                .height(Fill),
            container(main(state, story, stage))
                .width(Fill)
                .height(Fill),
        ]
        .spacing(space::L)
        .boxed(),
        None => match story_tab::moods(state) {
            Some(panel) => column![
                text(story_tab::missing(state).unwrap_or_default())
                    .size(size::BODY)
                    .color(look::dim_ink()),
                moods(panel, None),
            ]
            .spacing(space::M)
            .boxed(),
            None => text(story_tab::missing(state).unwrap_or_default())
                .size(size::BODY)
                .color(look::dim_ink())
                .boxed(),
        },
    };
    let key = |op| keymap::hint(Context::Story, op);
    let head = row![
        widgets::title(title, size::TITLE, look::ink()),
        Space::new().width(Fill),
        Element::from(
            widgets::ghost("Song before")
                .small()
                .key(key(Op::PageUp))
                .on_press(act(StoryAction::Song(-1)))
        ),
        Element::from(
            widgets::ghost("Next song")
                .small()
                .key(key(Op::PageDown))
                .on_press(act(StoryAction::Song(1)))
        ),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    let body = container(column![head, body].spacing(space::M))
        .padding(space::L)
        .width(size.width)
        .height(size.height);
    opaque(
        stack![list::ground(), body]
            .width(size.width)
            .height(size.height),
    )
    .boxed()
}

/// The scenes as thumbnails, the first at the top, each with its number
/// and span, and "waiting" where it is not taken apart yet.
fn strip<'a>(state: &State, story: &Inspected) -> Element<'a, Message> {
    let mut list = Column::<Element<'a, Message>>::new()
        .spacing(space::XS)
        .width(Fill);
    for (k, (thumb, words)) in story.thumbs.iter().zip(&story.scenes).enumerate() {
        let (from, to) = words.span;
        // Sized here: iced reads a picture's size only once it is loaded.
        let wide = STRIP_WIDTH - 4.0 * space::M;
        let high = wide * thumb.height() as f32 / thumb.width().max(1) as f32;
        let picture = iced::widget::Image::new(widgets::thumbs::handle(thumb))
            .width(wide)
            .height(high);
        let waits = story.depths[k].made().map_or("  waiting", |_| "");
        let label = text(format!("{}   {}–{}{waits}", k + 1, clock(from), clock(to)))
            .size(size::LABEL)
            .font(look::font::numbers());
        let r = widgets::item(column![picture, label].spacing(space::XS).boxed())
            .padding(space::S)
            .selected(k == state.story_tab.scene)
            .on_press(act(StoryAction::Scene(k)));
        list = list.push(container(r).id(scene_id(k)).boxed());
    }
    widgets::panel(
        scrollable(list.padding(space::XS))
            .id(STRIP)
            .width(Fill)
            .height(Fill),
    )
    .padding(widgets::panel::ROWS_INSET)
    .width(Fill)
    .height(Fill)
    .boxed()
}

/// The scene selected's words above, its views below.
fn main<'a>(state: &State, story: &Inspected, stage: &StageView) -> Element<'a, Message> {
    let k = state
        .story_tab
        .scene
        .min(story.scenes.len().saturating_sub(1));
    let Some(words) = story.scenes.get(k) else {
        return Space::new().boxed();
    };
    let (from, to) = words.span;
    let mut said = Column::<Element<'a, Message>>::new()
        .spacing(space::S)
        .width(Fill);
    said = said.push(
        text(format!(
            "Scene {} of {}   {} – {}",
            k + 1,
            story.scenes.len(),
            clock(from),
            clock(to)
        ))
        .size(size::LABEL)
        .font(look::font::label())
        .color(look::ink())
        .boxed(),
    );
    said = said.push(caption("LYRICS"));
    if words.lines.is_empty() {
        said = said.push(
            text("(no lines)")
                .size(size::BODY)
                .color(look::faint_ink())
                .boxed(),
        );
    }
    for line in &words.lines {
        said = said.push(
            text(line.clone())
                .size(size::BODY)
                .color(look::ink())
                .boxed(),
        );
    }
    said = said.push(caption("STORY (GEMMA'S PROMPT)"));
    said = said.push(
        text(words.prompt.clone().unwrap_or_else(|| "(none)".into()))
            .size(size::BODY)
            .color(look::dim_ink())
            .boxed(),
    );
    said = said.push(caption("PICTURE PROMPT (AS FLUX.2 KLEIN WAS GIVEN IT)"));
    said = said.push(
        text(
            words
                .picture_prompt
                .clone()
                .unwrap_or_else(|| "(none)".into()),
        )
        .size(size::BODY)
        .color(look::dim_ink())
        .boxed(),
    );
    let words = widgets::panel(
        scrollable(said.padding(Padding::from([space::S, space::M])))
            .id("story-words")
            .width(Fill)
            .height(Fill),
    )
    .width(Fill)
    .height(FillPortion(1));
    let shown = state.story_tab.view;
    let tabs = widgets::segmented(View::all().into_iter().map(|v| {
        widgets::segment(v.label())
            .selected(v == shown)
            .id(format!("story-view-{}", v.label()))
            .on_press(act(StoryAction::View(v)))
    }));
    let key = keymap::hint(Context::Story, Op::StoryView(1));
    let tabs = row![
        tabs,
        Space::new().width(Fill),
        caption(format!("{key} for the next view"))
    ]
    .align_y(Alignment::Center);
    let pane: Element<'a, Message> = match shown {
        View::Picture => picture(&story.pictures[k]),
        View::Depth => match story.depths[k].made() {
            Some(grey) => picture(grey),
            None => waiting(NOT_TAKEN_APART),
        },
        View::Gaussians(_) => {
            let p = &story.pictures[k];
            viewer(state, Size::new(p.width() as f32, p.height() as f32), stage)
        }
        View::Moods => match story_tab::moods(state) {
            Some(panel) => moods(panel, Some((from as f32, to as f32))),
            None => text(story_tab::moods_missing(state).unwrap_or_default())
                .size(size::BODY)
                .color(look::dim_ink())
                .boxed(),
        },
    };
    column![
        words,
        tabs,
        container(pane).width(Fill).height(FillPortion(2)),
    ]
    .spacing(space::M)
    .boxed()
}

/// The song's moods: on the left its energy and brightness over time (its
/// sections' starts marked, `lit` the scene selected's span, seconds) with
/// each section's best words under them; on the right its wheel of moods.
fn moods<'a>(panel: &Panel, lit: Option<(f32, f32)>) -> Element<'a, Message> {
    let across = |t: f32| t / panel.seconds.max(1e-3);
    let points = (panel.points.iter())
        .map(|&(t, e, b)| (across(t), e, b))
        .collect();
    let marks = (panel.sections.iter().skip(1))
        .map(|s| across(s.from))
        .collect();
    let span = lit.map(|(from, to)| (across(from), across(to)));
    let key = |name: String, color| {
        text(name)
            .size(size::LABEL)
            .font(look::font::label())
            .color(color)
    };
    let (energy, brightness) = panel.song;
    let keys = row![
        key(format!("— energy {energy:+.2}"), look::accent()),
        key(
            format!("— brightness {brightness:+.2}"),
            widgets::moods::bright()
        ),
        Space::new().width(Fill),
        caption("-1 calm, dark   +1 intense, bright (against music on average)"),
    ]
    .spacing(space::L)
    .align_y(Alignment::Center);
    let mut sections = Column::<Element<'a, Message>>::new().spacing(space::XS);
    for s in &panel.sections {
        let words: Vec<String> = (s.top.iter())
            .map(|(w, lift)| format!("{w} {lift:+.3}"))
            .collect();
        sections = sections.push(
            row![
                text(format!("{}–{}", clock(s.from.into()), clock(s.to.into())))
                    .size(size::LABEL)
                    .font(look::font::numbers())
                    .color(look::dim_ink())
                    .width(MOODS_SPAN),
                text(format!("E {:+.2}  B {:+.2}", s.energy, s.brightness))
                    .size(size::LABEL)
                    .font(look::font::numbers())
                    .color(look::dim_ink())
                    .width(MOODS_AXES),
                text(words.join(", "))
                    .size(size::LABEL)
                    .color(look::ink())
                    .width(Fill),
            ]
            .spacing(space::S)
            .boxed(),
        );
    }
    let left = column![
        caption("ENERGY AND BRIGHTNESS (CLAP2-S, EVERY 5 S)"),
        container(widgets::moods::curves(points, marks, span))
            .width(Fill)
            .height(FillPortion(2)),
        keys,
        caption("SECTIONS AND THEIR WORDS"),
        scrollable(sections)
            .id("story-moods")
            .height(FillPortion(3)),
    ]
    .spacing(space::S);
    let spokes = (panel.wheel.iter())
        .map(|(w, l)| ((*w).to_owned(), *l))
        .collect();
    let right =
        column![caption("THE SONG'S MOODS"), widgets::moods::wheel(spokes),].spacing(space::S);
    widgets::panel(
        row![
            container(left).width(FillPortion(3)).height(Fill),
            container(right).width(FillPortion(2)).height(Fill),
        ]
        .spacing(space::L)
        .padding(Padding::from([space::S, space::M])),
    )
    .width(Fill)
    .height(Fill)
    .boxed()
}

/// What the tab says of a scene not taken apart yet
/// ([`crate::work::story::inspect::Depth::NotYet`]),
/// in place of its depth.
pub const NOT_TAKEN_APART: &str =
    "Not made yet: this scene waits to be taken apart (its depth, then each maker's Gaussians)";

/// `said` in the middle of a view, for what is not made yet.
fn waiting<'a>(said: &'static str) -> Element<'a, Message> {
    container(text(said).size(size::BODY).color(look::dim_ink()))
        .center(Fill)
        .boxed()
}

/// A picture as large as it fits.
fn picture<'a>(image: &std::sync::Arc<image::RgbaImage>) -> Element<'a, Message> {
    container(
        iced::widget::Image::new(widgets::thumbs::handle(image))
            .content_fit(ContentFit::Contain)
            .width(Fill)
            .height(Fill),
    )
    .center(Fill)
    .boxed()
}

/// The viewer: the stage drawing the scene from a maker's Gaussians at the
/// shape of its `picture` (its size), as large as it fits, as the picture
/// itself is shown ([`picture`]: at rest the whole picture, nothing cut
/// off), the pointer moving its camera; under it what it measured, the
/// camera's turn against the game's widest, and its keys.
fn viewer<'a>(state: &State, picture: Size, stage: &StageView) -> Element<'a, Message> {
    let tab = &state.story_tab;
    let stage = stage.clone();
    let shown = responsive(move |room| {
        let fit = ContentFit::Contain.fit(picture, room);
        container(
            stack![stage.view(), held()]
                .width(fit.width)
                .height(fit.height),
        )
        .center(Fill)
        .boxed()
    });
    let r = &tab.readout;
    let c = tab.camera;
    let count = r.count.map_or_else(
        || r.note.unwrap_or("").to_owned(),
        |n| format!("{n} Gaussians"),
    );
    let read = r
        .read_ms
        .map_or(String::new(), |ms| format!("read in {ms:.0} ms"));
    // Inside the game's turn: as the game can show it.
    let within = c.turn().abs() <= 1.0 + 1e-4 && c.pitch == 0.0 && c.pan == [0.0; 2];
    let camera = camera_line(state);
    let key = |op| keymap::hint(Context::Story, op);
    let button = |label: &'static str, op: Op, a: StoryAction| {
        Element::from(widgets::ghost(label).small().key(key(op)).on_press(act(a)))
    };
    let toggle = |label: &'static str, on: bool, op: Op, a: StoryAction| {
        Element::from(
            widgets::ghost(label)
                .small()
                .active(on)
                .key(key(op))
                .on_press(act(a)),
        )
    };
    let controls = row![
        button("Widest left", Op::StoryWidest(-1), StoryAction::Widest(-1)),
        button("Picture's camera", Op::StoryReset, StoryAction::Reset),
        button("Widest right", Op::StoryWidest(1), StoryAction::Widest(1)),
        Space::new().width(Fill),
        toggle("Holes", tab.holes, Op::StoryHoles, StoryAction::Holes),
        Element::from(
            widgets::ghost("Quality")
                .small()
                .active(tab.quality)
                .on_press(act(StoryAction::Quality))
        ),
        Element::from(
            widgets::ghost("Safe")
                .small()
                .active(tab.safe)
                .on_press(act(StoryAction::Safe))
        ),
        Element::from(
            widgets::ghost("Measure")
                .small()
                .active(tab.measuring.is_some())
                .on_press(act(StoryAction::Measure))
        ),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    let m = tab.moving;
    let plain = |label: &'static str, a: StoryAction| {
        Element::from(widgets::ghost(label).small().on_press(act(a)))
    };
    let value = |s: String| text(s).size(size::LABEL).font(look::font::numbers());
    let trial = row![
        Element::from(
            widgets::ghost("Play move")
                .small()
                .active(m.playing)
                .on_press(act(StoryAction::Play))
        ),
        Space::new().width(Fill),
        plain("Zoom -", StoryAction::Zoom(-1)),
        value(format!("zoom {:.2}x", m.zoom)),
        plain("Zoom +", StoryAction::Zoom(1)),
        plain("Move -", StoryAction::Strength(-1)),
        value(format!("move x{:.2}", m.strength)),
        plain("Move +", StoryAction::Strength(1)),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    let numbers = row![
        text(count).size(size::LABEL).color(look::ink()),
        text(read).size(size::LABEL).color(look::dim_ink()),
        text(format!("{:.1} ms a frame", r.frame_ms))
            .size(size::LABEL)
            .color(look::dim_ink()),
        text(score_line(state))
            .size(size::LABEL)
            .font(look::font::numbers())
            .color(look::ink()),
        Space::new().width(Fill),
        text(camera)
            .size(size::LABEL)
            .font(look::font::numbers())
            .color(if within { look::GOOD } else { look::WARN }),
    ]
    .spacing(space::L)
    .align_y(Alignment::Center);
    let limits = row![text(limits_line(state))
        .size(size::LABEL)
        .font(look::font::numbers())
        .color(look::dim_ink())];
    column![
        shown,
        numbers,
        limits,
        controls,
        trial,
        caption("drag: turn about the middle depth   right-drag: move across   wheel: in and out"),
    ]
    .spacing(space::S)
    .boxed()
}

/// The camera as the readout tells it: its turn against the game's widest,
/// tip, move across and in; each held at the scene's limit marked so
/// while Safe holds it there.
fn camera_line(state: &State) -> String {
    let tab = &state.story_tab;
    let c = tab.camera;
    let limits = story_tab::limits(state).filter(|_| tab.safe);
    let at = |axis: Axis| {
        if limits.is_some_and(|l| l.held(&c, axis)) {
            " (limit)"
        } else {
            ""
        }
    };
    format!(
        "turn {:+.2}{} (±1 = ±{WIDEST}°)   tip {:+.1}°{}   across {:+.2}{}, {:+.2}{}   in {:+.2}{}",
        c.turn(),
        at(Axis::Turn),
        c.pitch,
        at(Axis::Tip),
        c.pan[0],
        at(Axis::Across),
        c.pan[1],
        at(Axis::Upright),
        c.dolly,
        at(Axis::In),
    )
}

/// The frame's bad share as the readout tells it, where Quality is on.
fn score_line(state: &State) -> String {
    let tab = &state.story_tab;
    match (tab.quality, tab.readout.score) {
        (false, _) => String::new(),
        (true, None) => "bad: measuring...".to_owned(),
        (true, Some(s)) => {
            let rest = story_tab::limits(state).map_or(String::new(), |l| {
                format!(" (limits' own {:.1} %)", 100.0 * l.from)
            });
            format!("bad {:.1} %{rest}", 100.0 * s)
        }
    }
}

/// The scene's limits as the tab tells them, each way of each move (the
/// turn against the game's widest) and the move in they hold at: as
/// Measure measured them here (or that they are not yet), with how far the
/// bad share may rise and how long that took, and beside them as they were
/// measured and kept as its story was prepared
/// ([`story_tab::Readout::stored`]: karaoke's).
fn limits_line(state: &State) -> String {
    let tab = &state.story_tab;
    let measured = match &tab.limits {
        Some((k, l, ms)) if story_tab::scene_key(state).as_ref() == Some(k) => Some((l, ms)),
        _ => None,
    };
    let kept = match &tab.readout.stored {
        Some(l) => format!("kept:  {}", limits_said(l)),
        None => "kept:  none (measured as the song is prepared)".to_owned(),
    };
    let Some((l, ms)) = measured else {
        let here = if tab.measuring.is_some() {
            "limits: measuring..."
        } else {
            "limits: not measured (Measure)"
        };
        return format!("{here}\n{kept}");
    };
    format!(
        "limits: {}   (bad +{:.0} %; {ms:.0} ms)\n{kept}",
        limits_said(l),
        100.0 * THRESHOLD,
    )
}

/// `l` as the tab says it, each way of each move (the turn against the
/// game's widest), then the move in they were measured at
/// ([`crate::core::story_limits::Limits::dolly`]).
fn limits_said(l: &crate::core::story_limits::Limits) -> String {
    let (turn, tip, across, upright, dolly) = (
        l.of(Axis::Turn),
        l.of(Axis::Tip),
        l.of(Axis::Across),
        l.of(Axis::Upright),
        l.of(Axis::In),
    );
    format!(
        "turn {:+.2} / {:+.2}   tip {:+.1}° / {:+.1}°   across {:+.3} / {:+.3}   down {:+.3} / up {:+.3}   out {:+.2} / in {:+.2}   at in {:+.2}",
        turn.0 / WIDEST,
        turn.1 / WIDEST,
        tip.0,
        tip.1,
        across.0,
        across.1,
        upright.0,
        upright.1,
        dolly.0,
        dolly.1,
        l.dolly,
    )
}

/// What the pointer does over the viewer: the main button's drag turns
/// the camera about the scene's middle, the secondary's moves it across
/// ([`Grab::Scene`]), the wheel moves it in and out.
fn held<'a>() -> Element<'a, Message> {
    widgets::area()
        .id("story-viewer")
        .on_press(|bounds, at| {
            Message::Grab(
                Grab::Scene {
                    pan: false,
                    bounds,
                    from: at,
                },
                at,
            )
        })
        .on_right_press(|bounds, at| {
            Message::Grab(
                Grab::Scene {
                    pan: true,
                    bounds,
                    from: at,
                },
                at,
            )
        })
        .on_scroll(|_, _, delta| {
            Message::Steps(
                WheelOn::Scene,
                delta,
                Box::new((
                    Action::Story(StoryAction::Dolly(1)),
                    Action::Story(StoryAction::Dolly(-1)),
                )),
            )
        })
        .into()
}

/// The tab as an outline: the song, its scenes (the selected marked) with
/// their spans (those not taken apart yet marked waiting), the selected
/// one's words and whether its depth is made, the view and the camera.
pub fn outline(state: &State) -> String {
    let mut out = String::new();
    let Some(story) = story_tab::inspected(state) else {
        let _ = writeln!(out, "{}", story_tab::missing(state).unwrap_or_default());
        moods_outline(state, &mut out);
        return out;
    };
    if let Some(p) = story_tab::song(state) {
        let _ = writeln!(out, "song {}", crate::core::shown_title(state, p));
    }
    for (k, s) in story.scenes.iter().enumerate() {
        let mark = if k == state.story_tab.scene { ">" } else { " " };
        let waits = story.depths[k].made().map_or(" waiting", |_| "");
        let _ = writeln!(
            out,
            "{mark} {} {}-{}{waits}",
            k + 1,
            clock(s.span.0),
            clock(s.span.1)
        );
    }
    let k = state.story_tab.scene;
    if let Some(s) = story.scenes.get(k) {
        for l in &s.lines {
            let _ = writeln!(out, "  | {l}");
        }
        let _ = writeln!(out, "  story: {}", s.prompt.as_deref().unwrap_or("-"));
        let _ = writeln!(
            out,
            "  picture: {}",
            s.picture_prompt.as_deref().unwrap_or("-")
        );
        let depth = story.depths[k].made().map_or(NOT_TAKEN_APART, |_| "made");
        let _ = writeln!(out, "  depth: {depth}");
    }
    let tab = &state.story_tab;
    let views: Vec<String> = (View::all().into_iter())
        .map(|v| {
            let mark = if v == tab.view { "*" } else { "" };
            format!("{mark}{}", v.label())
        })
        .collect();
    let _ = writeln!(out, "views: {}", views.join(" | "));
    let _ = writeln!(out, "camera: {:?}", tab.camera);
    moods_outline(state, &mut out);
    out
}

/// The song's moods in the outline: the song's, then each section's.
fn moods_outline(state: &State, out: &mut String) {
    let Some(panel) = story_tab::moods(state) else {
        let why = story_tab::moods_missing(state).unwrap_or("-");
        let _ = writeln!(out, "moods: {why}");
        return;
    };
    let (e, b) = panel.song;
    let wheel: Vec<&str> = panel.wheel.iter().map(|(w, _)| *w).collect();
    let _ = writeln!(
        out,
        "moods: energy {e:+.2} brightness {b:+.2}, middle {}, wheel {}",
        panel.middle(),
        wheel.join(" ")
    );
    for s in &panel.sections {
        let words: Vec<&str> = s.top.iter().map(|(w, _)| *w).collect();
        let _ = writeln!(
            out,
            "  {}-{} {:+.2} {:+.2} {}",
            clock(s.from.into()),
            clock(s.to.into()),
            s.energy,
            s.brightness,
            words.join(", ")
        );
    }
}
