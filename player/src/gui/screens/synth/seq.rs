//! The Synth tab with the moments listed ([`crate::core::sequencer`]): the
//! switch between the sounds and the moments over the left column, the
//! theme's moments in it (each by what it is in the game, a dot where it
//! is edited, the accent's where kept), and the sequencer in the middle:
//! the moment's head across it (its name, where it stands, the tier Play
//! plays at, Play, As built and Keep); under it, on the left, its tracks'
//! overview ([`sequencer::steps`]: the height there is; compact while a
//! track is chosen, three whole rows, scrolled past that), a track added,
//! and the track chosen: its bar (its name, written by the keys; its instrument a step either way; its scale; its
//! level; taken away), then on the grid its piano roll
//! ([`sequencer::piano_roll`], the rest of the height) with the note
//! under the cursor's panel (its tiers' chip, fixed or a range, held or as
//! its patch holds it, its velocity); off the grid its settings as sliders
//! and choices. On the right, the full height under the head, the chosen
//! track's instrument's patch (a layered one's layers each its own).

use iced::widget::{column, container, row, scrollable, stack, text, Column, Row, Space};
use iced::{Alignment, Element, Fill, Length, Padding, Widget as _};

use super::patch;
use crate::core::moment_book::Status;
use crate::core::sequencer::{Mode, SeqAction};
use crate::core::synth_tab::SynthAction;
use crate::core::Action;
use crate::gui::look::{self, size, space, Tone};
use crate::gui::pointer::Grab;
use crate::gui::widgets::sequencer::{self, tier_color, tiers, View};
use crate::gui::widgets::{self, Icon};
use crate::gui::window::Message;
use crate::moment::edit::{Edit, NoteOp, TrackOp};
use crate::moment::knobs::{Knob, LEVEL};
use crate::moment::{Degree, Instrument, Notes, Scale, Track};
use crate::theme::Theme;
use crate::view::sequencer::SeqView;
use crate::view::synth::Synth;

/// The ids the tests press.
pub const PLAY: &str = "moment-play";
/// Keep.
pub const KEEP: &str = "moment-keep";
/// As built.
pub const REVERT: &str = "moment-revert";
/// Undo edits.
pub const UNDO: &str = "moment-undo";
/// The overview's canvas.
pub const OVERVIEW: &str = "moment-overview";
/// The roll.
pub const ROLL: &str = "moment-roll";
/// The overview's scrollable, and the chosen track's row in it.
pub const TRACKS: &str = "moment-tracks";
/// The chosen track's row.
pub const CHOSEN: &str = "moment-chosen";
/// The moments' list.
pub const MOMENTS: &str = "synth-moments";

/// The id of moment `k`'s row in the list.
pub fn moment_id(k: usize) -> String {
    format!("moment-{k}")
}

/// The id of the mode's segment (`sounds`, `moments`).
pub fn mode_id(mode: Mode) -> &'static str {
    match mode {
        Mode::Sounds => "synth-mode-sounds",
        Mode::Moments => "synth-mode-moments",
    }
}

fn seq(a: SeqAction) -> Message {
    Message::Act(Action::Synth(SynthAction::Seq(a)))
}

fn label<'a>(said: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(said)
        .size(size::LABEL)
        .font(look::font::label())
        .color(look::faint_ink())
}

/// The switch over the left column: the sounds, or the moments.
pub fn modes<'a>(now: Mode) -> Element<'a, Message> {
    let segments = [(Mode::Sounds, "Sounds"), (Mode::Moments, "Moments")].map(|(m, name)| {
        widgets::segment(name)
            .selected(m == now)
            .id(mode_id(m))
            .on_press(seq(SeqAction::Mode(m)))
    });
    widgets::segmented(segments)
}

/// The theme's moments, a row each, in a scrollable panel.
pub fn list<'a>(s: &SeqView) -> Element<'a, Message> {
    let mut list = Column::<Element<'a, Message>>::new().spacing(2.0);
    for r in &s.rows {
        let k = r.k;
        let dot: Element<'a, Message> = match r.status {
            Status::AsBuilt => Space::new().width(6.0).boxed(),
            status => {
                let tone = if matches!(status, Status::Kept | Status::Own) {
                    look::GOOD
                } else {
                    look::accent()
                };
                widgets::badge(Space::new(), 6.0, tone, look::alpha(tone, 0.0)).boxed()
            }
        };
        let tone = if r.selected { Tone::Ink } else { Tone::Dim };
        let title = if r.title.is_empty() { &r.name } else { r.title };
        let words = row![
            text(title.to_owned())
                .size(size::BODY)
                .style(tone.text())
                .wrapping(text::Wrapping::None)
                .width(Fill),
            text(r.name.clone())
                .size(size::CAPTION)
                .color(look::faint_ink())
                .wrapping(text::Wrapping::None),
        ]
        .spacing(space::S)
        .align_y(Alignment::Center)
        .width(Fill);
        let line = row![words, dot]
            .spacing(space::S)
            .align_y(Alignment::Center)
            .padding(Padding::from([0.0, space::M]));
        let r = widgets::list_row(line.boxed())
            .selected(r.selected)
            .on_press(seq(SeqAction::Moment(r.k)));
        list = list.push(container(r).id(moment_id(k)).boxed());
    }
    widgets::panel(
        scrollable(list.padding(Padding::from([space::XS, 0.0])))
            .id(MOMENTS)
            .height(Fill),
    )
    .padding(widgets::panel::ROWS_INSET)
    .width(Fill)
    .height(Fill)
    .boxed()
}

/// The overview's rows shown at once with a track chosen (compact; more
/// scroll). With none chosen, it takes the height there is.
const ROWS: usize = 3;
/// The patch's column.
const PATCH: f32 = 400.0;
/// The note's panel under the roll: its chips' line.
const NOTE_PANEL: f32 = crate::gui::look::height::SMALL_CONTROL;

/// What the widgets show besides the moment, as `s` has it in `theme`.
fn widget_view(theme: &'static Theme, s: &SeqView) -> View {
    View {
        selected: s.track,
        focus: Some(s.cursor),
        on: s.on,
        keys: s.keys,
        key: s.key,
        span: s.span,
        theme,
        compact: s.track.is_some(),
    }
}

/// The middle: the moment's head across it; under it its overview and
/// the track chosen on the left, its instrument's patch on the right.
pub fn middle<'a>(m: &Synth, s: &SeqView) -> Element<'a, Message> {
    let view = widget_view(m.theme, s);
    let n = s.moment.tracks().len();
    let tall = if view.compact {
        Length::Fixed(sequencer::steps::height(n.min(ROWS), true))
    } else {
        Length::Fill
    };
    // The chosen row marked by a widget of its own over the overview (the
    // overview the stack's base, so its size), for the keys' reveal to
    // keep it in view.
    let (top, h) = sequencer::steps::row_at(s.track.unwrap_or(0), view.compact);
    let mark = column![
        Space::new().height(top),
        container(Space::new()).id(CHOSEN).width(Fill).height(h),
    ];
    let steps = sequencer::steps(s.moment.clone(), view, |a| seq(widget_action(a)));
    let overview = scrollable(
        container(stack![steps, mark])
            .id(OVERVIEW)
            .padding(Padding {
                right: space::M,
                ..Padding::ZERO
            }),
    )
    .id(TRACKS)
    .height(tall);
    let add = row![add_track(), Space::new().width(Fill), keys_said(s),]
        .spacing(space::S)
        .align_y(Alignment::Center);
    let chosen = s.track.and_then(|t| Some((t, s.moment.tracks().get(t)?)));
    let below: Element<'a, Message> = match chosen {
        Some((t, track)) => column![
            track_bar(m.theme, s, t, track),
            track_body(m, s, view, t, track)
        ]
        .spacing(space::S)
        .height(Fill)
        .boxed(),
        None => text("Choose a track: its roll opens here, beside its instrument's patch")
            .size(size::BODY)
            .color(look::faint_ink())
            .boxed(),
    };
    // A track chosen: its bar adds one, the keys said under its roll.
    let left = match chosen {
        Some(_) => column![overview, below],
        None => column![overview, add, below],
    }
    .spacing(space::M)
    .width(Fill)
    .height(Fill);
    let mut under = row![left].spacing(space::L).height(Fill);
    if let Some(i) = chosen.and_then(|(_, t)| t.instrument()) {
        under = under.push(patch_column(m, s, i));
    }
    column![head(m.theme, s), under]
        .spacing(space::M)
        .width(Fill)
        .height(Fill)
        .boxed()
}

/// What the widgets' action is to the sequencer.
fn widget_action(a: sequencer::Action) -> SeqAction {
    match a {
        sequencer::Action::Select { track } => SeqAction::Track(Some(track)),
        sequencer::Action::Edit(e) => SeqAction::Edit(e),
        sequencer::Action::Press { focus, on, edit } => SeqAction::Press { focus, on, edit },
    }
}

/// Where the keys are: the sequencer's (its keys said), or the tab's.
fn keys_said<'a>(s: &SeqView) -> Element<'a, Message> {
    let (said, tone) = if s.keys {
        (
            "arrows cursor · enter note · alt ← → move · shift ↑ ↓ degree · + − length · del delete · r roll · esc",
            look::accent(),
        )
    } else {
        (
            "enter, or a press on the grid: the keys here",
            look::faint_ink(),
        )
    };
    text(said)
        .size(size::CAPTION)
        .color(tone)
        .wrapping(text::Wrapping::None)
        .boxed()
}

/// The moment's head: what it is, where it stands, the tier Play plays
/// at, Play, Undo edits, As built and Keep (each faded with nothing to
/// do).
fn head<'a>(theme: &Theme, s: &SeqView) -> Element<'a, Message> {
    let name = column![
        label(format!("moments/{}.toml", s.moment.name)),
        widgets::title(
            if s.title.is_empty() {
                s.moment.name.clone()
            } else {
                s.title.to_owned()
            },
            size::TITLE,
            look::ink()
        ),
    ]
    .spacing(2.0);
    let chips = tiers().fold(
        Row::<Element<'a, Message>>::new().spacing(space::XS),
        |r, tier| {
            let name = tier.map_or("–", |t| t.spec().short);
            r.push(Element::from(
                widgets::chip(name)
                    .small()
                    .lit((s.tier == tier).then_some(tier_color(theme, tier)))
                    .on_press(seq(SeqAction::Tier(tier))),
            ))
        },
    );
    let tone = match s.status {
        Status::AsBuilt | Status::Own => look::faint_ink(),
        Status::Kept => look::GOOD,
        Status::Edited | Status::KeptEdited => look::accent(),
    };
    let mut keep = widgets::secondary("Keep").small().id(KEEP);
    if s.status.edited() {
        keep = keep.on_press(seq(SeqAction::Keep));
    }
    // Clay, as what is pressed is: faded while there is nothing to do.
    let mut revert = widgets::secondary("As built").small().id(REVERT);
    if !matches!(s.status, Status::AsBuilt | Status::Own) {
        revert = revert.on_press(seq(SeqAction::AsBuilt));
    }
    // The edits since the moment was last kept dropped (faded with none).
    let mut undo = widgets::secondary("Undo edits").small().id(UNDO);
    if s.status.edited() {
        undo = undo.on_press(seq(SeqAction::Undo));
    }
    let play = widgets::primary("Play")
        .leading(Icon::Play)
        .key("P")
        .id(PLAY)
        .on_press(seq(SeqAction::Play));
    let said = column![
        row![label("Play at"), chips]
            .spacing(space::S)
            .align_y(Alignment::Center),
        text(format!("The moment: {}", s.status.name()))
            .size(size::LABEL)
            .font(look::font::label())
            .color(tone),
    ]
    .spacing(space::XS)
    .align_x(Alignment::End);
    row![
        name,
        Space::new().width(Fill),
        said,
        Element::from(undo),
        Element::from(revert),
        Element::from(keep),
        Element::from(play),
    ]
    .spacing(space::M)
    .align_y(Alignment::Center)
    .boxed()
}

/// A track added (on the Pluck).
fn add_track<'a>() -> Element<'a, Message> {
    Element::from(
        widgets::ghost("+ Track")
            .small()
            .id("moment-add")
            .on_press(seq(SeqAction::Edit(Edit::Add {
                instrument: Instrument::named("Pluck"),
            }))),
    )
}

/// The chosen track's bar: its name (written by the keys), its
/// instrument a step either way, its scale (on the grid), its level (a
/// track of notes'), taken away.
fn track_bar<'a>(theme: &Theme, s: &SeqView, t: usize, track: &Track) -> Element<'a, Message> {
    let edit = |op: TrackOp| seq(SeqAction::Edit(Edit::track(t, op)));
    let named: Element<'a, Message> = match &s.naming {
        Some(draft) => text(format!("{draft}▏"))
            .size(size::BODY)
            .color(look::accent())
            .boxed(),
        None => Element::from(
            widgets::ghost(track.name().unwrap_or("no layer name").to_owned())
                .small()
                .id("moment-name")
                .on_press(seq(SeqAction::Name)),
        ),
    };
    let mut first: Row<Element<'a, Message>> =
        row![named].spacing(space::S).align_y(Alignment::Center);
    let steps = matches!(track, Track::Notes(_) | Track::Trail(_) | Track::Climb(_));
    if let Some(now) = track.instrument().filter(|_| steps) {
        let choices = crate::themes::instruments::choices(theme.place());
        // Stepped from where it is among the choices; one not among them
        // (a file's own) steps to the first or the last.
        let to = |by: i32| {
            let n = choices.len() as i32;
            let at = choices.iter().position(|i| i.name == now.name);
            let k = match (at, by > 0) {
                (Some(at), _) => (at as i32 + by).rem_euclid(n),
                (None, true) => 0,
                (None, false) => n - 1,
            };
            edit(TrackOp::Instrument(choices[k as usize].clone()))
        };
        first = first
            .push(Element::from(
                widgets::ghost("‹")
                    .small()
                    .id("moment-instrument-back")
                    .on_press(to(-1)),
            ))
            .push(
                text(now.name.clone())
                    .size(size::BODY)
                    .color(look::ink())
                    .boxed(),
            )
            .push(Element::from(
                widgets::ghost("›")
                    .small()
                    .id("moment-instrument-on")
                    .on_press(to(1)),
            ));
    }
    first = first
        .push(Space::new().width(Fill).boxed())
        .push(add_track())
        .push(Element::from(
            widgets::ghost("Take away")
                .small()
                .id("moment-remove")
                .on_press(edit(TrackOp::Remove)),
        ));
    let mut second: Row<Element<'a, Message>> =
        Row::new().spacing(space::S).align_y(Alignment::Center);
    if let Some(n) = track.grid().filter(|n| n.drum.is_none()) {
        let scales = [
            (Scale::Diatonic, "diatonic"),
            (Scale::Pentatonic, "pentatonic"),
            (Scale::Chord, "chord"),
        ]
        .map(|(scale, name)| {
            widgets::segment(name)
                .selected(n.scale == scale)
                .on_press(edit(TrackOp::Scale(scale)))
        });
        second = second.push(widgets::segmented(scales));
    }
    if let Some(level) = s.knobs.get(LEVEL).filter(|_| track.grid().is_some()) {
        second = second.push(
            container(knob_row(LEVEL, level, s.dragging))
                .width(Fill)
                .boxed(),
        );
    }
    column![first, second].spacing(space::XS).boxed()
}
/// The chosen track: on the grid its roll (the rest of the height) and
/// the note's panel; off it its settings.
fn track_body<'a>(
    m: &Synth,
    s: &SeqView,
    view: View,
    t: usize,
    track: &Track,
) -> Element<'a, Message> {
    match track.grid() {
        Some(_) => column![
            container(sequencer::piano_roll(s.moment.clone(), t, view, |a| {
                seq(widget_action(a))
            }))
            .id(ROLL)
            .height(Fill),
            // One height, a note shown or not: the roll above never jumps.
            container(note_panel(m.theme, s, t, track))
                .height(NOTE_PANEL)
                .align_y(Alignment::Center)
                .clip(true),
            keys_said(s),
        ]
        .spacing(space::S)
        .height(Fill)
        .boxed(),
        None => settings(s, t, track),
    }
}

/// The chosen track's instrument's patch, the full height: its layers (a
/// layered one's, the one shown edited alone) and the patch editor.
fn patch_column<'a>(m: &Synth, s: &SeqView, i: &Instrument) -> Element<'a, Message> {
    let layers = (i.atoms.iter().enumerate()).fold(
        Row::<Element<'a, Message>>::new().spacing(space::XS),
        |r, (k, &a)| {
            r.push(Element::from(
                widgets::chip(a.name())
                    .small()
                    .lit((a == m.patch.atom).then_some(look::accent()))
                    .on_press(Message::Act(Action::Synth(SynthAction::Atom(k)))),
            ))
        },
    );
    let said = if i.atoms.len() > 1 {
        format!(
            "{}: layered, its layer {} shown",
            i.name,
            m.patch.atom.name()
        )
    } else {
        format!("The instrument {}", i.name)
    };
    column![
        label(said),
        layers,
        label("shared by the theme's moments: an edit changes every one"),
        // del reverts the patch while the keys are the tab's alone.
        patch::editor(&m.patch, patch::Columns::One, !s.keys),
    ]
    .spacing(space::XS)
    .width(Length::Fixed(PATCH))
    .height(Fill)
    .boxed()
}

/// The note under the cursor in the roll: its chip (the tiers it plays
/// at, of its track's), fixed or a range (its lowest and highest a step
/// either way, within its scale's rows), held or as its patch holds it,
/// its velocity a step either way.
fn note_panel<'a>(theme: &Theme, s: &SeqView, t: usize, track: &Track) -> Element<'a, Message> {
    let Some((k, n)) = s.note else {
        return text(
            "A note under the cursor shows here: its tiers, its pitch, how long, how hard",
        )
        .size(size::CAPTION)
        .color(look::faint_ink())
        .boxed();
    };
    let edit = |op: NoteOp| seq(SeqAction::Edit(Edit::note(t, k, op)));
    let own = track.tiers();
    let chip = n.tiers.unwrap_or(own);
    let chips = own.iter().fold(
        Row::<Element<'a, Message>>::new().spacing(space::XS),
        |r, tier| {
            r.push(Element::from(
                widgets::chip(tier.map_or("–", |x| x.spec().short))
                    .small()
                    .lit(chip.has(tier).then_some(tier_color(theme, tier)))
                    .struck(!chip.has(tier))
                    .on_press(edit(NoteOp::Tier(tier))),
            ))
        },
    );
    let mut bar: Row<Element<'a, Message>> =
        row![chips].spacing(space::S).align_y(Alignment::Center);
    if let (Some(d), Some(rows)) = (n.degree, track.grid()) {
        let top = rows.scale.top();
        let (low, high) = d.span();
        let range = matches!(d, Degree::Between(_));
        let to = |degree: Degree| edit(NoteOp::Degree(degree));
        let toggle = if range {
            to(Degree::Of(low))
        } else {
            to(Degree::Between([low, (low + 2).min(top)]))
        };
        bar = bar.push(Element::from(
            widgets::chip(if range { "range" } else { "fixed" })
                .small()
                .lit(range.then_some(look::accent()))
                .id("moment-note-range")
                .on_press(toggle),
        ));
        if range {
            bar = bar
                .push(stepper("", low, |v| to(Degree::Between([v, high]))))
                .push(stepper("–", high, |v| to(Degree::Between([low, v]))));
        }
    }
    let held = Notes::held(&n);
    bar = bar.push(Element::from(
        widgets::chip(match held {
            Some(l) => format!("held {l}"),
            None => "one-shot".into(),
        })
        .small()
        .on_press(edit(NoteOp::Stretch(match held {
            Some(_) => None,
            None => Some(s.span.res),
        }))),
    ));
    let vel = |v: f64| edit(NoteOp::Vel((v * 20.0).round() / 20.0));
    bar = bar
        .push(Element::from(
            widgets::ghost("−").small().on_press(vel(n.vel - 0.05)),
        ))
        .push(
            text(format!("{:.2}", n.vel))
                .size(size::LABEL)
                .font(look::font::numbers())
                .boxed(),
        )
        .push(Element::from(
            widgets::ghost("+").small().on_press(vel(n.vel + 0.05)),
        ));
    container(bar.wrap()).boxed()
}

/// `name` and `value` with a step either way.
fn stepper<'a>(
    name: &'static str,
    value: i32,
    to: impl Fn(i32) -> Message,
) -> Element<'a, Message> {
    row![
        label(name),
        Element::from(widgets::ghost("‹").small().on_press(to(value - 1))),
        text(value.to_string())
            .size(size::LABEL)
            .font(look::font::numbers()),
        Element::from(widgets::ghost("›").small().on_press(to(value + 1))),
    ]
    .spacing(space::XS)
    .align_y(Alignment::Center)
    .boxed()
}

/// A track off the grid: what it does, and its settings (a slider each,
/// or its choices).
fn settings<'a>(s: &SeqView, t: usize, track: &Track) -> Element<'a, Message> {
    let rows = s.knobs.iter().enumerate().fold(
        Column::<Element<'a, Message>>::new().spacing(2.0),
        |c, (k, knob)| {
            let row = match knob.choices() {
                [] => knob_row(k, knob, s.dragging),
                _ => choice_row(t, knob),
            };
            c.push(row)
        },
    );
    let card = widgets::card(rows)
        .padding(Padding::from([space::S, space::M]))
        .width(Fill);
    column![
        text(sequencer::steps::summary(track))
            .size(size::BODY)
            .color(look::dim_ink()),
        text("Not a grid of notes: its settings")
            .size(size::CAPTION)
            .color(look::faint_ink()),
        card,
    ]
    .spacing(space::S)
    .width(Fill)
    .boxed()
}

/// The id of setting `k`'s slider.
pub fn knob_id(k: usize) -> String {
    format!("moment-knob-{k}")
}

/// A setting's name before its control.
fn named<'a>(knob: &Knob, control: Element<'a, Message>) -> Element<'a, Message> {
    let name = text(knob.name())
        .size(size::LABEL)
        .color(look::dim_ink())
        .wrapping(text::Wrapping::None)
        .width(96.0);
    row![name, container(control).width(Fill)]
        .spacing(space::S)
        .height(26.0)
        .align_y(Alignment::Center)
        .boxed()
}

/// A number setting's row: its slider (held by the pointer) and value.
fn knob_row<'a>(k: usize, knob: &Knob, held: Option<usize>) -> Element<'a, Message> {
    let track = widgets::track(knob.share())
        .held(held == Some(k))
        .id(knob_id(k))
        .on_press(move |bounds, at| Message::Grab(Grab::MomentKnob(k, bounds), at));
    let control = row![
        container(track).width(Fill),
        text(knob.text())
            .size(size::LABEL)
            .font(look::font::numbers())
            .color(look::ink())
            .width(48.0)
            .align_x(Alignment::End),
    ]
    .spacing(space::M)
    .align_y(Alignment::Center)
    .boxed();
    named(knob, control)
}

/// A choice setting's row: its choices, the one it is lit.
fn choice_row<'a>(t: usize, knob: &Knob) -> Element<'a, Message> {
    let param = knob.param;
    let segments = knob.choices().iter().enumerate().map(|(i, c)| {
        widgets::segment(*c)
            .selected(i as f64 == knob.value)
            .on_press(seq(SeqAction::Edit(Edit::track(
                t,
                TrackOp::Param {
                    param,
                    value: i as f64,
                },
            ))))
    });
    named(knob, widgets::segmented(segments))
}
