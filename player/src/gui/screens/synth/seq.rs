//! The Synth tab with the moments listed ([`crate::core::sequencer`]): the
//! switch between the sounds and the moments over the left column, the
//! theme's moments in it (each by what it is in the game, a dot where it
//! is edited, the accent's where kept), and the sequencer in the middle:
//! the moment's head (its name, where it stands, the tier Play plays at,
//! Play, As built and Keep), its tracks' overview ([`sequencer::steps`]),
//! a track added; and the track chosen: its bar (its name, written by the
//! keys; its instrument a step either way; its scale; taken away), then on
//! the grid its piano roll ([`sequencer::piano_roll`]) with the note under
//! the cursor's panel (its tiers' chip, fixed or a range, held or as its
//! patch holds it, its velocity) beside its instrument's patch; off the
//! grid its settings as sliders and choices beside the patch.

use iced::widget::{column, container, row, scrollable, text, Column, Row, Space};
use iced::{Alignment, Element, Fill, FillPortion, Length, Padding, Widget as _};

use super::patch;
use crate::core::patch_book::PatchStatus;
use crate::core::sequencer::{Mode, SeqAction};
use crate::core::synth_tab::SynthAction;
use crate::core::Action;
use crate::gui::look::{self, size, space, Tone};
use crate::gui::pointer::Grab;
use crate::gui::widgets::sequencer::{self, tier_color, tiers};
use crate::gui::widgets::{self, Icon};
use crate::gui::window::Message;
use crate::moment::edit::{Edit, Knob};
use crate::moment::{Degree, Instrument, Note, Scale, Track};
use crate::theme::Theme;
use crate::view::sequencer::SeqView;
use crate::view::synth::Synth;

/// The ids the tests press.
pub const PLAY: &str = "moment-play";
/// Keep.
pub const KEEP: &str = "moment-keep";
/// As built.
pub const REVERT: &str = "moment-revert";
/// The overview's canvas.
pub const OVERVIEW: &str = "moment-overview";
/// The roll.
pub const ROLL: &str = "moment-roll";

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
            PatchStatus::AsBuilt => Space::new().width(6.0).boxed(),
            status => {
                let tone = if status == PatchStatus::Kept {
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
            .id("synth-moments")
            .height(Fill),
    )
    .padding(widgets::panel::ROWS_INSET)
    .width(Fill)
    .height(Fill)
    .boxed()
}

/// The middle: the moment's head, its overview, and the track chosen.
pub fn middle<'a>(m: &Synth, s: &SeqView) -> Element<'a, Message> {
    let overview = container(
        scrollable(
            container(sequencer::steps(s.moment.clone(), s.view, |a| {
                seq(widget_action(a))
            }))
            .id(OVERVIEW)
            .padding(Padding {
                right: space::M,
                ..Padding::ZERO
            }),
        )
        .id("moment-tracks")
        .height(Fill),
    )
    .height(if s.track.is_some() {
        FillPortion(1)
    } else {
        FillPortion(5)
    });
    let add = row![
        Element::from(
            widgets::ghost("+ Track")
                .small()
                .id("moment-add")
                .on_press(seq(SeqAction::Edit(Edit::Add {
                    instrument: Instrument::named("Pluck")
                })))
        ),
        Space::new().width(Fill),
        keys_said(s),
    ]
    .spacing(space::S)
    .align_y(Alignment::Center);
    let below: Element<'a, Message> = match s
        .track
        .and_then(|t| Some((t, s.moment.tracks().get(t)?)))
    {
        Some((t, track)) => column![track_bar(m.theme, s, t, track), track_body(m, s, t, track)]
            .spacing(space::S)
            .height(FillPortion(3))
            .boxed(),
        None => container(
            text("Choose a track: its roll opens here, beside its instrument's patch")
                .size(size::BODY)
                .color(look::faint_ink()),
        )
        .center_x(Fill)
        .padding(space::L)
        .height(FillPortion(1))
        .boxed(),
    };
    column![head(m.theme, s), overview, add, below]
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
        sequencer::Action::Press { focus, on, edit } => match edit {
            Some(e) => SeqAction::Pressed(focus, on, e),
            None => SeqAction::Cursor(focus, on),
        },
    }
}

/// Where the keys are: the sequencer's (its keys said), or the tab's.
fn keys_said<'a>(s: &SeqView) -> Element<'a, Message> {
    let (said, tone) = if s.view.keys {
        (
            "keys: ← → ↑ ↓ the cursor · enter a note · shift ↑ ↓ a degree · + − longer, shorter · r roll · esc",
            look::accent(),
        )
    } else {
        (
            "enter, or a press on the grid: the keys to the sequencer",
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
/// at, Play, As built and Keep.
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
        PatchStatus::AsBuilt => look::faint_ink(),
        PatchStatus::Kept => look::GOOD,
        _ => look::accent(),
    };
    let mut keep = widgets::secondary("Keep").id(KEEP);
    if matches!(s.status, PatchStatus::Edited | PatchStatus::KeptEdited) {
        keep = keep.on_press(seq(SeqAction::Keep));
    }
    let mut revert = widgets::ghost("As built").id(REVERT);
    if s.status != PatchStatus::AsBuilt {
        revert = revert.on_press(seq(SeqAction::AsBuilt));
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
    let top = row![
        name,
        Space::new().width(Fill),
        said,
        Element::from(revert),
        Element::from(keep),
        Element::from(play),
    ]
    .spacing(space::M)
    .align_y(Alignment::Center);
    top.boxed()
}
/// The chosen track's bar: its name (written by the keys), its
/// instrument a step either way, its scale (on the grid), taken away.
fn track_bar<'a>(theme: &Theme, s: &SeqView, t: usize, track: &Track) -> Element<'a, Message> {
    let edit = |e: Edit| seq(SeqAction::Edit(e));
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
    let mut bar: Row<Element<'a, Message>> = row![label("Track"), named]
        .spacing(space::S)
        .align_y(Alignment::Center);
    if let Some(now) = track
        .instrument()
        .filter(|_| matches!(track, Track::Notes(_) | Track::Trail(_) | Track::Climb(_)))
    {
        let choices = crate::themes::instruments::choices(theme.place());
        let at = choices.iter().position(|i| i.name == now.name).unwrap_or(0) as i32;
        let n = choices.len() as i32;
        let to = |by: i32| choices[(at + by).rem_euclid(n) as usize].clone();
        bar = bar.push(label("Instrument").boxed()).push(Element::from(
            widgets::ghost("‹")
                .small()
                .id("moment-instrument-back")
                .on_press(edit(Edit::Instrument {
                    track: t,
                    instrument: to(-1),
                })),
        ));
        bar = bar.push(
            text(now.name.clone())
                .size(size::BODY)
                .color(look::ink())
                .boxed(),
        );
        bar = bar.push(Element::from(
            widgets::ghost("›")
                .small()
                .id("moment-instrument-on")
                .on_press(edit(Edit::Instrument {
                    track: t,
                    instrument: to(1),
                })),
        ));
    }
    if let Some(n) = track.grid().filter(|n| n.drum.is_none()) {
        let scales = [
            (Scale::Diatonic, "diatonic"),
            (Scale::Pentatonic, "pentatonic"),
            (Scale::Chord, "chord"),
        ]
        .map(|(scale, name)| {
            widgets::segment(name)
                .selected(n.scale == scale)
                .on_press(edit(Edit::Scale { track: t, scale }))
        });
        bar = bar
            .push(label("Scale").boxed())
            .push(widgets::segmented(scales));
    }
    let tier_said: Vec<&str> = track
        .tiers()
        .iter()
        .map(|x| x.map_or("none", |t| t.spec().short))
        .collect();
    bar = bar
        .push(Space::new().width(Fill).boxed())
        .push(
            text(format!("plays at {}", tier_said.join(" ")))
                .size(size::CAPTION)
                .color(tier_color(theme, None))
                .boxed(),
        )
        .push(Element::from(
            widgets::ghost("Take away")
                .small()
                .id("moment-remove")
                .on_press(edit(Edit::Remove { track: t })),
        ));
    bar.boxed()
}

/// The chosen track: on the grid its roll and the note's panel; off it
/// its settings; beside either its instrument's patch.
fn track_body<'a>(m: &Synth, s: &SeqView, t: usize, track: &Track) -> Element<'a, Message> {
    let left: Element<'a, Message> = match track.grid() {
        Some(_) => column![
            container(sequencer::piano_roll(s.moment.clone(), t, s.view, |a| {
                seq(widget_action(a))
            }))
            .id(ROLL)
            .height(Fill),
            note_panel(m.theme, s, t),
        ]
        .spacing(space::S)
        .height(Fill)
        .boxed(),
        None => settings(s, t, track),
    };
    let right: Element<'a, Message> = if let Some(i) = track.instrument() {
        // A layered instrument's layers: the one shown edited alone.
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
            patch::editor(&m.patch)
        ]
        .spacing(space::XS)
        .width(Length::Fixed(400.0))
        .height(Fill)
        .boxed()
    } else {
        Space::new().width(0.0).boxed()
    };
    row![container(left).width(Fill).height(Fill), right]
        .spacing(space::L)
        .height(Fill)
        .boxed()
}

/// The note under the cursor in the roll: its chip (the tiers it plays
/// at, of its track's), fixed or a range (its lowest and highest a step
/// either way), held or as its patch holds it, its velocity a step either
/// way.
fn note_panel<'a>(theme: &Theme, s: &SeqView, t: usize) -> Element<'a, Message> {
    let Some((k, n)) = s.note else {
        return text(
            "A note under the cursor shows here: its tiers, its pitch, how long, how hard",
        )
        .size(size::CAPTION)
        .color(look::faint_ink())
        .boxed();
    };
    let edit = |e: Edit| seq(SeqAction::Edit(e));
    let own = s.moment.tracks()[t].tiers();
    let chip = n.tiers.unwrap_or(own);
    let chips = own.iter().fold(
        Row::<Element<'a, Message>>::new().spacing(space::XS),
        |r, tier| {
            r.push(Element::from(
                widgets::chip(tier.map_or("none", |x| x.spec().short))
                    .small()
                    .lit(chip.has(tier).then_some(tier_color(theme, tier)))
                    .struck(!chip.has(tier))
                    .on_press(edit(Edit::NoteTier {
                        track: t,
                        note: k,
                        tier,
                    })),
            ))
        },
    );
    let mut bar: Row<Element<'a, Message>> = row![label("Note"), chips]
        .spacing(space::S)
        .align_y(Alignment::Center);
    if let Some(d) = n.degree {
        let (low, high) = d.span();
        let range = matches!(d, Degree::Between(_));
        let to = |degree: Degree| {
            edit(Edit::Degree {
                track: t,
                note: k,
                degree,
            })
        };
        let toggle = if range {
            to(Degree::Of(low))
        } else {
            to(Degree::Between([low, (low + 2).min(15)]))
        };
        bar = bar.push(Element::from(
            widgets::chip(if range { "a range" } else { "fixed" })
                .small()
                .lit(range.then_some(look::accent()))
                .id("moment-note-range")
                .on_press(toggle),
        ));
        if range {
            bar = bar
                .push(stepper("low", low, |v| to(Degree::Between([v, high]))))
                .push(stepper("high", high, |v| to(Degree::Between([low, v]))));
        }
    }
    let held = sequencer_len(&n);
    bar = bar.push(Element::from(
        widgets::chip(match held {
            Some(l) => format!("held {l} ticks"),
            None => "as its patch holds it".into(),
        })
        .small()
        .on_press(edit(Edit::Stretch {
            track: t,
            note: k,
            len: match held {
                Some(_) => None,
                None => Some(s.view.span.res),
            },
        })),
    ));
    let vel = |v: f64| {
        edit(Edit::Vel {
            track: t,
            note: k,
            vel: (v * 20.0).round() / 20.0,
        })
    };
    bar = bar
        .push(label("vel").boxed())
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

/// A note's held ticks.
fn sequencer_len(n: &Note) -> Option<i32> {
    crate::moment::Notes::held(n)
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
    let said = sequencer::steps::summary(track);
    let rows = s.knobs.iter().enumerate().fold(
        Column::<Element<'a, Message>>::new().spacing(2.0),
        |c, (k, knob)| c.push(knob_row((t, k), knob, s.dragging)),
    );
    let card = widgets::card(rows)
        .padding(Padding::from([space::S, space::M]))
        .width(Fill);
    column![
        text(said).size(size::BODY).color(look::dim_ink()),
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

/// A setting's row: its name, then its slider and value, or its choices.
fn knob_row<'a>((t, k): (usize, usize), knob: &Knob, held: Option<usize>) -> Element<'a, Message> {
    let name = text(knob.name)
        .size(size::LABEL)
        .color(look::dim_ink())
        .wrapping(text::Wrapping::None)
        .width(120.0);
    let control: Element<'a, Message> = if knob.choices.is_empty() {
        let track = widgets::track(knob.share())
            .held(held == Some(k))
            .id(knob_id(k))
            .on_press(move |bounds, at| Message::Grab(Grab::MomentKnob(k, bounds), at));
        row![
            container(track).width(Fill),
            text(knob.text())
                .size(size::LABEL)
                .font(look::font::numbers())
                .color(look::ink())
                .width(64.0)
                .align_x(Alignment::End),
        ]
        .spacing(space::M)
        .align_y(Alignment::Center)
        .boxed()
    } else {
        let segments = knob.choices.iter().enumerate().map(|(i, c)| {
            widgets::segment(*c)
                .selected(i as f64 == knob.value)
                .on_press(seq(SeqAction::Edit(Edit::Param {
                    track: t,
                    param: knob.param,
                    value: i as f64,
                })))
        });
        widgets::segmented(segments)
    };
    row![name, container(control).width(Fill)]
        .spacing(space::S)
        .height(26.0)
        .align_y(Alignment::Center)
        .boxed()
}
