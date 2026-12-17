//! The window's view with no window, as the window has it each frame:
//! built ([`Gui::view`]), laid out, its redraw handed over and drawn, by
//! iced's headless renderer on the GPU (wgpu), as the window draws: the
//! player needs a GPU, and the menus' felt and clay are drawn there.
//! Without a wgpu adapter (CI's runners) a test that draws skips with a
//! note.

// Each example takes what it needs of it.
#![allow(dead_code)]

use std::time::{Duration, Instant};

use iced::theme::Base as _;
use iced::Element;
use iced_test::core::renderer::{self, Headless as Headless_};
use iced_test::core::widget::operation::Outcome;
use iced_test::core::widget::Operation;
use iced_test::core::{mouse, shell, window, Event, Size};
use iced_test::runtime::user_interface::{Cache, UserInterface};
use jodeldiplom::gui::window::{Gui, Message};

/// The theme the window draws in.
const THEME: iced::Theme = iced::Theme::Dark;

/// iced's renderer with no window, and what its last frame kept: the
/// widgets' state and the window's size.
pub struct Headless {
    renderer: iced::Renderer,
    cache: Cache,
    size: Size,
}

/// How long one frame of the view took, part by part.
#[derive(Clone, Copy, Debug)]
pub struct Took {
    /// [`Gui::view`].
    pub view: Duration,
    /// Its widgets' tree brought up to date and laid out.
    pub layout: Duration,
    /// The redraw handed over and the widgets drawn (iced's own lists of
    /// what to draw: the GPU is not waited for).
    pub draw: Duration,
}

impl Headless {
    /// A renderer on the GPU with the fonts the player's window has; none
    /// without a GPU (a test that draws skips then, and says so).
    pub fn new() -> Option<Headless> {
        let settings = jodeldiplom::gui::iced_settings();
        for font in settings.fonts {
            iced::advanced::graphics::text::font_system()
                .write()
                .expect("the font system")
                .load_font(font);
        }
        let Some(renderer) = pollster::block_on(<iced::Renderer as Headless_>::new(
            renderer::Settings {
                font: settings.font,
                text_size: settings.text_size,
                line_height: settings.line_height,
                metrics_hinting: settings.metrics_hinting,
            },
            Some("wgpu"),
        )) else {
            eprintln!("no GPU for iced's renderer: skipped");
            return None;
        };
        Some(Headless {
            renderer,
            cache: Cache::default(),
            size: Size::ZERO,
        })
    }

    /// Which renderer draws (wgpu's).
    pub fn name(&self) -> String {
        Headless_::name(&self.renderer)
    }

    /// One frame of `gui`'s view in a window of `size` (logical pixels),
    /// as the window draws it.
    pub fn frame(&mut self, gui: &Gui, size: Size) -> Took {
        let started = Instant::now();
        let view = gui.view();
        self.draw(view, size, started)
    }

    /// `gui`'s view as it stands once what eases (a tab's pill, a row's
    /// selection, an overlay coming in) has come to rest: a frame whose
    /// redraw is a second from now.
    pub fn settled(&mut self, gui: &Gui, size: Size) -> Took {
        let started = Instant::now();
        let view = gui.view();
        let at = started + Duration::from_secs(1);
        self.draw_at(view, size, started, at, mouse::Cursor::Unavailable)
    }

    /// `gui`'s view a moment `after` its last frame: what eases (a row
    /// unfolding) part of its way.
    pub fn after(&mut self, gui: &Gui, size: Size, after: Duration) -> Took {
        let started = Instant::now();
        let view = gui.view();
        self.draw_at(
            view,
            size,
            started,
            started + after,
            mouse::Cursor::Unavailable,
        )
    }

    /// What keeps what the keys are on in view ([`Gui::in_view`]) run on
    /// `gui`'s widgets as the last frame left them, as the window runs it
    /// after a key: a list scrolled to its row.
    pub fn keep_in_view(&mut self, gui: &Gui, size: Size) {
        let Some(mut reveal) = gui.in_view() else {
            return;
        };
        let cache = std::mem::take(&mut self.cache);
        let mut ui = UserInterface::build(gui.view(), size, cache, &mut self.renderer);
        ui.operate(&self.renderer, &mut reveal);
        if let Outcome::Chain(mut next) = Operation::<()>::finish(&reveal) {
            ui.operate(&self.renderer, next.as_mut());
        }
        self.cache = ui.into_cache();
    }

    /// The text field `id` of `gui`'s widgets focused and its text
    /// selected, as the window does as a text comes to be written (typing
    /// replaces it).
    pub fn select_field(&mut self, gui: &Gui, size: Size, id: &'static str) {
        use iced_test::core::widget::{operation, Id};
        let cache = std::mem::take(&mut self.cache);
        let mut ui = UserInterface::build(gui.view(), size, cache, &mut self.renderer);
        ui.operate(
            &self.renderer,
            &mut operation::focusable::focus::<()>(Id::new(id)),
        );
        ui.operate(
            &self.renderer,
            &mut operation::text_input::select_all::<()>(Id::new(id)),
        );
        self.cache = ui.into_cache();
    }

    /// [`Headless::settled`] with the pointer at `pointer`: what eases in
    /// under it (a row's felt, a button's lift) come to rest.
    pub fn hovered(&mut self, gui: &Gui, size: Size, pointer: iced::Point) -> Took {
        let started = Instant::now();
        let view = gui.view();
        let at = started + Duration::from_secs(1);
        self.draw_at(view, size, started, at, mouse::Cursor::Available(pointer))
    }

    /// One frame of `view` (built from `started`) in a window of `size`.
    pub fn draw(&mut self, view: Element<'_, Message>, size: Size, started: Instant) -> Took {
        self.draw_at(
            view,
            size,
            started,
            Instant::now(),
            mouse::Cursor::Unavailable,
        )
    }

    /// [`Headless::draw`] with its redraw at `at`, the pointer at `cursor`.
    fn draw_at(
        &mut self,
        view: Element<'_, Message>,
        size: Size,
        started: Instant,
        at: Instant,
        cursor: mouse::Cursor,
    ) -> Took {
        self.size = size;
        let viewed = Instant::now();
        let cache = std::mem::take(&mut self.cache);
        let mut ui = UserInterface::build(view, size, cache, &mut self.renderer);
        let laid = Instant::now();
        let mut messages = shell::Bus::<Message>::new();
        let redraw = Event::Window(window::Event::RedrawRequested(at));
        let _ = ui.update(
            &window::Headless,
            &shell::Waker::noop(),
            &[redraw],
            cursor,
            &mut self.renderer,
            &mut messages,
        );
        let style = renderer::Style {
            text_color: THEME.base().text_color,
        };
        ui.draw(&mut self.renderer, &THEME, &style, cursor);
        let drawn = Instant::now();
        self.cache = ui.into_cache();
        Took {
            view: viewed - started,
            layout: laid - viewed,
            draw: drawn - laid,
        }
    }

    /// The last frame drawn, rendered at `scale`.
    pub fn screenshot(&mut self, scale: f32) -> image::RgbaImage {
        let (w, h) = (
            (self.size.width * scale).round() as u32,
            (self.size.height * scale).round() as u32,
        );
        let background = THEME.base().background_color;
        let rgba = Headless_::screenshot(&mut self.renderer, Size::new(w, h), scale, background);
        image::RgbaImage::from_raw(w, h, rgba).expect("the screenshot's size")
    }
}
