//! A raised piece of felt or clay ([`Plate`]) drawn in iced's own quads, so
//! it draws the same on the GPU and on the CPU renderer: the glow round it
//! where the pointer is over it, the wide soft shade it casts, and its body
//! lit from above (lighter at its top than at its foot: matte, no gloss)
//! with the tight shade at its foot under it. Felt lying flat is its body
//! alone, one quad.
//!
//! Two materials, never mixed in one piece ([`Material`]): clay for what
//! is pressed (a button to take, the track's thumb, the selected row's
//! bead), felt for what holds things (the panels, the rows, the tabs, a
//! felt button). Under the pointer either lifts, grows a little and casts
//! a longer shade; pressed, clay squashes (wider, lower, sitting down on
//! its foot) and felt compresses in place (flatter, darker, its shade
//! gone).

use std::f32::consts::PI;

use iced::advanced::renderer::Quad;
use iced::gradient::Linear;
use iced::{Background, Border, Color, Gradient, Rectangle, Renderer, Shadow, Vector};

use crate::gui::look::{self, depth};

/// What a plate is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Material {
    /// Felt: what holds things. Softly lit; compresses in place when
    /// pressed.
    Felt,
    /// Clay: what is pressed. Domed and matte; squashes when pressed.
    Clay,
}

impl Material {
    /// How rounded it is: how much lighter its top than its foot.
    fn dome(self) -> f32 {
        match self {
            Material::Felt => 0.3,
            Material::Clay => 1.0,
        }
    }
}

/// One raised piece, as it is drawn.
#[derive(Clone, Copy, Debug)]
pub struct Plate {
    /// Where its body rests.
    bounds: Rectangle,
    /// Its corners' radius (more than half its height: a pill).
    radius: f32,
    /// Its body's colour (at its middle).
    fill: Color,
    material: Material,
    /// How high it stands off what it lies on (0: lying on it, 1: a
    /// button): how strong and how far its shades, how far it lifts.
    height: f32,
    /// How far the pointer's hover has eased in (0 to 1).
    hover: f32,
    /// How far it is pressed (0 to 1).
    press: f32,
    /// The glow round it (transparent: none).
    glow: Color,
    /// The thread round its edge (transparent: none).
    edge: Color,
}

impl Plate {
    /// A piece of felt of `fill` over `bounds`, its corners `radius`, lying
    /// on what is under it.
    pub fn felt(bounds: Rectangle, radius: f32, fill: Color) -> Plate {
        Plate {
            bounds,
            radius,
            fill,
            material: Material::Felt,
            height: 0.0,
            hover: 0.0,
            press: 0.0,
            glow: Color::TRANSPARENT,
            edge: Color::TRANSPARENT,
        }
    }

    /// A piece of clay of `fill` over `bounds`, its corners `radius`,
    /// standing as a button does.
    pub fn clay(bounds: Rectangle, radius: f32, fill: Color) -> Plate {
        Plate {
            material: Material::Clay,
            height: 1.0,
            ..Plate::felt(bounds, radius, fill)
        }
    }

    /// A piece of `material`.
    pub fn of(material: Material, bounds: Rectangle, radius: f32, fill: Color) -> Plate {
        match material {
            Material::Felt => Plate::felt(bounds, radius, fill),
            Material::Clay => Plate::clay(bounds, radius, fill),
        }
    }

    /// As high off what it lies on as `height`.
    pub fn height(self, height: f32) -> Plate {
        Plate {
            height: height.max(0.0),
            ..self
        }
    }

    /// The pointer's hover eased in by `hover` (0 to 1).
    pub fn hover(self, hover: f32) -> Plate {
        Plate {
            hover: hover.clamp(0.0, 1.0),
            ..self
        }
    }

    /// Pressed by `press` (0 to 1).
    pub fn press(self, press: f32) -> Plate {
        Plate {
            press: press.clamp(0.0, 1.0),
            ..self
        }
    }

    /// Glowing in `glow`.
    pub fn glow(self, glow: Color) -> Plate {
        Plate { glow, ..self }
    }

    /// Its edge in `edge`.
    pub fn edge(self, edge: Color) -> Plate {
        Plate { edge, ..self }
    }

    /// How far it stands up now: its height, lowered by a press (felt's
    /// shade gone when pressed all the way, clay's sitting low).
    fn standing(&self) -> f32 {
        let pressed = match self.material {
            Material::Felt => 1.0,
            Material::Clay => 0.7,
        };
        self.height.min(1.0) * (1.0 - pressed * self.press)
    }

    /// Where its body is drawn: lifted and grown under the pointer, and
    /// pressed (clay squashed onto its foot, felt where it rests).
    pub fn body(&self) -> Rectangle {
        let b = self.bounds;
        let rise = self.hover * (1.0 - self.press) * self.height.min(1.0);
        let grow = 1.0 + depth::GROW * rise;
        let (wider, lower) = match self.material {
            Material::Clay => (
                1.0 + depth::SQUASH.0 * self.press,
                1.0 - depth::SQUASH.1 * self.press,
            ),
            Material::Felt => (1.0, 1.0),
        };
        let (width, height) = (b.width * grow * wider, b.height * grow * lower);
        // Squashed, its middle comes down by half the height it lost, so
        // its foot stays where it rests; grown, it grows round its middle.
        let middle = b.center_y() + b.height * (1.0 - lower) / 2.0 - depth::LIFT * rise;
        Rectangle {
            x: b.center_x() - width / 2.0,
            y: middle - height / 2.0,
            width,
            height,
        }
    }

    /// Draws it: the glow, the soft shade, the body (with the tight shade
    /// at its foot).
    pub fn draw(&self, renderer: &mut Renderer) {
        use iced::advanced::Renderer as _;
        let b = self.body();
        if b.width <= 0.0 || b.height <= 0.0 || self.fill.a <= 0.0 {
            return;
        }
        let radius = self.radius.min(b.width / 2.0).min(b.height / 2.0);
        let cast = |color: Color, offset: f32, blur: f32| Quad {
            bounds: b,
            border: Border {
                radius: radius.into(),
                ..Border::default()
            },
            shadow: Shadow {
                color,
                offset: Vector::new(0.0, offset),
                blur_radius: blur,
            },
            ..Quad::default()
        };
        let clear = Background::Color(Color::TRANSPARENT);
        let glow = look::alpha(self.glow, self.glow.a * (1.0 - self.press));
        if glow.a > 0.0 {
            renderer.fill_quad(cast(glow, 0.0, depth::GLOW), clear);
        }
        let standing = self.standing();
        let longer = 1.0 + 0.6 * self.hover * (1.0 - self.press);
        if standing > 0.0 {
            let (drop, blur) = depth::AMBIENT;
            let shade = look::shade(0.4 * self.fill.a * standing);
            renderer.fill_quad(cast(shade, drop * standing * longer, blur * longer), clear);
        }
        let mut body = cast(
            look::shade(0.55 * self.fill.a * standing),
            depth::CONTACT * standing,
            2.0,
        );
        if standing <= 0.0 {
            body.shadow = Shadow::default();
        }
        body.border = Border {
            color: self.edge,
            width: if self.edge.a > 0.0 {
                look::line::EDGE
            } else {
                0.0
            },
            radius: radius.into(),
        };
        // Pressed felt is flatter and darker; pressed clay a little darker.
        let (flatten, darken) = match self.material {
            Material::Felt => (self.press, 0.12),
            Material::Clay => (0.0, 0.06),
        };
        let dome = self.material.dome() * (1.0 - flatten);
        let fill = look::lit(self.fill, -darken * self.press);
        let lift = 0.12 * dome;
        renderer.fill_quad(
            body,
            if lift > 0.0 {
                vertical(look::lit(fill, lift), look::lit(fill, -lift))
            } else {
                Background::Color(fill)
            },
        );
    }
}

/// A gradient from `top` at the top to `foot` at the foot.
fn vertical(top: Color, foot: Color) -> Background {
    Background::Gradient(Gradient::Linear(
        Linear::new(PI).add_stop(0.0, top).add_stop(1.0, foot),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn button() -> Rectangle {
        Rectangle::new(iced::Point::new(10.0, 20.0), iced::Size::new(100.0, 34.0))
    }

    /// Under the pointer a plate lifts and grows; pressed, clay squashes
    /// wider and lower onto its foot and felt stays where it rests.
    #[test]
    fn clay_squashes_and_felt_compresses_in_place() {
        let b = button();
        let over = Plate::clay(b, 17.0, Color::WHITE).hover(1.0).body();
        assert!(over.y < b.y - depth::LIFT + 1.0 && over.width > b.width);
        let pressed = Plate::clay(b, 17.0, Color::WHITE).press(1.0).body();
        assert!(pressed.width > b.width && pressed.height < b.height);
        assert!((pressed.y + pressed.height - (b.y + b.height)).abs() < 1e-3);
        let felt = Plate::felt(b, 17.0, Color::WHITE).height(0.6).press(1.0);
        assert_eq!(felt.body(), b);
        assert_eq!(felt.standing(), 0.0);
        // Lying flat, felt does not lift.
        assert_eq!(Plate::felt(b, 17.0, Color::WHITE).hover(1.0).body(), b);
    }
}
