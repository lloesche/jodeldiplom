//! The menus' felt and clay, as the story's pictures have them: a piece's
//! shape worked out on the GPU (a rounded body, its bevel lit from above,
//! a running stitch along its edge, the shade it casts, the glow round it)
//! and its wool fibres or clay prints from a small swatch ([`gpu`]: one
//! primitive a widget, one instanced draw of one pipeline).
//!
//! Two materials, never mixed in one piece: felt for what holds things
//! and what is only words ([`Felt`]: the ground, [`ground`], the panels,
//! the rows and the selected row's bead, the tabs and their counts, a
//! ghost button's patch; fuzzy-edged, stitched where it is asked, lying on
//! what is under it or raised off it), clay only for what is pressed
//! ([`Clay`]: every real button and chip, the track's thumb; matte,
//! hand-shaped, a thick
//! rolled edge, a thumb's dent clear of its label). Clay answers the
//! pointer: under it it lifts, grows a little and casts a longer shade;
//! pressed, it squashes (wider, lower, sitting down on its foot). Felt
//! does not: a row, a tab or a ghost button eases its own colour.
//!
//! iced draws a layer's primitives after its quads and under its text, and
//! sets a primitive's scissor to its own bounds (within the window), not to
//! what a scrollable or a clipping container hands its children: a widget
//! hands its plates over cut to its viewport ([`draw`]), and draws what
//! lies on them (words, icons, a key's cap, the focus ring) in a layer of
//! its own over them ([`over`]), which draws after the plates.

use iced::advanced::Renderer as _;
use iced::{Color, Rectangle, Renderer};
use iced_wgpu::primitive::Renderer as _;

use crate::gui::look::{self, depth};

pub mod gpu;
#[cfg(test)]
pub mod shape;

/// Half a stitch's thread's width, in points (the shaders' `THREAD_HALF`).
pub const THREAD_HALF: f32 = 0.85;
/// How far past its width a thread's soft edge reaches, in pixels (the
/// shaders' `THREAD_SOFT`).
pub const THREAD_SOFT: f32 = 0.5;
/// The weights of a hand-shaped outline's harmonics (the shaders'
/// `wobble`, `HARMONICS`).
const HARMONICS: [f32; 3] = [0.5, 0.35, 0.2];
/// How far out a hand-shaped outline lies at most, a share of its
/// wobble's amount.
pub const WOBBLE_PEAK: f32 = HARMONICS[0] + HARMONICS[1] + HARMONICS[2];
/// How far a standing piece of felt's outline wobbles, in points (one
/// lying flat keeps its line).
pub const STANDING_WOBBLE: f32 = 0.4;

/// How far in from its edge a piece's stitches run, in points: close to
/// it (a narrow strip, a short patch) and at most (a wide panel).
pub mod inset {
    /// Close to the edge.
    pub const CLOSE: f32 = 2.5;
    /// At most.
    pub const WIDE: f32 = 6.0;
}

/// What the shader draws a piece as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    /// A piece of felt.
    Felt = 0,
    /// A piece of clay.
    Clay = 1,
    /// The window's felt ground: no edge, no shade.
    Ground = 2,
}

/// One piece as the shader takes it, in points: where its body lies and
/// how it is made and lit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    /// Where its body lies.
    body: Rectangle,
    /// Its corners' radius.
    radius: f32,
    /// What it is drawn as.
    kind: Kind,
    /// What fixes its outline's wobble and where its swatch is read.
    seed: u32,
    /// How high it stands (under 0: sunk into what it lies on).
    height: f32,
    /// Its colour, and how much of it shows.
    fill: Color,
    /// The stitches' thread (transparent: none), and how far in from its
    /// edge they run.
    thread: Color,
    /// How far in from its edge the stitches run.
    inset: f32,
    /// The glow round it (its alpha: how strong).
    glow: Color,
    /// The shade it casts (its alpha: how dark), its blur and its drop.
    shade: Color,
    /// The shade's blur.
    blur: f32,
    /// How far the shade drops below it.
    drop: f32,
    /// Hand-made: how far its outline wobbles, its rolled edge's width,
    /// its thumb's dent's depth.
    wobble: f32,
    /// Its rolled edge's width (none at 0: a bevel).
    roll: f32,
    /// Its thumb's dent's depth.
    dent: f32,
    /// How far felt's fibres push its edge in and out (0 to 1: less on a
    /// thin piece, so a track's line stays a line).
    fuzz: f32,
    /// How much light it gives off from within (0 to 1): a clay LED lit
    /// ([`led`]), its colour glowing through the clay, brightest on its dome.
    emit: f32,
    /// Clay with a soft satin sheen ([`Clay::satin`]: sealing wax), not
    /// matte.
    satin: bool,
}

/// What a piece is made of, read: its numbers as [`Piece`] holds them
/// (in points), for what packs it for another pipeline (the karaoke
/// stage's, [`crate::gui::stage::shapes::made::instance`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Numbers {
    /// Where its body lies.
    pub body: Rectangle,
    /// Its corners' radius.
    pub radius: f32,
    /// What it is drawn as.
    pub kind: Kind,
    /// What fixes its hand and where its swatch is read.
    pub seed: u32,
    /// How high it stands (under 0: sunk).
    pub height: f32,
    /// Its colour.
    pub fill: Color,
    /// Its stitches' thread.
    pub thread: Color,
    /// How far in its stitches run.
    pub inset: f32,
    /// Its glow.
    pub glow: Color,
    /// Its shade.
    pub shade: Color,
    /// The shade's blur.
    pub blur: f32,
    /// The shade's drop.
    pub drop: f32,
    /// Its outline's wobble.
    pub wobble: f32,
    /// Its rolled edge.
    pub roll: f32,
    /// Its thumb's dent.
    pub dent: f32,
    /// Felt's fuzz.
    pub fuzz: f32,
    /// The light it gives off.
    pub emit: f32,
    /// Satin, not matte.
    pub satin: bool,
}

impl Piece {
    /// Its numbers, read.
    pub fn numbers(&self) -> Numbers {
        Numbers {
            body: self.body,
            radius: self.radius,
            kind: self.kind,
            seed: self.seed,
            height: self.height,
            fill: self.fill,
            thread: self.thread,
            inset: self.inset,
            glow: self.glow,
            shade: self.shade,
            blur: self.blur,
            drop: self.drop,
            wobble: self.wobble,
            roll: self.roll,
            dent: self.dent,
            fuzz: self.fuzz,
            emit: self.emit,
            satin: self.satin,
        }
    }

    /// The room round its body for its wobble, its shade, its fibres and its
    /// glow: the shader draws that far past it.
    pub fn margin(&self) -> f32 {
        if self.kind == Kind::Ground {
            return 0.0;
        }
        let glow = if self.glow.a > 0.0 { 10.0 } else { 0.0 };
        self.blur * 2.0 + self.drop.abs() + self.wobble * 2.0 + 3.0 + 2.2 * self.fuzz + glow
    }

    /// Its seed mixed with `salt`: pieces alike in size and place across
    /// (the beads of a meter, a column's tags) each made by a hand of its
    /// own, never one print repeated down the column.
    pub fn salted(self, salt: u32) -> Piece {
        Piece {
            seed: (self.seed ^ salt.wrapping_mul(2_654_435_761)) % 65_521,
            ..self
        }
    }

    /// It at `alpha` of itself (fading in or out): its colour, its
    /// stitches and its glow (its shade goes with its colour).
    pub fn faded(self, alpha: f32) -> Piece {
        let fade = |c: Color| look::alpha(c, c.a * alpha.clamp(0.0, 1.0));
        Piece {
            fill: fade(self.fill),
            thread: fade(self.thread),
            glow: fade(self.glow),
            ..self
        }
    }

    /// What it draws on: its body and its margin.
    pub fn extent(&self) -> Rectangle {
        self.body.expand(self.margin())
    }

    /// Whether it draws anything.
    fn shows(&self) -> bool {
        self.fill.a > 0.0 && self.body.width > 0.0 && self.body.height > 0.0
    }
}

/// The window's felt ground over `bounds`, in the dress's ground.
pub fn ground(bounds: Rectangle) -> Piece {
    Piece {
        body: bounds,
        radius: 0.0,
        kind: Kind::Ground,
        seed: 5,
        height: 0.0,
        fill: look::ground(),
        thread: Color::TRANSPARENT,
        inset: 0.0,
        glow: Color::TRANSPARENT,
        shade: Color::TRANSPARENT,
        blur: 0.0,
        drop: 0.0,
        wobble: 0.0,
        roll: 0.0,
        dent: 0.0,
        fuzz: 0.0,
        emit: 0.0,
        satin: false,
    }
}

/// What fixes a piece's wobble and where its swatch is read, from where it
/// rests: its size and how far across (not how far down: a piece in a
/// scrolled list keeps its shape as it scrolls).
fn seed(bounds: Rectangle) -> u32 {
    let w = |v: f32| v.round() as i32 as u32;
    w(bounds.width)
        .wrapping_mul(73_856_093)
        .wrapping_add(w(bounds.height).wrapping_mul(19_349_663))
        .wrapping_add(w(bounds.x).wrapping_mul(83_492_791))
        % 65_521
}

/// The shade a piece casts, `dark` (its alpha), in `color` where it is
/// given one, else the ground darkened ([`look::shade`]).
fn shade(color: Option<Color>, dark: f32) -> Color {
    color.map_or_else(|| look::shade(dark), |c| look::alpha(c, dark))
}

/// How far in from its edge a piece's stitches run.
fn inset(side: f32) -> f32 {
    (side * 0.15).clamp(inset::CLOSE, inset::WIDE)
}

/// A piece of felt, as it is put together: what holds things. Made over
/// its bounds ([`Felt::new`]), or cut first and laid where it goes later
/// ([`Felt::cut`], [`Felt::at`]: what a plated widget lies on).
#[derive(Clone, Copy, Debug)]
pub struct Felt {
    bounds: Rectangle,
    radius: f32,
    fill: Color,
    /// How high it stands off what it lies on (0: lying on it, 1: a raised
    /// patch; under 0: a groove sunk into it).
    height: f32,
    /// The thread it is stitched round with (transparent: none).
    stitch: Color,
    /// How far in from its edge the stitches run (none: by its size).
    inset: Option<f32>,
    /// Floating over what is under it (a list opened over a screen, the
    /// palette), how far it has come in: a long, soft shade.
    floating: Option<f32>,
    /// What makes its hand its own ([`Piece::salted`]).
    salt: u32,
    /// Its hand fixed, whatever its bounds (none: from where it rests).
    seed: Option<u32>,
    /// The colour of the shade it casts (none: the ground's, darkened).
    shade_in: Option<Color>,
}

impl Felt {
    /// Felt of `fill` over `bounds`, its corners `radius`, lying on what is
    /// under it.
    pub fn new(bounds: Rectangle, radius: f32, fill: Color) -> Felt {
        Felt {
            bounds,
            radius,
            fill,
            height: 0.0,
            stitch: Color::TRANSPARENT,
            inset: None,
            floating: None,
            salt: 0,
            seed: None,
            shade_in: None,
        }
    }

    /// Felt of `fill`, its corners `radius`, not yet laid anywhere
    /// ([`Felt::at`]).
    pub fn cut(radius: f32, fill: Color) -> Felt {
        Felt::new(Rectangle::default(), radius, fill)
    }

    /// Laid over `bounds`.
    pub fn at(self, bounds: Rectangle) -> Felt {
        Felt { bounds, ..self }
    }

    /// As high off what it lies on as `height` (under 0: sunk into it).
    pub fn height(self, height: f32) -> Felt {
        Felt { height, ..self }
    }

    /// Stitched round its edge in `thread`.
    pub fn stitch(self, thread: Color) -> Felt {
        Felt {
            stitch: thread,
            ..self
        }
    }

    /// Its stitches `inset` points in from its edge (a narrow strip's close
    /// to it).
    pub fn inset(self, inset: f32) -> Felt {
        Felt {
            inset: Some(inset),
            ..self
        }
    }

    /// Floating over what is under it, `shown` (0 to 1) of the way in: a
    /// card standing high with a long, soft shade.
    pub fn floating(self, shown: f32) -> Felt {
        Felt {
            height: 1.0,
            floating: Some(shown.clamp(0.0, 1.0)),
            ..self
        }
    }

    /// Made by a hand of its own among others alike ([`Piece::salted`]).
    pub fn salt(self, salt: u32) -> Felt {
        Felt { salt, ..self }
    }

    /// Its hand (its outline's wobble, where its fibres are read) fixed by
    /// `seed`, whatever its bounds: a piece that swells, shrinks or moves
    /// (the karaoke stage's) keeps its hand from frame to frame.
    pub fn seed(self, seed: u32) -> Felt {
        Felt {
            seed: Some(seed % 65_521),
            ..self
        }
    }

    /// Its shade cast in `color` (as dark as it would be): over a picture,
    /// where there is no felt's colour to darken (the karaoke stage's).
    pub fn shade_in(self, color: Color) -> Felt {
        Felt {
            shade_in: Some(color),
            ..self
        }
    }

    /// The piece the shader draws.
    pub fn piece(&self) -> Piece {
        let body = self.bounds;
        let side = body.width.min(body.height);
        let standing = self.height.clamp(0.0, 1.0);
        let (drop, blur) = depth::AMBIENT;
        let (dark, blur, drop) = match self.floating {
            Some(shown) => (0.7 * shown, 14.0, 8.0),
            None => (0.5 * standing, blur * standing.max(0.3), drop * standing),
        };
        let shade = shade(self.shade_in, dark);
        Piece {
            body,
            radius: self.radius.min(body.width / 2.0).min(body.height / 2.0),
            kind: Kind::Felt,
            seed: self.seed.unwrap_or_else(|| seed(self.bounds)),
            height: depth::FELT * self.height.min(1.0),
            fill: self.fill,
            thread: self.stitch,
            inset: self.inset.unwrap_or_else(|| inset(side)),
            glow: Color::TRANSPARENT,
            shade,
            blur,
            drop,
            wobble: if standing > 0.0 { STANDING_WOBBLE } else { 0.0 },
            roll: 0.0,
            dent: 0.0,
            fuzz: (side / 20.0).clamp(0.2, 1.0),
            emit: 0.0,
            satin: false,
        }
        .salted(self.salt)
    }
}

/// A piece of clay, as it is put together: what is pressed. Made over its
/// bounds ([`Clay::new`]) or cut first and laid later ([`Clay::cut`],
/// [`Clay::at`]).
#[derive(Clone, Copy, Debug)]
pub struct Clay {
    bounds: Rectangle,
    radius: f32,
    fill: Color,
    /// How high it stands (0 to 1: a button's 1).
    height: f32,
    /// How far the pointer's hover has eased in (0 to 1).
    hover: f32,
    /// How far it is pressed (0 to 1).
    press: f32,
    /// The glow round it (transparent: none).
    glow: Color,
    /// How much light it gives off from within (0 to 1).
    emit: f32,
    /// A small bead (an LED): a short shade, a light hand, no dent.
    bead: bool,
    /// A soft satin sheen, not matte ([`Clay::satin`]).
    satin: bool,
    /// What makes its hand its own ([`Piece::salted`]).
    salt: u32,
    /// Its hand fixed, whatever its bounds (none: from where it rests).
    seed: Option<u32>,
    /// The colour of the shade it casts (none: the ground's, darkened).
    shade_in: Option<Color>,
}

impl Clay {
    /// Clay of `fill` over `bounds`, its corners `radius`, standing as a
    /// button does.
    pub fn new(bounds: Rectangle, radius: f32, fill: Color) -> Clay {
        Clay {
            bounds,
            radius,
            fill,
            height: 1.0,
            hover: 0.0,
            press: 0.0,
            glow: Color::TRANSPARENT,
            emit: 0.0,
            bead: false,
            satin: false,
            salt: 0,
            seed: None,
            shade_in: None,
        }
    }

    /// Clay of `fill`, its corners `radius`, not yet laid anywhere
    /// ([`Clay::at`]).
    pub fn cut(radius: f32, fill: Color) -> Clay {
        Clay::new(Rectangle::default(), radius, fill)
    }

    /// Laid over `bounds`.
    pub fn at(self, bounds: Rectangle) -> Clay {
        Clay { bounds, ..self }
    }

    /// As high as `height` (0 to 1).
    pub fn height(self, height: f32) -> Clay {
        Clay {
            height: height.clamp(0.0, 1.0),
            ..self
        }
    }

    /// The pointer's hover eased in by `hover` (0 to 1).
    pub fn hover(self, hover: f32) -> Clay {
        Clay {
            hover: hover.clamp(0.0, 1.0),
            ..self
        }
    }

    /// Pressed by `press` (0 to 1).
    pub fn press(self, press: f32) -> Clay {
        Clay {
            press: press.clamp(0.0, 1.0),
            ..self
        }
    }

    /// Glowing in `glow`.
    pub fn glow(self, glow: Color) -> Clay {
        Clay { glow, ..self }
    }

    /// Giving off `emit` (0 to 1) of its colour's light from within.
    pub fn emit(self, emit: f32) -> Clay {
        Clay {
            emit: emit.clamp(0.0, 1.0),
            ..self
        }
    }

    /// A small bead: a short shade, a light hand, no thumb's dent.
    pub fn bead(self) -> Clay {
        Clay { bead: true, ..self }
    }

    /// With a soft satin sheen, a touch more than the matte clay's: sealing
    /// wax. Only the karaoke stage's bits draw it
    /// ([`crate::gui::stage::shapes::bits`]).
    pub fn satin(self) -> Clay {
        Clay {
            satin: true,
            ..self
        }
    }

    /// Made by a hand of its own among others alike ([`Piece::salted`]).
    pub fn salt(self, salt: u32) -> Clay {
        Clay { salt, ..self }
    }

    /// Its hand (its outline's wobble, its dent, where its prints are read)
    /// fixed by `seed`, whatever its bounds: a piece that swells, pops or
    /// moves (the karaoke stage's) keeps its hand from frame to frame.
    pub fn seed(self, seed: u32) -> Clay {
        Clay {
            seed: Some(seed % 65_521),
            ..self
        }
    }

    /// Its shade cast in `color` (as dark as it would be): over a picture,
    /// where there is no felt's colour to darken (the karaoke stage's).
    pub fn shade_in(self, color: Color) -> Clay {
        Clay {
            shade_in: Some(color),
            ..self
        }
    }

    /// How far it has risen under the pointer (0 to 1).
    fn rise(&self) -> f32 {
        self.hover * (1.0 - self.press) * self.height
    }

    /// Where its body is drawn: lifted and grown under the pointer,
    /// squashed onto its foot when pressed.
    pub fn body(&self) -> Rectangle {
        let b = self.bounds;
        let rise = self.rise();
        let grow = 1.0 + depth::GROW * rise;
        let (wider, lower) = (
            1.0 + depth::SQUASH.0 * self.press,
            1.0 - depth::SQUASH.1 * self.press,
        );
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

    /// The piece the shader draws.
    pub fn piece(&self) -> Piece {
        let body = self.body();
        let side = body.width.min(body.height);
        let rise = self.rise();
        // Pressed, it sits lower and a little darker.
        let standing = self.height * (1.0 - 0.7 * self.press);
        let longer = 1.0 + rise;
        let (drop, blur) = depth::AMBIENT;
        let (blur, drop, wobble, dent) = if self.bead {
            (
                (side * 0.35).clamp(1.0, 4.0),
                (side * 0.18).clamp(0.5, 2.5),
                (side * 0.04).clamp(0.2, 0.8),
                0.0,
            )
        } else {
            let dent = if body.width >= 2.2 * body.height && body.height >= 20.0 {
                side * 0.044
            } else {
                0.0
            };
            (
                blur * longer * standing.max(0.3),
                drop * longer * standing,
                (side * 0.03).clamp(0.4, 1.6),
                dent,
            )
        };
        Piece {
            body,
            radius: self.radius.min(body.width / 2.0).min(body.height / 2.0),
            kind: Kind::Clay,
            seed: self.seed.unwrap_or_else(|| seed(self.bounds)),
            height: depth::CLAY * self.height * (1.0 + 0.15 * rise) * (1.0 - 0.4 * self.press),
            fill: look::lit(self.fill, -0.06 * self.press),
            thread: Color::TRANSPARENT,
            inset: inset(side),
            glow: look::alpha(self.glow, self.glow.a * (1.0 - self.press)),
            shade: shade(self.shade_in, 0.5 * standing),
            blur,
            drop,
            wobble,
            roll: if side >= 12.0 {
                (side * 0.16).min(6.5)
            } else {
                0.0
            },
            dent,
            fuzz: 0.0,
            emit: self.emit,
            satin: self.satin,
        }
        .salted(self.salt)
    }
}

/// A clay LED over `bounds` in `tone`, `lit` (0 to 1) of the way on: a
/// small bead of matte clay standing low, dull and dark while off (only a
/// hint of the tone, as dark as the well it sits in), its colour shining
/// through it and glowing round it while on. `salt` makes each bead of a
/// row or a column by a hand of its own.
pub fn led(bounds: Rectangle, tone: Color, lit: f32, salt: u32) -> Piece {
    led_clay(bounds, tone, lit).salt(salt).piece()
}

/// As [`led`], with no glow round it: an LED among lines it must keep
/// inside.
pub fn led_flat(bounds: Rectangle, tone: Color, lit: f32, salt: u32) -> Piece {
    led_clay(bounds, tone, lit)
        .glow(Color::TRANSPARENT)
        .salt(salt)
        .piece()
}

/// A clay LED's clay ([`led`]), to be told more before it is made (the
/// karaoke stage's, its shade cast in black).
pub fn led_clay(bounds: Rectangle, tone: Color, lit: f32) -> Clay {
    let lit = lit.clamp(0.0, 1.0);
    let off = look::tint(tone, look::lit(look::ground(), -0.15), 0.32);
    let on = look::lit(tone, 0.08);
    let fill = Color {
        a: tone.a,
        ..crate::gui::style::mix(off, on, lit)
    };
    let side = bounds.width.min(bounds.height);
    Clay::new(bounds, (side * 0.45).min(radius_of(bounds)), fill)
        .height(0.45 + 0.2 * lit)
        .glow(look::alpha(tone, 0.5 * lit * tone.a))
        .emit(0.7 * lit)
        .bead()
}

/// Which way a run of LEDs goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// From the bottom up (a meter).
    Up,
    /// From the left across (a level's row).
    Across,
}

/// Whether an LED glows round itself, or keeps inside its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glow {
    /// Glowing round itself while lit ([`led`]).
    Round,
    /// No glow round it ([`led_flat`]): among lines it must keep inside.
    Flat,
}

/// A run of clay LEDs, as it is put together: over its bounds along its
/// axis, as many as stand its pitch apart (one at least, a gap between
/// two), a level lit from the start (the last bead partly, the one at its
/// peak whole), each in the tone its place in the run takes, each by a
/// hand of its own ([`LedRun::pieces`]). A meter's column, a level's row.
pub struct LedRun<F> {
    bounds: Rectangle,
    axis: Axis,
    pitch: f32,
    gap: f32,
    share: f32,
    peak: Option<f32>,
    tone_at: F,
    salt: u32,
    glow: Glow,
}

impl<F: Fn(f32) -> Color> LedRun<F> {
    /// LEDs over `bounds` along `axis`, each in `tone_at` the share of the
    /// run at its middle: 9 points apart, 2 between two, none lit,
    /// glowing round.
    pub fn new(bounds: Rectangle, axis: Axis, tone_at: F) -> Self {
        LedRun {
            bounds,
            axis,
            pitch: 9.0,
            gap: 2.0,
            share: 0.0,
            peak: None,
            tone_at,
            salt: 0,
            glow: Glow::Round,
        }
    }

    /// `pitch` points apart at most, `gap` between two.
    pub fn spacing(self, pitch: f32, gap: f32) -> Self {
        LedRun { pitch, gap, ..self }
    }

    /// `share` (0 to 1) of them lit.
    pub fn level(self, share: f32) -> Self {
        LedRun {
            share: share.clamp(0.0, 1.0),
            ..self
        }
    }

    /// The bead at `peak` (a share of the run, held) lit whole.
    pub fn peak(self, peak: Option<f32>) -> Self {
        LedRun { peak, ..self }
    }

    /// Its beads' hands their own among other runs.
    pub fn salt(self, salt: u32) -> Self {
        LedRun { salt, ..self }
    }

    /// Glowing round, or not.
    pub fn glow(self, glow: Glow) -> Self {
        LedRun { glow, ..self }
    }

    /// The beads.
    pub fn pieces(&self) -> Vec<Piece> {
        let b = self.bounds;
        let long = match self.axis {
            Axis::Up => b.height,
            Axis::Across => b.width,
        };
        let n = ((long + self.gap) / self.pitch).floor().max(1.0) as usize;
        let step = (long + self.gap) / n as f32;
        let lit = self.share * n as f32;
        let peak = self
            .peak
            .map(|p| (p.clamp(0.0, 1.0) * n as f32).ceil() as usize);
        (0..n)
            .map(|i| {
                let bead = match self.axis {
                    Axis::Up => Rectangle {
                        y: b.y + b.height - (i + 1) as f32 * step + self.gap,
                        height: step - self.gap,
                        ..b
                    },
                    Axis::Across => Rectangle {
                        x: b.x + i as f32 * step,
                        width: step - self.gap,
                        ..b
                    },
                };
                let on = if peak == Some(i + 1) {
                    1.0
                } else {
                    (lit - i as f32).clamp(0.0, 1.0)
                };
                let tone = (self.tone_at)((i as f32 + 0.5) / n as f32);
                let salt = self.salt.wrapping_mul(131).wrapping_add(i as u32);
                match self.glow {
                    Glow::Round => led(bead, tone, on, salt),
                    Glow::Flat => led_flat(bead, tone, on, salt),
                }
            })
            .collect()
    }
}
/// The radius that makes `bounds` a pill.
fn radius_of(bounds: Rectangle) -> f32 {
    bounds.width.min(bounds.height) / 2.0
}

/// A level along a groove over `bounds` (a progress bar, a meter's bar, a
/// slider's line without its thumb): the groove sunk into the felt it lies
/// on, in the thread, and the share done (0 to 1, from the left) in
/// `tone`'s felt lying in it, a little raised.
pub fn groove(bounds: Rectangle, share: f32, tone: Color) -> Vec<Piece> {
    let mut pieces = vec![Felt::new(bounds, radius_of(bounds), look::thread())
        .height(-0.5)
        .piece()];
    let filled = bounds.width * share.clamp(0.0, 1.0);
    if filled > 0.5 {
        let body = Rectangle {
            width: filled.max(bounds.height),
            ..bounds
        };
        pieces.push(Felt::new(body, radius_of(bounds), tone).height(0.2).piece());
    }
    pieces
}

/// A well sunk into the felt, its corners `radius`, in `fill`, not yet
/// laid anywhere ([`Felt::at`]): what holds a readout, a field, a meter's
/// beads.
pub fn well(radius: f32, fill: Color) -> Felt {
    Felt::cut(radius, fill).height(-0.7)
}

/// `pieces` as one primitive, cut to `viewport`: its bounds (the pieces'
/// reach within the viewport) and the pieces from their corner; none
/// where nothing of them shows.
pub fn primitive(viewport: &Rectangle, pieces: &[Piece]) -> Option<(Rectangle, gpu::Plates)> {
    let shown: Vec<&Piece> = pieces.iter().filter(|p| p.shows()).collect();
    let bounds = shown
        .iter()
        .map(|p| p.extent())
        .reduce(|a, b| a.union(&b))?
        .intersection(viewport)?;
    let origin = bounds.position();
    let moved = shown
        .into_iter()
        .map(|p| Piece {
            body: Rectangle::new(
                iced::Point::new(p.body.x - origin.x, p.body.y - origin.y),
                p.body.size(),
            ),
            ..*p
        })
        .collect();
    Some((bounds, gpu::Plates::new(moved)))
}

/// Draws `pieces` in one primitive, cut to `viewport` ([`primitive`]), on
/// iced's GPU renderer (the player needs a GPU and does not start without
/// one).
pub fn draw(renderer: &mut Renderer, viewport: &Rectangle, pieces: &[Piece]) {
    if let Some((bounds, plates)) = primitive(viewport, pieces) {
        renderer.draw_primitive(bounds, plates);
    }
}

/// Draws `content` in a layer of its own over what was drawn before it
/// (the plates under it), cut to `viewport`: the content's own shades and
/// glows reach as far as it.
pub fn over(renderer: &mut Renderer, viewport: &Rectangle, content: impl FnOnce(&mut Renderer)) {
    renderer.with_layer(*viewport, content);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn button() -> Rectangle {
        Rectangle::new(iced::Point::new(10.0, 20.0), iced::Size::new(100.0, 34.0))
    }

    /// Under the pointer clay lifts and grows; pressed, it squashes wider
    /// and lower onto its foot.
    #[test]
    fn clay_lifts_and_squashes_onto_its_foot() {
        let b = button();
        let over = Clay::new(b, 17.0, Color::WHITE).hover(1.0).body();
        assert!(over.y < b.y - depth::LIFT + 1.0 && over.width > b.width);
        let pressed = Clay::new(b, 17.0, Color::WHITE).press(1.0).body();
        assert!(pressed.width > b.width && pressed.height < b.height);
        assert!((pressed.y + pressed.height - (b.y + b.height)).abs() < 1e-3);
    }

    /// Under the pointer clay stands higher and casts a longer shade;
    /// it is hand-made (a wobble, a rolled edge, a dent clear of the
    /// label) and keeps its shape as it lifts and gives; felt raised casts
    /// a shade, felt sunk none.
    #[test]
    fn a_piece_is_made_as_its_material_and_state_say() {
        let b = button();
        let clay = Clay::new(b, 17.0, look::accent());
        let (rest, over) = (clay.piece(), clay.hover(1.0).piece());
        assert!(over.height > rest.height && over.drop > rest.drop && over.blur > rest.blur);
        assert_eq!(rest.kind, Kind::Clay);
        assert!(rest.wobble > 0.0 && rest.roll > 0.0 && rest.dent > 0.0);
        let bead = Rectangle::new(b.position(), iced::Size::new(8.0, 8.0));
        assert_eq!(Clay::new(bead, 4.0, look::accent()).piece().dent, 0.0);
        assert_eq!(clay.piece().seed, clay.hover(1.0).press(0.5).piece().seed);
        let patch = Felt::new(b, 17.0, look::raised()).height(0.75).piece();
        assert!(patch.kind == Kind::Felt && patch.height > 0.0 && patch.shade.a > 0.0);
        let groove = Felt::new(b, 3.0, look::thread()).height(-1.0).piece();
        assert!(groove.height < 0.0 && groove.shade.a == 0.0);
    }

    /// A piece reaches past its body by its shade, its glow and its wobble;
    /// the ground by nothing; nothing of a piece cut away by the viewport
    /// is handed over.
    #[test]
    fn a_piece_reaches_past_its_body_by_its_shade() {
        let p = Clay::new(button(), 17.0, look::accent()).hover(1.0).piece();
        let e = p.extent();
        assert!(e.y + e.height >= p.body.y + p.body.height + p.drop + p.blur);
        assert_eq!(ground(button()).extent(), button());
        let away = Rectangle::new(iced::Point::new(500.0, 500.0), iced::Size::new(10.0, 10.0));
        assert!(primitive(&away, &[p]).is_none());
        let (bounds, _) = primitive(&e, &[p]).expect("the piece");
        assert_eq!(bounds, e);
    }
}
