//! Apple's SHARP on the GPU: a picture as about 1.2 million 3D Gaussians,
//! two layers over a 768 × 768 grid, from one network run.
//!
//! The network as its authors' code runs it (`predict_image`), at its one
//! size: the picture resized to 1536 × 1536 (its aspect not kept) and
//! seen with a focal length it is told. Depth Pro's encoder (`encoder.rs`:
//! two ViT-L/16 over a sliding pyramid of the picture) and its decoder and
//! head give two disparities a pixel; their inverse depths, scaled so the
//! nearest is 1, and the picture are fused into a second decoder of the
//! same encodings (`decoder.rs`), whose heads give each Gaussian's change
//! from an initial one. The initial Gaussians (on the nearer surface of
//! each 2 × 2 of pixels, sized by their depth, coloured by the picture),
//! the activations and the move into the camera's frame are worked out on
//! the CPU (`compose.rs`).
//!
//! The image encoder's ViT is a network of its own on the device (one
//! buffer would not hold both ViTs' weights), run first on the picture's
//! quarter; its tokens go up with the picture into the rest.

mod compose;
mod decoder;
mod encoder;

use jodel_tensors::{Tensors, TorchFile};

use super::net::{Io, Net, SizedNet, UPLOAD_PIECE};
use super::ops::{DepthLimits, Img, Plan, StatsScratch};
use super::prep::Rgb;
use super::{vit, At, Named, Packer, Shapes, Sizing};
use crate::engine::OnDevice;
use crate::Footprint;

use compose::{DELTAS, DISPARITY_RANGE, FARTHEST, HALF, NEAREST_EPS};
use decoder::{Dpt, GaussWork};
use encoder::{C, GRID, TOKENS, VIEWS};

/// The network's input side.
const SIDE: usize = 1536;

/// Where the parts of the network's input lie: the picture normalised to
/// -1..1 (1536 × 1536 × 3), its half and its quarter, the image encoder's
/// tokens of the quarter (24 × 24 × 1024), the disparity factor.
struct Input;

impl Input {
    const X0: usize = 0;
    const X1: usize = SIDE * SIDE * 3;
    const X2: usize = Input::X1 + SIDE * SIDE / 4 * 3;
    const TOKENS: usize = Input::X2 + SIDE * SIDE / 16 * 3;
    const FACTOR: usize = Input::TOKENS + GRID * GRID * C;
    const LEN: usize = Input::FACTOR + 1;
}

/// The input's f32s.
const INPUT: usize = Input::LEN;
/// The quarter's (the image encoder's input).
const QUARTER: usize = SIDE * SIDE / 16 * 3;
/// The output's: the two disparities at 1536 × 1536, then the changes at
/// 768 × 768 ([`DELTAS`] a grid point).
const OUTPUT: usize = SIDE * SIDE * 2 + HALF * HALF * DELTAS;

/// The network's input for `picture` (1536 × 1536 × 3 in 0..1, as
/// `compose::resized` makes it): normalised, halved and quartered; the
/// image encoder's tokens and the disparity factor left at 0
/// ([`complete`]).
fn input(picture: &[f32]) -> Vec<f32> {
    assert_eq!(picture.len(), SIDE * SIDE * 3);
    let mut out = Vec::with_capacity(INPUT);
    out.extend(picture.iter().map(|v| 2.0 * v - 1.0));
    let half = compose::shrunk(&out[..Input::X1], SIDE, 2);
    let quarter = compose::shrunk(&out[..Input::X1], SIDE, 4);
    out.extend(half);
    out.extend(quarter);
    out.resize(INPUT, 0.0);
    out
}

/// The quarter of an input (the image encoder's input).
fn quarter(input: &[f32]) -> &[f32] {
    &input[Input::X2..Input::X2 + QUARTER]
}

/// `input` with the image encoder's `tokens` and the disparity factor (the
/// focal length over the picture's width).
fn complete(input: &mut [f32], tokens: &[f32], factor: f32) {
    input[Input::TOKENS..Input::FACTOR].copy_from_slice(tokens);
    input[Input::FACTOR] = factor;
}

/// What a run ([`GpuSharp::raw`]) gives back: all but
/// [`Reading::Gaussians`] for checking a stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reading {
    /// The image encoder's tokens of the quarter (24 × 24 × 1024, the
    /// class token not kept).
    ImageTokens,
    /// The 35 patches' tokens after the patch encoder's last norm (each
    /// 577 × 1024, the class token first).
    Patches,
    /// The five encodings, finest first (256 at 768², 256 at 384², 512
    /// at 192², 1024 at 96², 1024 at 48²).
    Encodings,
    /// The depth decoder's output (768 × 768 × 256).
    Decoder,
    /// The Gaussian model's input (1536 × 1536 × 5).
    FeatureInput,
    /// The Gaussian model's heads' outputs (768 × 768: the texture's 32,
    /// then the geometry's).
    Features,
    /// The two disparities (1536 × 1536 × 2), then the changes from the
    /// initial Gaussians (768 × 768 × 28: channel × 2 + layer, the
    /// geometry's 3 channels, then the texture's 11).
    Gaussians,
}

/// The plan of everything after the image encoder, giving back what
/// `reading` asks for (not [`Reading::ImageTokens`]: the image encoder's
/// own plan).
fn plan(w: &dyn At, reading: Reading) -> (Plan, Io) {
    assert_ne!(reading, Reading::ImageTokens, "the image encoder's own");
    let mut p = Plan::new();
    let input = p.buffer(INPUT);
    // Three buffers as large as the depth decoder's finest level, and one
    // twice that: the ViT's and every later step's.
    let fine = HALF * HALF * 256;
    let s = [p.buffer(fine), p.buffer(fine), p.buffer(fine)];
    let big = p.buffer(SIDE * SIDE * 128);
    let att = p.buffer(VIEWS * TOKENS * C);
    let vit = vit::Buffers {
        x: s[2],
        xn: s[0],
        qkv: s[1],
        att,
        up: big,
        n: VIEWS * TOKENS,
        c: C,
        views: VIEWS,
    };
    let encodings = p.buffer(encoder::encodings_len());
    let work = encoder::Work {
        vit,
        scratch: [s[0], s[1]],
        encodings,
    };
    encoder::plan(&mut p, w, input, &work);
    let read = |output: usize, count: usize| Io {
        input,
        output,
        count,
    };
    match reading {
        Reading::Patches => return (p, read(vit.x, VIEWS * TOKENS * C)),
        Reading::Encodings => return (p, read(encodings, encoder::encodings_len())),
        _ => {}
    }

    let enc = encoder::encodings(encodings);
    let depth = Dpt::depth().plan(&mut p, w, &enc, s);
    if let Reading::Decoder = reading {
        return (p, read(depth.buf, depth.pixels() * depth.c));
    }

    let output = p.buffer(OUTPUT);
    let disparity = Img::new(output, 1, SIDE, SIDE, 2);
    let spare = *s.iter().find(|&&b| b != depth.buf).expect("a spare buffer");
    decoder::head(&mut p, w, depth, (spare, big), disparity);
    // The largest disparity (the nearest depth) and the disparity factor
    // beside it, then the Gaussian model's input: the picture and the two
    // inverse depths.
    let scratch = StatsScratch {
        parts: p.buffer(1),
        stats: p.buffer(16),
    };
    p.largest(disparity, scratch, 0);
    p.copy(
        [1, 1, 1, 1],
        (input, Input::FACTOR, [0, 0, 0]),
        (scratch.stats, 1, [0, 0, 0]),
        false,
    );
    let features_in = p.buffer(SIDE * SIDE * 5);
    let fi = |off: usize, c: usize| Img {
        off,
        ld: 5,
        ..Img::new(features_in, 1, SIDE, SIDE, c)
    };
    p.copy_img(Img::new(input, 1, SIDE, SIDE, 3), fi(0, 3), false);
    let limits = DepthLimits {
        low: DISPARITY_RANGE.0,
        high: DISPARITY_RANGE.1,
        nearest_eps: NEAREST_EPS,
        farthest: FARTHEST,
    };
    p.inverse_depth(disparity, limits, (scratch.stats, 0), fi(3, 2));
    if let Reading::FeatureInput = reading {
        return (p, read(features_in, SIDE * SIDE * 5));
    }

    // The statistics' results start over: GroupNorm's take the first 16.
    let gauss = GaussWork {
        s,
        big,
        features: p.buffer(HALF * HALF * 64),
        norms: scratch,
    };
    let deltas = Img {
        off: SIDE * SIDE * 2,
        ..Img::new(output, 1, HALF, HALF, DELTAS)
    };
    let model_in = Img::new(features_in, 1, SIDE, SIDE, 5);
    decoder::gaussians(&mut p, w, (&enc, model_in), &gauss, deltas);
    match reading {
        Reading::Features => (p, read(gauss.features, HALF * HALF * 64)),
        _ => (p, read(output, OUTPUT)),
    }
}

/// The image encoder's weights.
fn read_image(t: &dyn Tensors, mut w: Named) -> Result<Named, String> {
    encoder::vit_weights(t, &mut w, encoder::IMAGE)?;
    Ok(w)
}

/// The rest's weights.
fn read_rest(t: &dyn Tensors, mut w: Named) -> Result<Named, String> {
    encoder::read(t, &mut w)?;
    decoder::read(t, &mut w)?;
    Ok(w)
}

/// Gaussians in a picture's camera, as [`GpuSharp::gaussians`] gives them:
/// two layers over a 768 × 768 grid, layer-major, each layer's in rows top
/// to bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct SharpGaussians {
    /// The picture's width the camera is for (pixels).
    pub width: usize,
    /// The picture's height the camera is for (pixels).
    pub height: usize,
    /// The camera's horizontal focal length (pixels of that picture).
    pub fx: f32,
    /// The camera's vertical focal length (pixels; SHARP's pixels are
    /// square, so `fx`).
    pub fy: f32,
    /// The principal point's x (pixels from the left edge: the middle).
    pub cx: f32,
    /// The principal point's y (pixels from the top edge: the middle).
    pub cy: f32,
    /// Centres in the camera's frame (x right, y down, z forward), in
    /// SHARP's units (about metres).
    pub means: Vec<[f32; 3]>,
    /// 0..1.
    pub opacity: Vec<f32>,
    /// Standard deviations along the Gaussian's axes, largest first.
    pub scales: Vec<[f32; 3]>,
    /// Unit quaternions (w, x, y, z), w not negative.
    pub rotations: Vec<[f32; 4]>,
    /// Linear light, 0..1.
    pub colours: Vec<[f32; 3]>,
}

impl SharpGaussians {
    /// Their camera, as the rest of the vision code takes one.
    pub fn camera(&self) -> super::camera::Camera {
        super::camera::Camera {
            fx: self.fx,
            fy: self.fy,
            cx: self.cx,
            cy: self.cy,
        }
    }
}

/// SHARP on the GPU.
pub struct GpuSharp {
    image: (Named, SizedNet<()>),
    rest: (Named, SizedNet<Reading>),
}

impl GpuSharp {
    /// What the model takes on the GPU, from the shapes in its checkpoint
    /// (`sharp_2572gikvuh.pt`, not read): its weights as they are packed
    /// (counted); while it runs, both plans' buffers and read-backs and,
    /// on the run that sets it up, a piece of its weights while they go
    /// up.
    pub fn footprint(checkpoint: &TorchFile) -> Result<Footprint, String> {
        let shapes = Shapes(checkpoint);
        let weights = read_image(&shapes, Named::counting())?.packer.len()
            + read_rest(&shapes, Named::counting())?.packer.len();
        let sizing = Sizing::default();
        let (image, image_io) = encoder::image_plan(&sizing);
        let (rest, rest_io) = plan(&sizing, Reading::Gaussians);
        let planned: usize = image.sizes.iter().sum::<usize>()
            + rest.sizes.iter().sum::<usize>()
            + image_io.count
            + rest_io.count;
        Ok(Footprint {
            resident: (weights * 4) as u64,
            working: ((planned + weights.min(UPLOAD_PIECE)) * 4) as u64,
        })
    }

    /// The model from its checkpoint (`sharp_2572gikvuh.pt`), its weights
    /// on the GPU (planned when it first runs).
    pub fn new(checkpoint: &dyn Tensors) -> Result<GpuSharp, String> {
        let mut image = read_image(checkpoint, Named::default())?;
        let values = image.take_values();
        let net = Net::new("jodel-gpu sharp image encoder", &values, 0)?;
        drop(values);
        let image = (image, SizedNet::new("SHARP's image encoder", net));
        let mut rest = read_rest(checkpoint, Named::default())?;
        let values = rest.take_values();
        let net = Net::new("jodel-gpu sharp", &values, 0)?;
        Ok(GpuSharp {
            image,
            rest: (rest, SizedNet::new("SHARP", net)),
        })
    }

    /// The GPU's name.
    pub fn name(&self) -> String {
        self.rest.1.name()
    }

    /// The bytes its weights take on the GPU, and its working buffers while
    /// it runs (the last plans').
    pub fn gpu_sizes(&self) -> (u64, u64) {
        let (a, b) = (self.image.1.sizes(), self.rest.1.sizes());
        (a.0 + b.0, a.1 + b.1)
    }

    /// Lets the plans' buffers go until it runs again (the weights stay).
    pub fn release(&self) {
        self.image.1.release();
        self.rest.1.release();
    }

    /// A run on `picture` (1536 × 1536 × 3 in 0..1: the picture as SHARP
    /// resizes it) seen with the disparity factor `factor` (the focal
    /// length over the picture's width): the image encoder on its quarter,
    /// then the rest, giving back what `reading` asks for.
    pub fn raw(&self, picture: &[f32], factor: f32, reading: Reading) -> Result<Vec<f32>, String> {
        if picture.len() != SIDE * SIDE * 3 {
            return Err(format!(
                "a picture of {} values, not {SIDE} × {SIDE} × 3",
                picture.len()
            ));
        }
        if !(factor.is_finite() && factor > 0.0) {
            return Err(format!("a disparity factor of {factor}"));
        }
        let mut input = input(picture);
        let planned = |_: &mut Packer| encoder::image_plan(&self.image.0);
        let mut tokens = self.image.1.run((), planned, quarter(&input))?;
        tokens.drain(..C);
        if let Reading::ImageTokens = reading {
            return Ok(tokens);
        }
        complete(&mut input, &tokens, factor);
        let planned = |_: &mut Packer| plan(&self.rest.0, reading);
        self.rest.1.run(reading, planned, &input)
    }

    /// The Gaussians of `image` (any size; resized as SHARP does), seen
    /// with a horizontal field of view of `fov_degrees`.
    pub fn gaussians(&self, image: &Rgb, fov_degrees: f32) -> Result<SharpGaussians, String> {
        if image.width == 0 || image.height == 0 {
            return Err(format!("a picture of {} × {}", image.width, image.height));
        }
        let width = image.width as f64;
        let focal = 0.5 * width / (f64::from(fov_degrees).to_radians() / 2.0).tan();
        let factor = (focal / width) as f32;
        if !(fov_degrees > 0.0 && fov_degrees < 180.0 && factor.is_finite() && factor > 0.0) {
            return Err(format!("a field of view of {fov_degrees}°"));
        }
        let picture = compose::resized(image);
        let raw = self.raw(&picture, factor, Reading::Gaussians)?;
        let (disparity, deltas) = raw.split_at(SIDE * SIDE * 2);
        let initial = compose::initial(&picture, disparity, factor);
        let ndc = compose::ndc(&initial, deltas);
        Ok(compose::unproject(ndc, (image.width, image.height), focal))
    }
}

impl OnDevice for GpuSharp {
    fn lost(&self) -> bool {
        self.image.1.lost() || self.rest.1.lost()
    }
}

/// For checking the port against its authors' code stage by stage (the
/// research fixture's test), not for use: the CPU stages around the
/// network.
#[doc(hidden)]
pub mod check {
    pub use super::compose::{
        covariance, initial, ndc, resized, Initial, Ndc, COUNT, DELTAS, HALF,
    };

    /// The network's input side.
    pub const SIDE: usize = super::SIDE;

    /// The network's input for `picture` ([`resized`]): normalised (its
    /// first 1536 × 1536 × 3), then halved and quartered.
    pub fn input(picture: &[f32]) -> Vec<f32> {
        super::input(picture)
    }

    /// The quarter of an [`input`] (the image encoder's input).
    pub fn quarter(input: &[f32]) -> &[f32] {
        super::quarter(input)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    const READINGS: [Reading; 6] = [
        Reading::Patches,
        Reading::Encodings,
        Reading::Decoder,
        Reading::FeatureInput,
        Reading::Features,
        Reading::Gaussians,
    ];

    #[test]
    fn the_plans_fit_the_gpus_numbers() {
        let mut plans = vec![encoder::image_plan(&Sizing::default())];
        plans.extend(READINGS.map(|r| plan(&Sizing::default(), r)));
        for (p, io) in plans {
            assert!(p.sizes.iter().all(|&s| s * 4 < 1 << 31), "{:?}", p.sizes);
            assert!(p
                .ops
                .iter()
                .all(|op| op.params.iter().all(|&v| v < 1 << 32)));
            assert!(io.count <= p.sizes[io.output]);
        }
    }

    #[test]
    fn the_plans_ask_only_for_what_is_read() {
        let image = read_image(&crate::vision::tests::Ones, Named::counting()).unwrap();
        let rest = read_rest(&crate::vision::tests::Ones, Named::counting()).unwrap();
        let sizing = Sizing::default();
        encoder::image_plan(&sizing);
        let asked = sizing.asked();
        let missing: Vec<&String> = asked.iter().filter(|n| !image.has(n)).collect();
        assert!(missing.is_empty(), "{missing:?}");
        let sizing = Sizing::default();
        for r in READINGS {
            plan(&sizing, r);
        }
        let asked = sizing.asked();
        assert!(asked.len() > 400, "{}", asked.len());
        let missing: Vec<&String> = asked.iter().filter(|n| !rest.has(n)).collect();
        assert!(missing.is_empty(), "{missing:?}");
    }

    #[test]
    fn the_input_is_normalised_and_shrunk() {
        let picture = vec![0.75f32; SIDE * SIDE * 3];
        let x = input(&picture);
        assert_eq!(x.len(), INPUT);
        assert_eq!(x[0], 0.5);
        assert_eq!(quarter(&x).len(), QUARTER);
        assert!(quarter(&x).iter().all(|&v| v == 0.5));
        assert_eq!(x[INPUT - 1], 0.0);
    }
}
