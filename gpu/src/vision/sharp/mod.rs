//! Apple's SHARP on the GPU: a picture as about 1.2 million 3D Gaussians,
//! two layers over a 768 × 768 grid, from one network run.
//!
//! The network as its authors' code runs it (`predict_image`), at its one
//! size: the picture resized to 1536 × 1536 (its aspect not kept) and
//! seen with a focal length it is told. Depth Pro's encoder ([`encoder`]:
//! two ViT-L/16 over a sliding pyramid of the picture) and its decoder and
//! head give two disparities a pixel; their inverse depths, scaled so the
//! nearest is 1, and the picture are fused into a second decoder of the
//! same encodings ([`decoder`]), whose heads give each Gaussian's change
//! from an initial one. The initial Gaussians (on the nearer surface of
//! each 2 × 2 of pixels, sized by their depth, coloured by the picture),
//! the activations and the move into the camera's frame are worked out on
//! the CPU ([`compose`]).
//!
//! The image encoder's ViT is a network of its own on the device (one
//! buffer would not hold both ViTs' weights), run first on the picture's
//! quarter; its tokens go up with the picture into the rest.

pub mod compose;
mod decoder;
mod encoder;

use jodel_tensors::{Tensors, TorchFile};

use super::net::{Io, Net, SizedNet, UPLOAD_PIECE};
use super::ops::{Img, Plan};
use super::prep::Rgb;
use super::{vit, At, Named, Shapes, Sizing};
use crate::engine::OnDevice;
use crate::Footprint;

use compose::{DELTAS, HALF};
use decoder::{Dpt, GaussWork};
use encoder::{C, GRID, TOKENS, VIEWS};

/// The network's input side.
pub const SIDE: usize = 1536;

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
pub const INPUT: usize = Input::LEN;
/// The quarter's (the image encoder's input).
pub const QUARTER: usize = SIDE * SIDE / 16 * 3;
/// The image encoder's tokens (the class token's not kept).
pub const IMAGE_TOKENS: usize = GRID * GRID * C;
/// The output's: the two disparities at 1536 × 1536, then the changes at
/// 768 × 768 ([`DELTAS`] a grid point).
pub const OUTPUT: usize = SIDE * SIDE * 2 + HALF * HALF * DELTAS;

/// The network's input for `picture` (1536 × 1536 × 3 in 0..1,
/// [`compose::resized`]): normalised, halved and quartered; the image
/// encoder's tokens and the disparity factor left at 0 ([`complete`]).
pub fn input(picture: &[f32]) -> Vec<f32> {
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
pub fn quarter(input: &[f32]) -> &[f32] {
    &input[Input::X2..Input::TOKENS]
}

/// `input` with the image encoder's `tokens` ([`GpuSharp::image_tokens`])
/// and the disparity factor (the focal length over the picture's width).
pub fn complete(input: &mut [f32], tokens: &[f32], factor: f32) {
    input[Input::TOKENS..Input::FACTOR].copy_from_slice(tokens);
    input[Input::FACTOR] = factor;
}

/// What a run gives back (all but [`Reading::Gaussians`] for checking).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reading {
    /// The 35 patches' tokens after the patch encoder's last norm.
    Patches,
    /// The five encodings, finest first.
    Encodings,
    /// The depth decoder's output (768 × 768 × 256).
    Decoder,
    /// The Gaussian model's input (1536 × 1536 × 5).
    FeatureInput,
    /// The Gaussian model's heads' outputs (768 × 768: the texture's 32,
    /// then the geometry's).
    Features,
    /// The disparities and the changes ([`OUTPUT`]).
    Gaussians,
}

/// The plan of everything after the image encoder, giving back what
/// `reading` asks for.
fn plan(w: &dyn At, reading: Reading) -> (Plan, Io) {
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
    let early = |output: usize, count: usize| Io {
        input,
        output,
        count,
    };
    match reading {
        Reading::Patches => return (p, early(vit.x, VIEWS * TOKENS * C)),
        Reading::Encodings => return (p, early(encodings, encoder::encodings_len())),
        _ => {}
    }
    let enc = encoder::encodings(encodings);
    let depth = Dpt::depth().plan(&mut p, w, &enc, s);
    if reading == Reading::Decoder {
        return (p, early(depth.buf, depth.pixels() * depth.c));
    }
    let output = p.buffer(OUTPUT);
    let disparity = Img::new(output, 1, SIDE, SIDE, 2);
    let spare = *s.iter().find(|&&b| b != depth.buf).expect("a spare buffer");
    decoder::head(&mut p, w, depth, (spare, big), disparity);

    // The largest disparity (the nearest depth) and the disparity factor
    // beside it, then the Gaussian model's input: the picture and the two
    // inverse depths.
    let nearest = p.buffer(2);
    let parts = p.buffer(1);
    p.largest(disparity, parts, (nearest, 0));
    p.copy(
        [1, 1, 1, 1],
        (input, Input::FACTOR, [0, 0, 0]),
        (nearest, 1, [0, 0, 0]),
        false,
    );
    let features_in = p.buffer(SIDE * SIDE * 5);
    let fi = |off: usize, c: usize| Img {
        off,
        ld: 5,
        ..Img::new(features_in, 1, SIDE, SIDE, c)
    };
    p.copy_img(Img::new(input, 1, SIDE, SIDE, 3), fi(0, 3), false);
    p.inverse_depth(disparity, (nearest, 0), fi(3, 2));
    if reading == Reading::FeatureInput {
        return (p, early(features_in, SIDE * SIDE * 5));
    }
    let gauss = GaussWork {
        s,
        big,
        features: p.buffer(HALF * HALF * 64),
        norms: (parts, p.buffer(16)),
    };
    let deltas = Img {
        off: SIDE * SIDE * 2,
        ..Img::new(output, 1, HALF, HALF, DELTAS)
    };
    let model_in = Img::new(features_in, 1, SIDE, SIDE, 5);
    decoder::gaussians(&mut p, w, (&enc, model_in), &gauss, deltas);
    if reading == Reading::Features {
        return (p, early(gauss.features, HALF * HALF * 64));
    }
    (p, early(output, OUTPUT))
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
    /// The picture's size the camera below is for.
    pub width: usize,
    pub height: usize,
    /// The camera: focal lengths and principal point, pixels of that
    /// picture.
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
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
        let image = (image, SizedNet::new("splat model's image encoder", net));
        let mut rest = read_rest(checkpoint, Named::default())?;
        let values = rest.take_values();
        let net = Net::new("jodel-gpu sharp", &values, 0)?;
        Ok(GpuSharp {
            image,
            rest: (rest, SizedNet::new("splat model", net)),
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

    /// The image encoder's tokens ([`IMAGE_TOKENS`]: 24 × 24 of 1024) of
    /// the quarter ([`quarter`]).
    pub fn image_tokens(&self, quarter: &[f32]) -> Result<Vec<f32>, String> {
        if quarter.len() != QUARTER {
            return Err(format!(
                "a quarter of {} values, not {QUARTER}",
                quarter.len()
            ));
        }
        let planned = |_: &mut super::Packer| encoder::image_plan(&self.image.0);
        let mut tokens = self.image.1.run((), planned, quarter)?;
        tokens.drain(..C);
        Ok(tokens)
    }

    /// A run on `input` ([`input`], [`complete`]d), giving back what
    /// `reading` asks for.
    pub fn raw(&self, input: &[f32], reading: Reading) -> Result<Vec<f32>, String> {
        if input.len() != INPUT {
            return Err(format!("an input of {} values, not {INPUT}", input.len()));
        }
        let planned = |_: &mut super::Packer| plan(&self.rest.0, reading);
        self.rest.1.run(reading, planned, input)
    }

    /// The Gaussians of `image` (any size; resized as SHARP does), seen
    /// with a horizontal field of view of `fov_degrees`.
    pub fn gaussians(&self, image: &Rgb, fov_degrees: f32) -> Result<SharpGaussians, String> {
        if image.width == 0 || image.height == 0 {
            return Err(format!("a picture of {} × {}", image.width, image.height));
        }
        if !(fov_degrees > 0.0 && fov_degrees < 180.0) {
            return Err(format!("a field of view of {fov_degrees}°"));
        }
        let width = image.width as f64;
        let focal = 0.5 * width / (f64::from(fov_degrees).to_radians() / 2.0).tan();
        let factor = (focal / width) as f32;
        let picture = compose::resized(image);
        let mut input = input(&picture);
        let tokens = self.image_tokens(quarter(&input))?;
        complete(&mut input, &tokens, factor);
        let raw = self.raw(&input, Reading::Gaussians)?;
        let (disparity, deltas) = raw.split_at(SIDE * SIDE * 2);
        let initial = compose::initial(&picture, disparity, factor);
        let ndc = compose::ndc(&initial, deltas);
        Ok(compose::unproject(&ndc, (image.width, image.height), focal))
    }
}

impl OnDevice for GpuSharp {
    fn lost(&self) -> bool {
        self.image.1.lost() || self.rest.1.lost()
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
