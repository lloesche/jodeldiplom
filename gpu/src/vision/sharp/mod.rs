//! Apple's SHARP on the GPU: a picture as about 1.2 million 3D Gaussians,
//! two layers over a 768 × 768 grid, from one network run.
//!
//! The network as its authors' code runs it (`predict_image`), at its one
//! size: the picture resized to 1536 × 1536 (its aspect not kept) and
//! seen with a focal length it is told. Depth Pro (`depth_pro`: its
//! encoder of two ViT-L/16 over a sliding pyramid of the picture, its
//! decoder and head) gives two disparities a pixel; their inverse depths,
//! scaled so the nearest is 1, and the picture are fused into a second
//! decoder of the same encodings (`decoder.rs`), whose heads give each
//! Gaussian's change from an initial one. The initial Gaussians (on the
//! nearer surface of each 2 × 2 of pixels, sized by their depth, coloured
//! by the picture), the activations and the move into the camera's frame
//! are worked out on the CPU (`compose.rs`).
//!
//! Depth Pro's image encoder is a network of its own on the device, run
//! first on the picture's quarter; its tokens go up with the picture into
//! the rest.

mod compose;
mod decoder;

use jodel_tensors::{Tensors, TorchFile};

use super::depth_pro::{self, encoder, DepthPro, Stage, SIDE};
use super::gaussians::CameraGaussians;
use super::net::{counting, packing, Io, Net, SizedNet, UPLOAD_PIECE};
use super::ops::{Img, Plan, StatsScratch};
use super::prep::Rgb;
use super::{At, Named, Packer, Shapes, Sizing};
use crate::engine::OnDevice;
use crate::Footprint;
use crate::Precision;

use compose::{DELTAS, DEPTH_LIMITS, HALF};
use decoder::GaussWork;
use encoder::C;

/// Depth Pro as SHARP's checkpoint keeps it: two disparities a pixel.
const DEPTH_PRO: DepthPro = DepthPro::new("monodepth_model.monodepth_predictor.", 2);

/// Where the disparity factor lies in the network's input, after Depth
/// Pro's ([`depth_pro::Input`]).
const FACTOR: usize = depth_pro::Input::LEN;
/// The input's f32s.
const INPUT: usize = FACTOR + 1;
/// The output's: the two disparities at 1536 × 1536, then the changes at
/// 768 × 768 ([`DELTAS`] a grid point).
const OUTPUT: usize = SIDE * SIDE * 2 + HALF * HALF * DELTAS;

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
    let work = depth_pro::Work::new(&mut p, 1);
    let output = p.buffer(OUTPUT);
    let disparity = Img::new(output, 1, SIDE, SIDE, 2);
    let last = match reading {
        Reading::Patches => Stage::Patches,
        Reading::Encodings => Stage::Encodings,
        Reading::Decoder => Stage::Decoder,
        _ => Stage::InverseDepth,
    };
    let at = (input, &work);
    let (made, count) = depth_pro::plan(&mut p, w, DEPTH_PRO, at, last, disparity);
    let read = |output: usize, count: usize| Io {
        input,
        output,
        count,
    };
    if last != Stage::InverseDepth {
        return (p, read(made, count));
    }
    let (s, big) = (work.s, work.big);
    let enc = encoder::encodings(work.encodings);
    // The largest disparity (the nearest depth) and the disparity factor
    // beside it, then the Gaussian model's input: the picture and the two
    // inverse depths.
    let parts = p.buffer(1);
    let nearest = StatsScratch {
        parts,
        stats: p.buffer(2),
    };
    p.largest(disparity, nearest, 0);
    p.copy(
        [1, 1, 1, 1],
        (input, FACTOR, [0, 0, 0]),
        (nearest.stats, 1, [0, 0, 0]),
        false,
    );
    let features_in = p.buffer(SIDE * SIDE * 5);
    let fi = |off: usize, c: usize| Img {
        off,
        ld: 5,
        ..Img::new(features_in, 1, SIDE, SIDE, c)
    };
    p.copy_img(Img::new(input, 1, SIDE, SIDE, 3), fi(0, 3), false);
    p.inverse_depth(disparity, DEPTH_LIMITS, (nearest.stats, 0), fi(3, 2));
    if reading == Reading::FeatureInput {
        return (p, read(features_in, SIDE * SIDE * 5));
    }

    // GroupNorm's statistics: their buffer grown to what the groups take.
    let gauss = GaussWork {
        s,
        big,
        features: p.buffer(HALF * HALF * 64),
        norms: StatsScratch {
            parts,
            stats: p.buffer(1),
        },
    };
    let deltas = Img {
        off: SIDE * SIDE * 2,
        ..Img::new(output, 1, HALF, HALF, DELTAS)
    };
    let model_in = Img::new(features_in, 1, SIDE, SIDE, 5);
    decoder::gaussians(&mut p, w, (&enc, model_in), &gauss, deltas);
    if reading == Reading::Features {
        return (p, read(gauss.features, HALF * HALF * 64));
    }
    (p, read(output, OUTPUT))
}

/// The image encoder's weights.
fn read_image(t: &dyn Tensors, mut w: Named) -> Result<Named, String> {
    encoder::read_image(t, &mut w, DEPTH_PRO)?;
    Ok(w)
}

/// The rest's weights.
fn read_rest(t: &dyn Tensors, mut w: Named) -> Result<Named, String> {
    encoder::read(t, &mut w, DEPTH_PRO)?;
    depth_pro::decoder::read(t, &mut w, DEPTH_PRO)?;
    decoder::read(t, &mut w)?;
    Ok(w)
}

/// SHARP on the GPU.
pub struct GpuSharp {
    image: (Named, SizedNet<()>),
    rest: (Named, SizedNet<Reading>),
}

impl GpuSharp {
    /// What the model takes on the GPU at `precision`, from the shapes in
    /// its checkpoint (`sharp_2572gikvuh.pt`, not read): its weights as
    /// they are packed (counted); while it runs, both plans' buffers and
    /// read-backs and, on the run that sets it up, a piece of its weights
    /// while they go up.
    pub fn footprint(checkpoint: &TorchFile, precision: Precision) -> Result<Footprint, String> {
        let shapes = Shapes(checkpoint);
        let weights = read_image(&shapes, counting(precision))?.packer.len()
            + read_rest(&shapes, counting(precision))?.packer.len();
        let sizing = Sizing::default();
        let (image, image_io) = encoder::image_plan(&sizing, DEPTH_PRO);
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
    /// on the GPU (planned when it first runs), its matrix multiplies on
    /// tensor cores where `precision` is fast and the GPU has them.
    pub fn new(checkpoint: &dyn Tensors, precision: Precision) -> Result<GpuSharp, String> {
        let mut image = read_image(checkpoint, packing(precision))?;
        let values = image.take_values();
        let net = Net::new(
            "jodel-gpu sharp image encoder",
            (&values, image.packer.halves()),
            0,
            precision,
        )?;
        drop(values);
        let image = (image, SizedNet::new("SHARP's image encoder", net));
        let mut rest = read_rest(checkpoint, packing(precision))?;
        let values = rest.take_values();
        let net = Net::new(
            "jodel-gpu sharp",
            (&values, rest.packer.halves()),
            0,
            precision,
        )?;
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
        let mut input = depth_pro::input(picture, INPUT - FACTOR);
        let planned = |_: &mut Packer| encoder::image_plan(&self.image.0, DEPTH_PRO);
        let mut tokens = self.image.1.run((), planned, depth_pro::quarter(&input))?;
        tokens.drain(..C);
        if let Reading::ImageTokens = reading {
            return Ok(tokens);
        }
        depth_pro::complete(&mut input, &tokens);
        input[FACTOR] = factor;
        let planned = |_: &mut Packer| plan(&self.rest.0, reading);
        self.rest.1.run(reading, planned, &input)
    }

    /// The Gaussians of `image` (any size; resized as SHARP does), seen
    /// with a horizontal field of view of `fov_degrees`.
    pub fn gaussians(&self, image: &Rgb, fov_degrees: f32) -> Result<CameraGaussians, String> {
        if image.width == 0 || image.height == 0 {
            return Err(format!("a picture of {} × {}", image.width, image.height));
        }
        if !(fov_degrees > 0.0 && fov_degrees < 180.0) {
            return Err(format!("a field of view of {fov_degrees}°"));
        }
        let width = image.width as f64;
        let focal = 0.5 * width / (f64::from(fov_degrees).to_radians() / 2.0).tan();
        // The factor's own check (finite, positive) is the run's.
        let factor = (focal / width) as f32;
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

/// The CPU stages around the network, open for checking the port against
/// its authors' code stage by stage (the research fixture's test), not for
/// use.
#[doc(hidden)]
pub mod stages {
    use super::{FACTOR, INPUT};

    pub use super::super::depth_pro::{quarter, SIDE};
    pub use super::compose::{initial, ndc, resized, Initial, Ndc, COUNT, DELTAS, HALF};

    /// The network's input for `picture` (1536 × 1536 × 3 in 0..1, as
    /// [`resized`] makes it): Depth Pro's, the disparity factor after it
    /// left at 0.
    pub fn input(picture: &[f32]) -> Vec<f32> {
        super::depth_pro::input(picture, INPUT - FACTOR)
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
        let mut plans = vec![encoder::image_plan(&Sizing::default(), DEPTH_PRO)];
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
        encoder::image_plan(&sizing, DEPTH_PRO);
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
}
