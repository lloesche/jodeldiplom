//! InfiniSplat (v1, its RGB checkpoint) on the GPU: a picture as about
//! 1.5 million 3D Gaussians placed on the surface its depth makes, from
//! three network runs.
//!
//! As its authors' code runs it (`infer_single_image`): the picture
//! resized to 1536 × 1152 (its aspect not kept, the camera scaled with
//! it), Depth Pro's metric depth of it (`depth_pro`, its own focal length
//! given: the image encoder a network of its own, then the rest), points
//! picked on that surface (`surface.rs`: deterministic, on the CPU), and
//! at each point a Gaussian's 14 changes from an initial one, from DINOv3
//! and a small encoder of the picture sampled there (`features.rs`, the
//! third network). The initial Gaussians, the changes' activations, the
//! move into the camera's frame and the floaters dropped after are worked
//! out on the CPU (`compose.rs`, `floaters.rs`).
//!
//! Each network's plan is let go once it has run: their weights stay (in
//! f32: 3.8 GB; their matrices in f16 on tensor cores: 1.9 GB), one plan's
//! buffers at a time beside them.

mod compose;
mod features;
mod floaters;
mod surface;

use jodel_tensors::{Tensors, TorchFile};

use super::depth_pro::{self, encoder, DepthPro, Stage, SIDE};
use super::gaussians::CameraGaussians;
use super::net::{counting, packing, Io, Net, SizedNet, UPLOAD_PIECE};
use super::ops::{Img, Plan};
use super::prep::Rgb;
use super::{At, Named, Packer, Shapes, Sizing};
use crate::engine::OnDevice;
use crate::Footprint;
use crate::Precision;

pub use features::Reading as FeatureReading;

/// The picture's size as the networks see it.
pub const WIDTH: usize = 1536;
pub const HEIGHT: usize = 1152;
/// The points (Gaussians) asked of the sampler.
pub const POINTS: usize = 1_500_000;

/// Depth Pro as InfiniSplat's checkpoint keeps it: one inverse depth a
/// pixel.
const DEPTH_PRO: DepthPro = DepthPro::new("encoder.depth_predictor.model.", 1);

/// What a run of Depth Pro ([`GpuInfiniSplat::depth_raw`]) gives back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthReading {
    /// The image encoder's tokens of the quarter (24 × 24 × 1024, the
    /// class token not kept).
    ImageTokens,
    /// The 35 patches' tokens after the patch encoder's last norm.
    Patches,
    /// The five encodings, finest first.
    Encodings,
    /// The decoder's output (768 × 768 × 256).
    Decoder,
    /// The canonical inverse depth (1536 × 1536).
    InverseDepth,
}

impl DepthReading {
    /// How far the rest's plan goes for it (none: the image encoder's own).
    fn stage(self) -> Option<Stage> {
        match self {
            DepthReading::ImageTokens => None,
            DepthReading::Patches => Some(Stage::Patches),
            DepthReading::Encodings => Some(Stage::Encodings),
            DepthReading::Decoder => Some(Stage::Decoder),
            DepthReading::InverseDepth => Some(Stage::InverseDepth),
        }
    }
}

/// The bands Depth Pro's head is made in: its doubled map (1536 × 1536 ×
/// 128, 1.2 GB) made a quarter at a time (in a buffer the ViT's MLP needs
/// anyway), so the depth's plan is no larger
/// than it must be beside the three networks' weights on an 8 GB card.
const HEAD_BANDS: usize = 4;

/// Depth Pro's plan after the image encoder, through `last`.
fn depth_plan(w: &dyn At, last: Stage) -> (Plan, Io) {
    let mut p = Plan::new();
    let input = p.buffer(depth_pro::Input::LEN);
    let work = depth_pro::Work::new(&mut p, HEAD_BANDS);
    let output = p.buffer(SIDE * SIDE);
    let out = Img::new(output, 1, SIDE, SIDE, 1);
    let (made, count) = depth_pro::plan(&mut p, w, DEPTH_PRO, (input, &work), last, out);
    let io = Io {
        input,
        output: made,
        count,
    };
    (p, io)
}

/// The image encoder's weights.
fn read_image(t: &dyn Tensors, mut w: Named) -> Result<Named, String> {
    encoder::read_image(t, &mut w, DEPTH_PRO)?;
    Ok(w)
}

/// Depth Pro's other weights.
fn read_depth(t: &dyn Tensors, mut w: Named) -> Result<Named, String> {
    encoder::read(t, &mut w, DEPTH_PRO)?;
    depth_pro::decoder::read(t, &mut w, DEPTH_PRO)?;
    Ok(w)
}

/// The features' and the head's weights.
fn read_features(t: &dyn Tensors, mut w: Named) -> Result<Named, String> {
    features::read(t, &mut w)?;
    Ok(w)
}

/// One of the three networks: its weights by name and its part on the
/// device, planned for its `K`.
struct Part<K> {
    named: Named,
    net: SizedNet<K>,
}

impl<K: Copy + PartialEq> Part<K> {
    fn new(
        t: &dyn Tensors,
        read: fn(&dyn Tensors, Named) -> Result<Named, String>,
        (label, what): (&'static str, &'static str),
        precision: Precision,
    ) -> Result<Part<K>, String> {
        let mut named = read(t, packing(precision))?;
        let values = named.take_values();
        let net = Net::new(label, (&values, named.packer.halves()), 0, precision)?;
        Ok(Part {
            named,
            net: SizedNet::new(what, net),
        })
    }
}

/// InfiniSplat on the GPU.
pub struct GpuInfiniSplat {
    image: Part<()>,
    depth: Part<Stage>,
    features: Part<(FeatureReading, usize)>,
}

impl GpuInfiniSplat {
    /// What the model takes on the GPU at `precision`, from the shapes in
    /// its checkpoint (`infinisplat_rgb.ckpt`, not read): its weights as
    /// they are packed (counted); while it runs, the largest plan's buffers
    /// and read-back (one at a time) and, on the run that sets it up, a
    /// piece of its weights while they go up.
    pub fn footprint(checkpoint: &TorchFile, precision: Precision) -> Result<Footprint, String> {
        let shapes = Shapes(checkpoint);
        let weights = [read_image, read_depth, read_features]
            .iter()
            .map(|read| read(&shapes, counting(precision)).map(|w| w.packer.len()))
            .sum::<Result<usize, String>>()?;
        let sizing = Sizing::default();
        let planned = |(plan, io): (Plan, Io)| plan.sizes.iter().sum::<usize>() + io.count;
        let working = [
            planned(encoder::image_plan(&sizing, DEPTH_PRO)),
            planned(depth_plan(&sizing, Stage::InverseDepth)),
            planned(features::plan(&sizing, FeatureReading::Deltas, POINTS)),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        Ok(Footprint {
            resident: (weights * 4) as u64,
            working: ((working + weights.min(UPLOAD_PIECE)) * 4) as u64,
        })
    }

    /// The model from its checkpoint (`infinisplat_rgb.ckpt`), its weights
    /// on the GPU (planned when it first runs), its matrix multiplies on
    /// tensor cores where `precision` is fast and the GPU has them.
    pub fn new(checkpoint: &dyn Tensors, precision: Precision) -> Result<GpuInfiniSplat, String> {
        Ok(GpuInfiniSplat {
            image: Part::new(
                checkpoint,
                read_image,
                (
                    "jodel-gpu infinisplat image encoder",
                    "InfiniSplat's image encoder",
                ),
                precision,
            )?,
            depth: Part::new(
                checkpoint,
                read_depth,
                ("jodel-gpu infinisplat depth", "InfiniSplat's Depth Pro"),
                precision,
            )?,
            features: Part::new(
                checkpoint,
                read_features,
                ("jodel-gpu infinisplat features", "InfiniSplat's features"),
                precision,
            )?,
        })
    }

    /// The GPU's name.
    pub fn name(&self) -> String {
        self.features.net.name()
    }

    /// The bytes its weights take on the GPU, and its working buffers (the
    /// largest last plan's: one is held at a time).
    pub fn gpu_sizes(&self) -> (u64, u64) {
        let sizes = [
            self.image.net.sizes(),
            self.depth.net.sizes(),
            self.features.net.sizes(),
        ];
        (
            sizes.iter().map(|s| s.0).sum(),
            sizes.iter().map(|s| s.1).max().unwrap_or(0),
        )
    }

    /// Lets the plans' buffers go until it runs again (the weights stay).
    pub fn release(&self) {
        self.image.net.release();
        self.depth.net.release();
        self.features.net.release();
    }

    /// Depth Pro on `picture` (1536 × 1536 × 3 in 0..1: the picture as
    /// Depth Pro resizes it): the image encoder on its quarter, then the
    /// rest, giving back what `reading` asks for; each plan let go after
    /// it has run.
    pub fn depth_raw(&self, picture: &[f32], reading: DepthReading) -> Result<Vec<f32>, String> {
        if picture.len() != SIDE * SIDE * 3 {
            return Err(format!(
                "a picture of {} values, not {SIDE} × {SIDE} × 3",
                picture.len()
            ));
        }
        let mut input = depth_pro::input(picture, 0);
        let planned = |_: &mut Packer| encoder::image_plan(&self.image.named, DEPTH_PRO);
        let tokens = self.image.net.run((), planned, depth_pro::quarter(&input));
        self.image.net.release();
        let mut tokens = tokens?;
        tokens.drain(..encoder::C);
        let Some(last) = reading.stage() else {
            return Ok(tokens);
        };
        depth_pro::complete(&mut input, &tokens);
        let planned = |_: &mut Packer| depth_plan(&self.depth.named, last);
        let out = self.depth.net.run(last, planned, &input);
        self.depth.net.release();
        out
    }

    /// The features' network on `picture` (`WIDTH × HEIGHT × 3` in 0..1)
    /// at the points `yx` (in -1..1), giving back what `reading` asks for;
    /// its plan let go after it has run.
    pub fn features_raw(
        &self,
        picture: &[f32],
        yx: &[[f32; 2]],
        reading: FeatureReading,
    ) -> Result<Vec<f32>, String> {
        if picture.len() != WIDTH * HEIGHT * 3 || yx.is_empty() {
            return Err(format!(
                "a picture of {} values and {} points",
                picture.len(),
                yx.len()
            ));
        }
        let mut input = Vec::with_capacity(features::input_len(yx.len()));
        input.extend(picture.as_chunks::<3>().0.iter().flat_map(|px| {
            let normed =
                |c: usize| (px[c] - features::IMAGENET_MEAN[c]) / features::IMAGENET_STD[c];
            [normed(0), normed(1), normed(2)]
        }));
        input.extend(picture.iter().map(|v| 2.0 * v - 1.0));
        // The head samples inside the picture's edge, as its authors' does.
        let held = 1.0 - 1e-6;
        input.extend(yx.iter().flat_map(|p| p.map(|v| v.clamp(-held, held))));
        let n = yx.len();
        let planned = |_: &mut Packer| features::plan(&self.features.named, reading, n);
        let out = self.features.net.run((reading, n), planned, &input);
        self.features.net.release();
        out
    }

    /// The Gaussians of `image` (any size; resized as InfiniSplat does),
    /// seen with a horizontal field of view of `fov_degrees`, the floaters
    /// dropped.
    pub fn gaussians(&self, image: &Rgb, fov_degrees: f32) -> Result<CameraGaussians, String> {
        if image.width == 0 || image.height == 0 {
            return Err(format!("a picture of {} × {}", image.width, image.height));
        }
        if !(fov_degrees > 0.0 && fov_degrees < 180.0) {
            return Err(format!("a field of view of {fov_degrees}°"));
        }
        let size = (image.width, image.height);
        let (seen, k) = compose::cameras(size, fov_degrees);
        if ![k.fx, k.fy].iter().all(|f| f.is_finite() && *f > 0.0) {
            return Err(format!("a focal length of {} × {}", k.fx, k.fy));
        }
        let picture = compose::resized(image);
        let canonical = self.depth_raw(
            &compose::depth_picture(&picture),
            DepthReading::InverseDepth,
        )?;
        let depth = compose::depth(&canonical, k.fx);
        let points = surface::sample(&depth, &picture, (WIDTH, HEIGHT), k, POINTS)?;
        let depths = surface::sampled(&depth, (WIDTH, HEIGHT, 1), &points.yx);
        let rgb = surface::sampled(&picture, (WIDTH, HEIGHT, 3), &points.yx);
        let deltas = self.features_raw(&picture, &points.yx, FeatureReading::Deltas)?;
        let ndc = compose::ndc(&points, (&depths, &rgb), &deltas, k);
        let all = compose::unproject(ndc, k, (size, seen));
        Ok(stages::without_floaters(all))
    }
}

impl OnDevice for GpuInfiniSplat {
    fn lost(&self) -> bool {
        self.image.net.lost() || self.depth.net.lost() || self.features.net.lost()
    }
}

/// The CPU stages around the networks, open for checking the port against
/// its authors' code stage by stage (the research fixture's test), not for
/// use.
#[doc(hidden)]
pub mod stages {
    pub use super::compose::{cameras, depth, depth_picture, ndc, resized, unproject, Ndc};
    pub use super::features::DELTAS;
    pub use super::floaters::kept;
    pub use super::surface::{sample, sampled, Intrinsics, Kind, Points};
    use super::CameraGaussians;

    /// `g` without the floaters ([`kept`]), in their order.
    pub fn without_floaters(g: CameraGaussians) -> CameraGaussians {
        fn pick<T>(v: Vec<T>, keep: &[bool]) -> Vec<T> {
            v.into_iter()
                .zip(keep)
                .filter(|(_, &k)| k)
                .map(|(x, _)| x)
                .collect()
        }
        let keep = kept(&g.means);
        CameraGaussians {
            means: pick(g.means, &keep),
            opacity: pick(g.opacity, &keep),
            scales: pick(g.scales, &keep),
            rotations: pick(g.rotations, &keep),
            colours: pick(g.colours, &keep),
            ..g
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEPTH_STAGES: [Stage; 4] = [
        Stage::Patches,
        Stage::Encodings,
        Stage::Decoder,
        Stage::InverseDepth,
    ];
    const FEATURE_READINGS: [FeatureReading; 3] = [
        FeatureReading::DinoTokens,
        FeatureReading::Basic,
        FeatureReading::Deltas,
    ];

    fn plans() -> Vec<(Plan, Io)> {
        let sizing = Sizing::default();
        let mut plans = vec![encoder::image_plan(&sizing, DEPTH_PRO)];
        plans.extend(DEPTH_STAGES.map(|s| depth_plan(&sizing, s)));
        plans.extend(FEATURE_READINGS.map(|r| features::plan(&sizing, r, POINTS)));
        plans
    }

    #[test]
    fn the_plans_fit_the_gpus_numbers() {
        for (p, io) in plans() {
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
        let ones = &crate::vision::tests::Ones;
        let reads = [
            read_image(ones, Named::counting()),
            read_depth(ones, Named::counting()),
            read_features(ones, Named::counting()),
        ];
        let [image, depth, features] = reads.map(Result::unwrap);
        let check = |w: &Named, plan: &dyn Fn(&Sizing)| {
            let sizing = Sizing::default();
            plan(&sizing);
            let missing: Vec<String> = sizing.asked().into_iter().filter(|n| !w.has(n)).collect();
            assert!(missing.is_empty(), "{missing:?}");
        };
        check(&image, &|s| drop(encoder::image_plan(s, DEPTH_PRO)));
        check(&depth, &|s| {
            DEPTH_STAGES.iter().for_each(|&st| drop(depth_plan(s, st)))
        });
        check(&features, &|s| {
            FEATURE_READINGS
                .iter()
                .for_each(|&r| drop(features::plan(s, r, 1000)))
        });
    }

    #[test]
    fn the_weights_fit_one_binding_each() {
        let ones = &crate::vision::tests::Ones;
        for read in [read_image, read_depth, read_features] {
            let w = read(ones, Named::counting()).unwrap();
            assert!(w.packer.len() * 4 < 2 << 30, "{}", w.packer.len());
        }
    }
}
