//! The transformer and the autoencoder's decoder together ([`Drawer`]): a
//! picture from a prompt's embeddings and a seed, as one plan: the steps'
//! modulations, four steps of the transformer and the sampler, the
//! latents through the decoder. The decoder's large buffers are the
//! transformer's, taken in turns (their uses never overlap).

use std::path::Path;
use std::sync::{Mutex, PoisonError};

use jodel_tensors::SafeTensors;

use super::encoder::{Embeds, WIDTH};
use super::gpu::{Loaded, Made};
use super::plan::{At, Plan};
use super::sampling::{embedded_time, noise, schedule};
use super::style::Style;
use super::transformer::{self as tr, time_sinusoids, Tokens, Transformer, CHANNELS};
use super::vae::{self, Fit, Vae};
use super::weights::{Packing, Source};
use crate::engine::{Input, Output};
use crate::{Footprint, Precision, Resident};

/// The files [`Drawer::load`] opens: the transformer's in BFL's FP8
/// release (`black-forest-labs/FLUX.2-klein-4b-fp8`), the autoencoder's in
/// the diffusers pipeline's (`black-forest-labs/FLUX.2-klein-4B`), each
/// within its repository (one each, listed as the encoder's are:
/// [`super::ENCODER_FILES`]).
const TRANSFORMER_FILE: &str = "flux-2-klein-4b-fp8.safetensors";
const AUTOENCODER_FILE: &str = "vae/diffusion_pytorch_model.safetensors";
pub const TRANSFORMER_FILES: &[&str] = &[TRANSFORMER_FILE];
pub const PIPELINE_FILES: &[&str] = &[AUTOENCODER_FILE];

/// The sampler's steps (klein is distilled for four).
pub const STEPS: usize = 4;

/// A picture: RGB, 8 bits a channel, row by row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// What a plan makes (the picture; or, for checks, a part of the way).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    /// The whole picture (`h × w × 3` in -1..1).
    Picture,
    /// The transformer's first prediction for the latents' tokens.
    FirstStep,
    /// The decoder alone over latent tokens given.
    Decode,
}

/// A plan's shape: the picture's size, the part, and how it fits.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    width: usize,
    height: usize,
    part: Part,
    fit: Fit,
}

impl Key {
    fn tokens(&self) -> Tokens {
        Tokens {
            h: self.height / 16,
            w: self.width / 16,
        }
    }
}

/// A plan's slots for what goes in and comes out: the transformer's, the
/// decoder's own and the picture.
struct Io {
    tr: tr::Slots,
    vae: vae::Slots,
    picture: u8,
}

impl Io {
    /// The f32s `key`'s plan reads back.
    fn read(&self, key: &Key) -> Output<u8> {
        let t = key.tokens();
        let (buf, first, count) = match key.part {
            Part::Picture | Part::Decode => (self.picture, 0, key.width * key.height * 3),
            Part::FirstStep => (self.tr.pred, 0, t.latent() * CHANNELS),
        };
        Output { buf, first, count }
    }
}

/// Whether a picture of `width × height` can be made: sides multiples of
/// 16, its latent pixels in rows of 32 (the decoder's attention).
fn check_size(width: usize, height: usize, what: &str) -> Result<(), String> {
    if width == 0
        || height == 0
        || !width.is_multiple_of(16)
        || !height.is_multiple_of(16)
        || !((width / 16) * (height / 16)).is_multiple_of(8)
    {
        return Err(format!(
            "{what} of {width} × {height}: its sides must be multiples of 16, and (width/16)·(height/16) of 8"
        ));
    }
    Ok(())
}

/// The weights of the transformer (from `t`, in `style`) and the
/// autoencoder (from `v`) into `pack`.
fn pack<'a>(
    (t, v): (Source<'a>, Source<'a>),
    style: &'a Style,
    pack: &mut Packing<'a>,
) -> Result<(Transformer, Vae), String> {
    Ok((Transformer::pack(t, style, pack)?, Vae::pack(v, pack)?))
}

/// FLUX.2 klein 4B's transformer and its autoencoder on the GPU.
pub struct Drawer {
    loaded: Loaded,
    transformer: Transformer,
    vae: Vae,
    precision: Precision,
    /// What it may hold on the GPU in all, where that is bounded
    /// ([`Drawer::within`]).
    room: Option<u64>,
    /// The plan last made (let go by [`Resident::release`]).
    made: Mutex<Option<(Key, Io, Made)>>,
    /// The bytes of the largest plan made.
    working: u64,
}

impl Drawer {
    /// What it takes on the GPU while loaded, and while it makes a picture
    /// of `width × height` in `room` (what it may hold in all; `None`: no
    /// bound), before it is loaded: its weights packed as they would be,
    /// nothing read, and the buffers of the plan the room takes
    /// ([`Drawer::within`]). A house style changes no shape: the same with
    /// or without.
    pub fn planned(width: usize, height: usize, room: Option<u64>) -> Footprint {
        let (none, mut packing) = (Style::default(), Packing::new());
        let shapes = (Source::Shapes, Source::Shapes);
        let (transformer, vae) =
            pack(shapes, &none, &mut packing).expect("shapes alone do not fail");
        let resident = packing.bytes();
        let fit = fit(&transformer, &vae, (width, height), resident, room);
        Footprint {
            resident,
            working: working(&transformer, &vae, (width, height), fit),
        }
    }

    /// The drawer making its pictures in `room` (what it may hold on the
    /// GPU in all; `None`, as loaded: no bound). A picture whose whole
    /// plan fits the room is made as it always is; one whose plan does
    /// not is made in the drawer's least memory, the same picture bit for
    /// bit: the transformer's queries, keys and values a chunk of rows at
    /// a time, the decoder's last two stages in bands of rows
    /// (`bands.rs`), each band as tall as the buffers the transformer
    /// leaves hold. At 1344 × 768 that is 0.58 GiB of buffers where the
    /// whole plan's are 2.18 GiB (4.46 GiB at the peak with the weights,
    /// where it was 6.06), for 39 TFLOP more of the decoder's
    /// convolutions (its stages made again for each group norm): 4.9 s a
    /// picture on the RTX 5080, where it takes 3.6 s whole.
    pub fn within(mut self, room: Option<u64>) -> Drawer {
        self.room = room;
        // A plan made for another room goes, and its fit with it.
        *self.made.get_mut().unwrap_or_else(PoisonError::into_inner) = None;
        self
    }

    /// The transformer from BFL's FP8 release (`transformer`: the folder
    /// of `black-forest-labs/FLUX.2-klein-4b-fp8`) and the autoencoder from
    /// the diffusers release (`klein`: the folder of
    /// `black-forest-labs/FLUX.2-klein-4B`, its `vae/`), each in its
    /// repository's own layout, on the GPU; with a house style (`style`:
    /// a LoRA's file, as ostris' ai-toolkit saves one for this checkpoint,
    /// its alpha its rank), its changes merged into the transformer's
    /// matrices as they go up, at strength 1 (on the processor: some
    /// seconds). A style that names a matrix the transformer does not
    /// have, or one of another shape, or holds NaN or infinity, is an error
    /// naming it.
    pub fn load(
        transformer: &Path,
        klein: &Path,
        style: Option<&Path>,
        precision: Precision,
    ) -> Result<Drawer, String> {
        let t = SafeTensors::open(&transformer.join(TRANSFORMER_FILE))?;
        let v = SafeTensors::open(&klein.join(AUTOENCODER_FILE))?;
        let style = match style {
            Some(file) => Style::new(SafeTensors::open(file)?)?,
            None => Style::default(),
        };
        let mut packing = Packing::new();
        let (transformer, vae) = pack(
            (Source::Checkpoint(&t), Source::Checkpoint(&v)),
            &style,
            &mut packing,
        )?;
        let loaded = packing.upload("jodel-gpu drawer")?;
        Ok(Drawer {
            loaded,
            transformer,
            vae,
            precision,
            room: None,
            made: Mutex::new(None),
            working: 0,
        })
    }

    /// Whether the fast kernels run on tensor cores here.
    pub fn tensor_cores(&self) -> bool {
        self.loaded.fast(self.precision).is_some()
    }

    /// The bytes the GPU's allocator holds for every part now (where the
    /// backend tells).
    pub fn reserved(&self) -> Option<u64> {
        self.loaded.gpu.reserved()
    }

    /// A picture of `width × height` for `embeds`, its noise drawn from
    /// `seed` as the reference pipeline draws it.
    pub fn paint(
        &mut self,
        embeds: &Embeds,
        seed: u64,
        (width, height): (usize, usize),
    ) -> Result<Picture, String> {
        let start = noise(seed, CHANNELS * (width / 16) * (height / 16));
        let values = self.run(Part::Picture, embeds, &start, (width, height))?;
        Ok(Picture {
            width,
            height,
            rgb: values
                .iter()
                .map(|v| ((v / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect(),
        })
    }

    /// The part `part` of the way to a picture of `width × height` for
    /// `embeds` from the noise `start` (the latents as the pipeline draws
    /// them: 128 channels of `height/16 × width/16`; for [`Part::Decode`],
    /// the latent tokens to decode instead): its values, for checks
    /// against the reference.
    pub fn run(
        &mut self,
        part: Part,
        embeds: &Embeds,
        start: &[f32],
        (width, height): (usize, usize),
    ) -> Result<Vec<f32>, String> {
        check_size(width, height, "a picture")?;
        if embeds.values.len() != super::text::TOKENS * WIDTH {
            return Err("embeddings of the wrong size".into());
        }
        // How the plan fits is decided once a size: the plan made keeps it.
        let made = self.made.get_mut().unwrap_or_else(PoisonError::into_inner);
        let known = (made.as_ref())
            .filter(|(k, _, _)| (k.width, k.height) == (width, height))
            .map(|(k, _, _)| k.fit);
        let resident = self.loaded.bytes();
        let fit = known.unwrap_or_else(|| {
            fit(
                &self.transformer,
                &self.vae,
                (width, height),
                resident,
                self.room,
            )
        });
        let key = Key {
            width,
            height,
            part,
            fit,
        };
        let tokens = key.tokens();
        let latent = tokens.latent();
        if start.len() != latent * CHANNELS {
            return Err(format!(
                "{} starting values for {} latent tokens",
                start.len(),
                latent
            ));
        }
        // The latents as tokens (from channel-major noise; given as tokens
        // to decode).
        let lat: Vec<f32> = if part == Part::Decode {
            start.to_vec()
        } else {
            (0..latent)
                .flat_map(|t| (0..CHANNELS).map(move |c| start[c * latent + t]))
                .collect()
        };
        let times: Vec<f32> = schedule(latent, STEPS)
            .iter()
            .flat_map(|&(s, _)| time_sinusoids(embedded_time(s)))
            .collect();
        let rope = tokens.rope();
        let slot = self.made.get_mut().unwrap_or_else(PoisonError::into_inner);
        if slot.as_ref().is_none_or(|(k, _, _)| *k != key) {
            *slot = None;
            let p = self.loaded.plan(self.precision);
            let (p, io) = plan(&self.transformer, &self.vae, &key, p);
            let made = Made::new(&self.loaded, &p, io.read(&key).count)?;
            self.working = self.working.max(made.bytes());
            *slot = Some((key.clone(), io, made));
        }
        let (_, io, made) = slot.as_mut().expect("made");
        fn whole(buf: u8, values: &[f32]) -> Input<'_, u8> {
            Input { buf, at: 0, values }
        }
        let inputs = [
            whole(io.tr.lat, &lat),
            whole(io.tr.txt, &embeds.values),
            whole(io.tr.times, &times),
            whole(io.tr.rope, &rope),
        ];
        let read = io.read(&key);
        made.run(&self.loaded, &inputs, read)
    }
}

impl Drawer {
    /// What it holds on the GPU now: its weights, and its plan's buffers
    /// (kept for the next picture of the same size, until released).
    pub fn held(&self) -> Footprint {
        let made = self.made.lock().unwrap_or_else(PoisonError::into_inner);
        Footprint {
            resident: self.loaded.bytes(),
            working: made.as_ref().map_or(0, |(_, _, m)| m.bytes()),
        }
    }

    /// The GPU's name.
    pub fn gpu_name(&self) -> &str {
        &self.loaded.gpu.name
    }
}

impl crate::OnDevice for Drawer {
    fn lost(&self) -> bool {
        self.loaded.lost()
    }
}

impl Resident for Drawer {
    /// Its weights, and the buffers of the largest picture it has made
    /// (none before one; [`Drawer::planned`] says before it is loaded).
    fn footprint(&self) -> Footprint {
        Footprint {
            resident: self.loaded.bytes(),
            working: self.working,
        }
    }

    /// Lets the plan's buffers go (the weights stay); the next picture
    /// makes them again.
    fn release(&self) {
        *self.made.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

/// The bytes of the buffers of a picture of `size` planned as `fit` says
/// (the same on every path: the tiles change no buffer).
fn working(transformer: &Transformer, vae: &Vae, (width, height): (usize, usize), fit: Fit) -> u64 {
    let key = Key {
        width,
        height,
        part: Part::Picture,
        fit,
    };
    plan(transformer, vae, &key, Plan::new(None)).0.bytes()
}

/// How a picture of `size` is planned by a drawer whose weights take
/// `resident` bytes, in `room`: whole where that fits (or nothing bounds
/// it), else in its least memory.
fn fit(
    transformer: &Transformer,
    vae: &Vae,
    size: (usize, usize),
    resident: u64,
    room: Option<u64>,
) -> Fit {
    let whole = || resident + working(transformer, vae, size, Fit::Whole);
    match room {
        Some(room) if whole() > room => Fit::Bands { rows: None },
        _ => Fit::Whole,
    }
}

/// The plan for `key`, and its slots for what goes in and comes out: the
/// transformer's steps where `key`'s part runs them, then the decoder
/// where it runs. In its least memory ([`Fit::Bands`]) the transformer
/// makes its queries, keys and values [`tr::QKV_ROWS`] rows at a time;
/// all added to `p` (a new plan: its tiles, its attention's).
fn plan(transformer: &Transformer, vae: &Vae, key: &Key, mut p: Plan) -> (Plan, Io) {
    let io = slots(&mut p, key);
    if matches!(key.part, Part::Picture | Part::FirstStep) {
        plan_transformer(transformer, &mut p, &io.tr, key);
    }
    if matches!(key.part, Part::Picture | Part::Decode) {
        plan_decoder(vae, &mut p, &io, key);
    }
    (p, io)
}

/// The slots of `key`'s plan, handed out by `p`.
fn slots(p: &mut Plan, key: &Key) -> Io {
    let tokens = key.tokens();
    let qkv_rows = match key.fit {
        Fit::Whole => tokens.all(),
        Fit::Bands { .. } => tr::QKV_ROWS,
    };
    let tr = tr::Slots::new(p, &tokens, STEPS, qkv_rows);
    let vae = vae::Slots {
        large: tr.large(),
        part: p.slot(0),
        stats: p.slot(0),
    };
    let picture = p.slot(0);
    Io { tr, vae, picture }
}

/// The transformer's steps of `key`'s part (the first alone, or all).
fn plan_transformer(transformer: &Transformer, p: &mut Plan, slots: &tr::Slots, key: &Key) {
    let tokens = key.tokens();
    transformer.plan_mods(p, slots, STEPS);
    let sigmas = schedule(tokens.latent(), STEPS);
    let steps = if key.part == Part::FirstStep {
        1
    } else {
        STEPS
    };
    for (i, &(s, next)) in sigmas.iter().take(steps).enumerate() {
        transformer.plan_step(p, (slots, &tokens), (i, STEPS), next - s);
    }
}

/// The decoder over the latent tokens in `io`'s transformer slot `lat`,
/// to its picture, taking the transformer's large slots over.
fn plan_decoder(vae: &Vae, p: &mut Plan, io: &Io, key: &Key) {
    p.need(io.picture, key.width * key.height * 3);
    for s in io.tr.large() {
        p.hand_over(s);
    }
    vae.plan_decode(
        p,
        io.vae,
        At::new(io.tr.lat, 0),
        (key.height, key.width),
        At::new(io.picture, 0),
        key.fit,
    );
}

/// The decoder alone over the latent tokens of a picture of `size`,
/// planned as `fit` says, on `coop`'s tiles (for checks of its plans
/// against each other): the plan, the slot the tokens go in and the
/// picture's.
#[cfg(test)]
pub(super) fn decoder_plan(
    vae: &Vae,
    (width, height): (usize, usize),
    fit: Fit,
    coop: Option<super::gpu::Tiles>,
) -> (Plan, u8, u8) {
    let key = Key {
        width,
        height,
        part: Part::Decode,
        fit,
    };
    let mut p = Plan::new(coop);
    let io = slots(&mut p, &key);
    plan_decoder(vae, &mut p, &io, &key);
    (p, io.tr.lat, io.picture)
}

#[cfg(test)]
mod tests {
    use super::{pack, plan, Fit, Key, Packing, Part, Plan, Source, Style};
    use crate::image::gpu::Tiles;

    use crate::image::plan::{cut, flops, Op};
    use crate::image::Kernel;

    const GIB: f64 = (1u64 << 30) as f64;

    /// The plan's buffers by name (in the order the plan hands them out:
    /// the transformer's, the decoder's statistics, the picture).
    const SLOTS: [&str; 15] = [
        "x", "h", "qkv", "heads", "cat", "lat", "txt", "times", "temb", "mods", "rope", "pred",
        "gn part", "gn stats", "picture",
    ];

    /// A picture of 1344 × 768: each buffer of its plan whole and in its
    /// least memory (`--nocapture`), the weights and the peak.
    #[test]
    fn the_buffers_of_a_picture() {
        let (none, mut packing) = (Style::default(), Packing::new());
        let (transformer, vae) =
            pack((Source::Shapes, Source::Shapes), &none, &mut packing).expect("shapes alone");
        let mib = |f32s: usize| f32s as f64 * 4.0 / (1 << 20) as f64;
        eprintln!("weights {:.2} GiB", packing.bytes() as f64 / GIB);
        for fit in [Fit::Whole, Fit::Bands { rows: None }] {
            let key = Key {
                width: 1344,
                height: 768,
                part: Part::Picture,
                fit,
            };
            let (p, _) = plan(&transformer, &vae, &key, Plan::new(None));
            assert_eq!(p.slots.len(), SLOTS.len());
            let each: Vec<String> = (SLOTS.iter().zip(&p.slots))
                .map(|(name, &n)| format!("{name} {:.1}", mib(n)))
                .collect();
            let tflop: f64 = p.ops.iter().map(flops).sum::<f64>() / 1e12;
            eprintln!(
                "{fit:?}: {tflop:.1} TFLOP, {:.3} GiB working, {:.2} GiB at the peak, in MiB: {}",
                p.bytes() as f64 / GIB,
                (packing.bytes() + p.bytes()) as f64 / GIB,
                each.join(", ")
            );
        }
    }

    /// A picture's plan after a failed attention check (an injected
    /// comparison: noise) runs every attention on f32 multiply-adds and
    /// keeps its multiplies on the tensor cores; after a passed one, both
    /// on the tensor cores (no GPU).
    #[test]
    fn a_failed_attention_check_draws_on_the_f32_attention() {
        let (none, mut packing) = (Style::default(), Packing::new());
        let (transformer, vae) =
            pack((Source::Shapes, Source::Shapes), &none, &mut packing).expect("shapes alone");
        let key = Key {
            width: 512,
            height: 512,
            part: Part::Picture,
            fit: Fit::Whole,
        };
        let failed = crate::image::check::verdict(Ok(0.9), "a GPU").is_ok();
        for (right, attention) in [(failed, Kernel::Attention), (true, Kernel::AttentionCoop)] {
            let (p, _) = plan(
                &transformer,
                &vae,
                &key,
                Plan::checked(Some(Tiles::Sixteen), right),
            );
            let used = |k: Kernel| p.ops.iter().any(|o| o.kernel == k);
            assert!(used(attention) && used(Kernel::GemmCoop), "right {right}");
            let other = [Kernel::Attention, Kernel::AttentionCoop].into_iter();
            assert!(
                !other.filter(|&k| k != attention).any(used),
                "right {right}"
            );
        }
    }

    /// A drawer at 1344 × 768 in an 8 GB card's room (the stages' 5.7 to
    /// 6.0 GiB) plans its least memory, under 4.5 GiB at its peak; in a
    /// large card's room (and in none) its whole plan, as it always was.
    #[test]
    fn a_tight_room_takes_the_least_memory_and_a_large_one_the_whole() {
        let gib = |x: f64| (x * GIB) as u64;
        let whole = super::Drawer::planned(1344, 768, None);
        assert_eq!(super::Drawer::planned(1344, 768, Some(gib(13.7))), whole);
        assert_eq!(
            super::Drawer::planned(1344, 768, Some(whole.total())),
            whole
        );
        for room in [5.7, 6.0] {
            let tight = super::Drawer::planned(1344, 768, Some(gib(room)));
            eprintln!(
                "in {room} GiB: {:.2} GiB + {:.3} GiB, where whole {:.3}",
                tight.resident as f64 / GIB,
                tight.working as f64 / GIB,
                whole.working as f64 / GIB
            );
            assert_eq!(tight.resident, whole.resident);
            assert!(tight.total() <= gib(4.5), "{tight:?}");
        }
    }

    /// A picture of 1344 × 768, on f32 and on either
    /// tiles (no GPU: the weights' shapes alone): every cut kernel's
    /// slices ([`cut`]) tile its dispatch's axis from its first workgroup
    /// to its last with none twice, their FLOPs add up to the whole's, and
    /// no slice takes more than its plan's budget (one workgroup along the
    /// axis at most twice it). The largest dispatch of each path, and the
    /// time it takes at its rate, are printed (`--nocapture`).
    #[test]
    fn no_dispatch_takes_more_than_its_budget() {
        let (none, mut packing) = (Style::default(), Packing::new());
        let (transformer, vae) =
            pack((Source::Shapes, Source::Shapes), &none, &mut packing).expect("shapes alone");
        for fit in [Fit::Whole, Fit::Bands { rows: None }] {
            let key = Key {
                width: 1344,
                height: 768,
                part: Part::Picture,
                fit,
            };
            // Whether `b` is the slice of the same dispatch right after `a`:
            // the same kernel, buffers and numbers but the first workgroup,
            // which is where `a`'s workgroups end.
            let continues = |a: &Op, b: &Op| {
                let Some(c) = cut(a.kernel) else {
                    return false;
                };
                let (mut x, mut y) = (a.clone(), b.clone());
                (x.params[c.first], y.params[c.first]) = (0, 0);
                (x.groups[c.axis], y.groups[c.axis]) = (0, 0);
                a.kernel == b.kernel
                    && (x.params, x.groups, x.buffers) == (y.params, y.groups, y.buffers)
                    && b.params[c.first] == a.params[c.first] + a.groups[c.axis] as usize
            };
            for coop in [None, Some(Tiles::Sixteen), Some(Tiles::Eight)] {
                let (p, _) = plan(&transformer, &vae, &key, Plan::new(coop));
                let mut largest: Option<(f64, Kernel, [u32; 3])> = None;
                for slices in p.ops.chunk_by(continues) {
                    let first = &slices[0];
                    let Some(c) = cut(first.kernel) else {
                        continue;
                    };
                    let what = format!("{:?} on {coop:?}", first.kernel);
                    assert_eq!(first.params[c.first], 0, "{what} starts at 0");
                    let budget = p.budget(c);
                    for s in slices {
                        let work = flops(s);
                        let one = s.groups[c.axis] == 1;
                        assert!(
                            work <= budget || (one && work <= 2.0 * budget),
                            "{what} {:?}: {} GFLOP, the budget {}",
                            s.groups,
                            work / 1e9,
                            budget / 1e9
                        );
                        if largest.is_none_or(|(w, _, _)| work / budget > w) {
                            largest = Some((work / budget, s.kernel, s.groups));
                        }
                    }
                    // The slices tile the whole axis, their work the whole's.
                    let groups: usize = slices.iter().map(|s| s.groups[c.axis] as usize).sum();
                    assert_eq!(groups, first.params[0].div_ceil(c.rows), "{what} tiled");
                    let mut whole = first.clone();
                    whole.groups[c.axis] = groups as u32;
                    let (sum, whole): (f64, f64) = (slices.iter().map(flops).sum(), flops(&whole));
                    assert!(
                        (sum - whole).abs() <= 1e-9 * whole,
                        "{what}: {sum} of {whole}"
                    );
                }
                if let Some((share, kernel, groups)) = largest {
                    let ms = share * p.piece * 1e3;
                    eprintln!(
                        "{coop:?}: the largest dispatch {kernel:?} {groups:?}, about {ms:.1} ms"
                    );
                }
            }
        }
    }

    /// A picture's submissions, as a new background pace
    /// sizes them by their dispatches' costs, on f32 and on either tiles,
    /// each dispatch taking its estimate and again off in unlike ways
    /// ([`crate::pace::within_two_pieces`]): from the first, none takes more
    /// than two pieces, or than its one dispatch where that is longer (16 ×
    /// 16's slices of two pieces), and no dispatch is estimated at more than
    /// its plan's piece and a half (the decoder's last convolution, its 3
    /// columns counted as a whole tile's 128). Counted by dispatches, the
    /// longest took 10.6 pieces on f32 (8.1 on 8 × 8: a few cheap
    /// dispatches, then twice as many costly ones, made before the one that
    /// would shrink them was settled); an eighth of the run, the first
    /// submission before that, some 3 s on the M4 Max. The longest
    /// dispatches are printed (`--nocapture`).
    #[test]
    fn a_pictures_submissions_are_short_from_the_first() {
        let (none, mut packing) = (Style::default(), Packing::new());
        let (transformer, vae) =
            pack((Source::Shapes, Source::Shapes), &none, &mut packing).expect("shapes alone");
        for fit in [Fit::Whole, Fit::Bands { rows: None }] {
            let key = Key {
                width: 1344,
                height: 768,
                part: Part::Picture,
                fit,
            };
            for coop in [None, Some(Tiles::Sixteen), Some(Tiles::Eight)] {
                let (p, _) = plan(&transformer, &vae, &key, Plan::new(coop));
                let costs: Vec<_> = p.ops.iter().map(|op| op.cost).collect();
                let mut longest: Vec<(f64, usize)> =
                    costs.iter().map(|c| c.seconds).zip(0..).collect();
                longest.sort_by(|a, b| b.0.total_cmp(&a.0));
                let dear: Vec<String> = (longest.iter().take(4))
                    .map(|&(t, i)| format!("{:?} {:.1} ms", p.ops[i].kernel, t * 1e3))
                    .collect();
                eprintln!("{coop:?}: the longest dispatches {}", dear.join(", "));
                assert!(
                    longest[0].0 <= 1.5 * p.piece,
                    "{coop:?}: {}",
                    dear.join(", ")
                );
                crate::pace::within_two_pieces(&format!("{coop:?}"), &costs);
            }
        }
    }

    /// Every part's plan, on f32 and on either tiles, writes a slot it takes over before it reads it, and
    /// runs only kernels the program on those tiles has (no GPU: the
    /// weights' shapes alone).
    #[test]
    fn a_slot_taken_over_is_written_first() {
        let (none, mut packing) = (Style::default(), Packing::new());
        let (transformer, vae) =
            pack((Source::Shapes, Source::Shapes), &none, &mut packing).expect("shapes alone");
        for part in [Part::Picture, Part::FirstStep, Part::Decode] {
            for fit in [
                Fit::Whole,
                Fit::Bands { rows: None },
                Fit::Bands { rows: Some(16) },
            ] {
                let key = Key {
                    width: 256,
                    height: 128,
                    part,
                    fit,
                };
                for coop in [None, Some(Tiles::Sixteen), Some(Tiles::Eight)] {
                    let (p, _) = plan(&transformer, &vae, &key, Plan::new(coop));
                    assert_eq!(p.check(), None, "{key:?}");
                    let kernels = Kernel::on(coop);
                    assert!(
                        p.ops.iter().all(|op| kernels.contains(&op.kernel)),
                        "{key:?} on {coop:?}"
                    );
                }
            }
        }
    }
}
