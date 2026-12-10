//! The words' dough worked on the GPU ([`Kneader`]): each word's strip of
//! dough is a slot of cells ([`DYE_S`] along by [`DYE_T`] across, in
//! units of the string's half width), stirred by the push of the singing
//! step by step as the word is sung (the model is [`crate::dough::push`]),
//! in a compute pass (`knead.wgsl`), and read by the clay shader as it
//! draws the word (`dough.wgsl`).
//!
//! **What a cell holds**: the share of the pushed dough there (an f32).
//!
//! **The sparkles and the confetti** are bits carried in the dough (as
//! many as the word is long, [`Stir::bits`]): each comes in at the source
//! as it passes the bit's place, then is moved by the same push and folds
//! as the dough round it, and freezes with it. After a frame's steps each
//! word's bits are put into a grid of square cells over its strip
//! ([`BITS_T`] across, as many along as its length takes, a bit a cell,
//! packed with its own number and its place in the cell), which the clay
//! shader reads round each pixel; which of them show is the shader's (by
//! the tier and the streak), by each bit's own number.
//!
//! **How the singing plays it** ([`Slots::plan`], on the processor, then
//! [`Kneader::encode`]). A word's push is a fixed run of steps
//! ([`Stir::steps`], by its length), the source of the new dough moving
//! along the string from before its start to past its end. The word sung
//! `progress` of the way has had that share of its steps. Each frame the
//! steps from where the slot is to where the singing is are run, with how
//! well it is sung now (the leftovers follow the singing). A word gets a
//! slot once its singing has begun (an unsung word is drawn as all the
//! background dough, no slot); the length it is stirred at is the first it
//! was given, so the word drawn at another size (a resize, a lane
//! scrolling by fractions of a pixel) keeps its dough (the shader maps the
//! pixel's place along the word onto the strip by share). It is started
//! over only for another seed, a seek (`Stir::seek`), or a step back of
//! more than [`REWIND`] steps; a smaller step back holds it where it is.
//! A word started over is run up to where it is sung at once (a bake): a
//! seek back that lands mid-line bakes each sung word showing in that one
//! frame (about 0.35 ms a word on an RTX 5080), a spike accepted.
//!
//! Each step reads one layer of the slot and writes the other, over only
//! the columns it can change and those the step before changed (so both
//! layers stay whole); the third layer keeps each column as it was when a
//! fold reached it. Behind the zone a cell never changes again: a finished
//! word is its slot, read as it is.
//!
//! **Memory**: a slot is 384 KiB of strip, 72 KiB of bits and 96 KiB of
//! grid (552 KiB); [`SLOTS`] of them 17.25 MiB.

use crate::dough::push::{
    At, Looks, Stir, CORE, EPS, FOLD_FROM, FOLD_TO, KNEAD, KNEAD_OUT, MOST, REACH, ROUND, ZONE,
};
use crate::gui::widgets::plate::gpu as plates;

/// A strip's cells along.
pub const DYE_S: u32 = 512;
/// A strip's cells across.
pub const DYE_T: u32 = 64;
/// How many words' strips the GPU keeps (the least recently drawn given
/// to a new word).
pub const SLOTS: u32 = 32;
/// The bits' grid's cells across a strip (each square: a twelfth of the
/// half width).
pub const BITS_T: u32 = 24;
/// The most cells along a word's grid (a word longer than this many
/// twelfths of its half width has longer cells).
pub const BITS_ALONG: u32 = 1024;
/// How far back the singing may step without the word being started over:
/// a clock wobbling round a step's half holds it where it is.
pub const REWIND: u32 = 3;
/// How many midpoint steps a cell's dough is followed back along the flow
/// in a step.
const SUBSTEPS: u32 = 3;
/// How many words a dispatch steps together (a round's uniform block).
const ROUND_WORDS: usize = 16;
/// A slot's bits.
const BITS_MAX: u32 = MOST.0 + MOST.1;
/// A slot's grid's cells.
const GRID_CELLS: u32 = BITS_T * BITS_ALONG;
/// A slot's strip's cells: its three layers.
const STRIP_CELLS: u32 = 3 * DYE_S * DYE_T;
/// Where the grids start in the dye buffer (in cells, after the strips).
const GRID_BASE: u32 = SLOTS * STRIP_CELLS;
/// A cell's bytes in the dye buffer.
const CELL: u64 = 4;
/// The dye buffer's bytes: the strips, then the grids.
const DYE_BYTES: u64 = (GRID_BASE as u64 + (SLOTS * GRID_CELLS) as u64) * CELL;
// The kneading binds the grids as a range of their own: its offset must
// keep the storage offsets' alignment (256 bytes, WebGPU's most).
const _: () = assert!((GRID_BASE as u64 * CELL).is_multiple_of(256));

/// A step of a word as the shader takes it (`struct Step`; the names
/// [`crate::dough::push::At`]'s and `knead.wgsl`'s).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Step {
    slot: u32,
    src_layer: u32,
    dst_layer: u32,
    first: u32,
    columns: u32,
    seed: u32,
    specks: u32,
    chips: u32,
    long: f32,
    progress: f32,
    quality: f32,
    flux: f32,
    sx: f32,
    sy: f32,
    was_x: f32,
    drag: f32,
    was_y: f32,
    w1: f32,
    w2: f32,
    p1: f32,
    p2: f32,
    mean: f32,
    edge_a: f32,
    edge_b: f32,
    fold0_len: f32,
    fold0_phase: f32,
    fold1_len: f32,
    fold1_phase: f32,
    pad: [f32; 4],
}

/// A round's uniform block: its words' steps.
const ROUND_BYTES: u64 = (ROUND_WORDS * std::mem::size_of::<Step>()) as u64;
const _: () = assert!(ROUND_BYTES.is_multiple_of(256));
// A strip's start sets its bits, one a cell at most.
const _: () = assert!(BITS_MAX <= DYE_S * DYE_T);
// A bit's number fits its 13 bits in the grid.
const _: () = assert!(BITS_MAX <= 1 << 13);

/// The columns step `at` of a word whose strip is `length` long can change (and the step
/// before changed): its first and how many; none where it changes none.
fn columns(at: &At, length: f32) -> Option<(u32, u32)> {
    let ds = length / DYE_S as f32;
    let first = ((at.twice - (FOLD_TO + 0.02) * ZONE) / ds).floor().max(0.0) as u32;
    let last = (((at.source[0] + KNEAD_OUT * REACH * 1.2 + CORE) / ds).ceil() + 1.0)
        .clamp(0.0, DYE_S as f32) as u32;
    (last > first && first < DYE_S).then_some((first, last - first))
}

impl Step {
    /// Step `k` of a word stirred as `stir` in `slot`, between `layers`,
    /// over `cols`.
    fn of(stir: &Stir, k: u32, slot: u32, layers: (u32, u32), cols: (u32, u32)) -> Step {
        let at = stir.at(k);
        let (specks, chips) = stir.bits();
        let looks = Looks::of(stir.seed);
        let tau = std::f32::consts::TAU;
        let [w1, w2, p1, p2] = looks.drag;
        let [fold0_len, fold0_phase, fold1_len, fold1_phase] = looks.folds;
        Step {
            slot,
            src_layer: layers.0,
            dst_layer: layers.1,
            first: cols.0,
            columns: cols.1,
            seed: stir.seed,
            specks,
            chips,
            long: stir.strip(),
            progress: at.progress,
            quality: at.quality,
            flux: at.flux,
            sx: at.source[0],
            sy: at.source[1],
            was_x: at.was[0],
            drag: at.drag,
            was_y: at.was[1],
            w1,
            w2,
            p1,
            p2,
            mean: looks.mean,
            edge_a: (at.source[0] * 0.6 * 1.3 + looks.edge[0]) % tau,
            edge_b: (at.source[0] * 0.6 * 0.9 + looks.edge[1]) % tau,
            fold0_len,
            fold0_phase,
            fold1_len,
            fold1_phase,
            pad: [0.0; 4],
        }
    }

    /// A slot's start, or its grid redone, for a word stirred as `stir`.
    fn whole(slot: u32, stir: &Stir) -> Step {
        let (specks, chips) = stir.bits();
        Step {
            slot,
            seed: stir.seed,
            specks,
            chips,
            long: stir.strip(),
            ..Step::default()
        }
    }
}

/// The numbers the dough's shaders share: the strip's cells, the zone's
/// shape, the grid's (`knead.wgsl`, `dough.wgsl`), and a word's grid's
/// cells along (`grid_along`).
pub fn constants() -> String {
    format!(
        "const DYE_S: u32 = {DYE_S}u;\nconst DYE_T: u32 = {DYE_T}u;\nconst ZONE: f32 = {ZONE:?};\n\
         const ZONE_REACH: f32 = {REACH:?};\nconst ZONE_EPS: f32 = {EPS:?};\nconst ZONE_CORE: f32 = {CORE:?};\n\
         const ZONE_ROUND: f32 = {:?};\nconst ZONE_WAVER: f32 = {:?};\nconst KNEAD_OUT: f32 = {KNEAD_OUT:?};\n\
         const FOLD_FROM: f32 = {FOLD_FROM:?};\nconst BITS_T: u32 = {BITS_T}u;\nconst BITS_ALONG: u32 = {BITS_ALONG}u;\n\
         const GRID_CELLS: u32 = {GRID_CELLS}u;\nconst GRID_BASE: u32 = {GRID_BASE}u;\n\
         // A word `long` half widths long: its grid's square cells along.\n\
         fn grid_along(long: f32) -> u32 {{\n    return u32(clamp(ceil(long * f32(BITS_T) * 0.5), 1.0, f32(BITS_ALONG)));\n}}\n",
        ROUND.0, ROUND.1
    )
}

/// The kneading's shader: the shared numbers, the plates' maths (its
/// hash), `knead.wgsl`.
pub fn wgsl() -> String {
    format!(
        "{}const KNEAD_WORDS: u32 = {ROUND_WORDS}u;\nconst KNEAD_SUBSTEPS: i32 = {SUBSTEPS};\n\
         const BITS_MAX: u32 = {BITS_MAX}u;\n\
         const KNEAD_ALONG: f32 = {:?};\nconst KNEAD_ACROSS: f32 = {:?};\n\
         const KNEAD_SHAKY: f32 = {:?};\nconst KNEAD_WELL: f32 = {:?};\n{}\n{}",
        constants(),
        KNEAD.0,
        KNEAD.1,
        KNEAD.2,
        KNEAD.3,
        plates::shape(),
        include_str!("knead.wgsl")
    )
}

/// A word's strip on the GPU: whose (its key), how it is stirred (its
/// seed, its seek, the length it was first given), the step it is at, the
/// layer that holds it now, and the frame it was last drawn in.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Slot {
    key: u64,
    seed: u32,
    seek: u32,
    length: f32,
    step: u32,
    layer: u32,
    used: u64,
}

/// Where a word's dough is for its frame: its slot, the layer that holds
/// it, the length it was stirred at (half widths).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Worked {
    /// Its slot.
    pub slot: u32,
    /// The layer.
    pub layer: u32,
    /// Its length.
    pub length: f32,
}

/// One step of a word's run: its number, the layers it reads and writes,
/// the columns it covers.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Planned {
    k: u32,
    layers: (u32, u32),
    columns: (u32, u32),
}

/// A word's steps this frame: its slot, how it is stirred (at its slot's
/// length), and each step.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    slot: u32,
    stir: Stir,
    steps: Vec<Planned>,
}

/// What a frame's dough work is ([`Slots::plan`]): the slots started over,
/// the words' steps, the grids to redo (each slot with how its word is
/// stirred), and where each word's dough is (none: drawn unsung).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    starts: Vec<(u32, Stir)>,
    runs: Vec<Run>,
    splats: Vec<(u32, Stir)>,
    /// Where each word's dough is, in the order the words were given.
    pub worked: Vec<Option<Worked>>,
    /// How many sung words found no slot (drawn unsung).
    pub crowded: usize,
}

/// The slots' bookkeeping, on the processor: which word holds each, how
/// far it is stirred, and the frame (counting up).
#[derive(Clone, Debug)]
pub struct Slots {
    slots: Vec<Option<Slot>>,
    frame: u64,
}

impl Default for Slots {
    fn default() -> Slots {
        Slots {
            slots: vec![None; SLOTS as usize],
            frame: 0,
        }
    }
}

impl Slots {
    /// The work for `words` (each its key and how it is stirred now): each
    /// sung word's slot (its own, a free one, else the one drawn longest
    /// ago, never one drawn this frame), started over where its seed or
    /// its seek is another or the singing stepped back more than
    /// [`REWIND`] steps, its steps up to where it is sung.
    pub fn plan(&mut self, words: &[(u64, Stir)]) -> Plan {
        self.frame += 1;
        let mut plan = Plan::default();
        for &(key, asked) in words {
            let own = (self.slots.iter()).position(|s| s.is_some_and(|s| s.key == key));
            let at = match own {
                Some(at) => at,
                // Unsung: drawn as the background dough, no slot.
                None if asked.step() == 0 => {
                    plan.worked.push(None);
                    continue;
                }
                None => match self.free() {
                    Some(at) => at,
                    None => {
                        plan.worked.push(None);
                        plan.crowded += 1;
                        continue;
                    }
                },
            };
            let frame = self.frame;
            let slot = self.slots[at].get_or_insert(Slot {
                key,
                seed: !asked.seed,
                seek: asked.seek,
                length: asked.length,
                step: 0,
                layer: 0,
                used: frame,
            });
            let stir = Stir {
                length: slot.length,
                ..asked
            };
            let target = stir.step();
            let started =
                slot.seed != asked.seed || slot.seek != asked.seek || target + REWIND < slot.step;
            if started {
                *slot = Slot {
                    key,
                    seed: asked.seed,
                    seek: asked.seek,
                    length: asked.length,
                    step: 0,
                    layer: 0,
                    used: frame,
                };
            }
            let stir = Stir {
                length: slot.length,
                ..asked
            };
            let target = stir.step();
            slot.used = frame;
            let mut run = Run {
                slot: at as u32,
                stir,
                steps: Vec::new(),
            };
            for k in slot.step + 1..=target {
                if let Some(cols) = columns(&stir.at(k), stir.strip()) {
                    let layers = (slot.layer, 1 - slot.layer);
                    run.steps.push(Planned {
                        k,
                        layers,
                        columns: cols,
                    });
                    slot.layer = layers.1;
                }
                slot.step = k;
            }
            if started {
                plan.starts.push((at as u32, stir));
            }
            if started || !run.steps.is_empty() {
                plan.splats.push((at as u32, stir));
            }
            if !run.steps.is_empty() {
                plan.runs.push(run);
            }
            plan.worked.push(Some(Worked {
                slot: at as u32,
                layer: slot.layer,
                length: slot.length,
            }));
        }
        plan
    }

    /// A slot for a new word: a free one, else the one drawn longest ago
    /// (not this frame), emptied.
    fn free(&mut self) -> Option<usize> {
        let at = (self.slots.iter().position(Option::is_none)).or_else(|| {
            (self.slots.iter().enumerate())
                .filter(|(_, s)| s.is_some_and(|s| s.used < self.frame))
                .min_by_key(|(_, s)| s.map_or(0, |s| s.used))
                .map(|(at, _)| at)
        })?;
        self.slots[at] = None;
        Some(at)
    }
}

/// The words' dough on the GPU: the strips and the grids (one buffer, made
/// with the first word), the bits, the pipelines (a strip started, a step,
/// a grid emptied, the bits put into it), the rounds' steps, the slots.
pub struct Kneader {
    start: wgpu::ComputePipeline,
    step: wgpu::ComputePipeline,
    clear: wgpu::ComputePipeline,
    splat: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    /// The strips and the grids (a placeholder until the first word).
    dye: wgpu::Buffer,
    bits: wgpu::Buffer,
    rounds: wgpu::Buffer,
    bind: Option<wgpu::BindGroup>,
    slots: Slots,
}

/// What a dispatch does: start strips, step the cells and the bits (as
/// many invocations along as its widest word's columns, or its most bits
/// over the cells across), empty the grids, put the bits into them.
#[derive(Clone, Copy, Debug)]
enum Work {
    Start,
    Step(u32),
    Clear,
    Splat(u32),
}

/// A storage entry of the kneading's at `binding`.
fn storage_entry(binding: u32, least: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(least),
        },
        count: None,
    }
}

impl Kneader {
    /// Its pipelines on `device`, no strip yet.
    pub fn new(device: &wgpu::Device) -> Kneader {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jodeldiplom dough"),
            entries: &[
                storage_entry(0, CELL),
                storage_entry(2, 16),
                storage_entry(3, CELL),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(ROUND_BYTES),
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jodeldiplom dough"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jodeldiplom dough"),
            source: wgpu::ShaderSource::Wgsl(wgsl().into()),
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("jodeldiplom dough"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Kneader {
            start: pipeline("knead_start"),
            step: pipeline("knead_step"),
            clear: pipeline("knead_clear"),
            splat: pipeline("knead_splat"),
            layout,
            dye: storage(device, CELL),
            bits: storage(device, 16),
            rounds: rounds_buffer(device, 4),
            bind: None,
            slots: Slots::default(),
        }
    }

    /// The strips and the grids, as the clay shader reads them.
    pub fn dye(&self) -> &wgpu::Buffer {
        &self.dye
    }

    /// Each of `words` (its key and how it is stirred now) worked up to
    /// where it is sung, on `device`'s `queue`: where its dough is (none:
    /// unsung, or no slot free). Whether the buffers were made now (what
    /// reads them is bound again).
    pub fn work(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        words: &[(u64, Stir)],
    ) -> (Vec<Option<Worked>>, bool) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("jodeldiplom dough"),
        });
        let out = self.encode((device, queue), words, &mut encoder, None);
        queue.submit([encoder.finish()]);
        out
    }

    /// As [`Kneader::work`], into `encoder` (in one compute pass, its
    /// times written where `stamps` says), not submitted.
    pub fn encode(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        words: &[(u64, Stir)],
        encoder: &mut wgpu::CommandEncoder,
        stamps: Option<wgpu::ComputePassTimestampWrites>,
    ) -> (Vec<Option<Worked>>, bool) {
        let grown = !words.is_empty() && self.dye.size() < DYE_BYTES;
        if grown {
            self.dye = storage(device, DYE_BYTES);
            self.bits = storage(device, 16 * u64::from(BITS_MAX * SLOTS));
            self.slots = Slots::default();
            self.bind = None;
        }
        let plan = self.slots.plan(words);
        if plan.crowded > 0 {
            crate::trace::note(format_args!(
                "dough: {} sung words found no slot of {SLOTS}: drawn unsung",
                plan.crowded
            ));
        }
        self.dispatch((device, queue), &plan, encoder, stamps);
        (plan.worked, grown)
    }

    /// `plan`'s dispatches into `encoder`: the starts, the steps in
    /// rounds (each word's next step together), the grids redone.
    fn dispatch(
        &mut self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        plan: &Plan,
        encoder: &mut wgpu::CommandEncoder,
        stamps: Option<wgpu::ComputePassTimestampWrites>,
    ) {
        let mut blocks: Vec<Step> = Vec::new();
        let mut dispatches: Vec<(u64, u32, Work)> = Vec::new();
        let mut put = |steps: &[Step], work: Work| {
            for chunk in steps.chunks(ROUND_WORDS) {
                let offset = (blocks.len() / ROUND_WORDS) as u64 * ROUND_BYTES;
                blocks.extend_from_slice(chunk);
                blocks.resize(blocks.len().next_multiple_of(ROUND_WORDS), Step::default());
                let most = chunk.iter().map(|s| s.specks + s.chips).max().unwrap_or(0);
                let widest = chunk.iter().map(|s| s.columns).max().unwrap_or(0);
                let n = chunk.len() as u32;
                match work {
                    Work::Step(_) => {
                        dispatches.push((offset, n, Work::Step(widest.max(most.div_ceil(DYE_T)))));
                    }
                    Work::Splat(_) => {
                        dispatches.push((offset, n, Work::Clear));
                        dispatches.push((offset, n, Work::Splat(most)));
                    }
                    other => dispatches.push((offset, n, other)),
                }
            }
        };
        let starts: Vec<Step> = (plan.starts.iter())
            .map(|(s, stir)| Step::whole(*s, stir))
            .collect();
        put(&starts, Work::Start);
        let longest = plan.runs.iter().map(|r| r.steps.len()).max().unwrap_or(0);
        for r in 0..longest {
            let round: Vec<Step> = (plan.runs.iter())
                .filter_map(|run| {
                    let p = run.steps.get(r)?;
                    Some(Step::of(&run.stir, p.k, run.slot, p.layers, p.columns))
                })
                .collect();
            put(&round, Work::Step(0));
        }
        let splats: Vec<Step> = (plan.splats.iter())
            .map(|(s, stir)| Step::whole(*s, stir))
            .collect();
        put(&splats, Work::Splat(0));
        if dispatches.is_empty() {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(&blocks);
        if self.rounds.size() < bytes.len() as u64 {
            let blocks = (bytes.len() as u64 / ROUND_BYTES).next_power_of_two();
            self.rounds = rounds_buffer(device, blocks);
            self.bind = None;
        }
        queue.write_buffer(&self.rounds, 0, bytes);
        let bind = self.bind.get_or_insert_with(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("jodeldiplom dough"),
                layout: &self.layout,
                entries: &[
                    // The strips and the grids: the same buffer in two
                    // ranges that never meet.
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.dye,
                            offset: 0,
                            size: wgpu::BufferSize::new(GRID_BASE as u64 * CELL),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.dye,
                            offset: GRID_BASE as u64 * CELL,
                            size: wgpu::BufferSize::new(DYE_BYTES - GRID_BASE as u64 * CELL),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.bits.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.rounds,
                            offset: 0,
                            size: wgpu::BufferSize::new(ROUND_BYTES),
                        }),
                    },
                ],
            })
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("jodeldiplom dough"),
            timestamp_writes: stamps,
        });
        for (offset, words, work) in dispatches {
            pass.set_bind_group(0, &*bind, &[offset as u32]);
            let (pipeline, groups) = match work {
                Work::Start => (&self.start, (DYE_S / 16, DYE_T / 4)),
                Work::Step(along) => (&self.step, (along.div_ceil(16), DYE_T / 4)),
                Work::Clear => (&self.clear, (GRID_CELLS.div_ceil(64), 1)),
                Work::Splat(most) => (&self.splat, (most.div_ceil(64), 1)),
            };
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(groups.0, groups.1, words);
        }
    }

    /// A word's strip as `worked` says it is now, read back from the GPU
    /// (for the tests and the tools): each cell's share of the pushed
    /// dough, row by row across, each row [`DYE_S`] cells along.
    pub fn read(
        &self,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        worked: &Worked,
    ) -> Vec<f32> {
        let cells = u64::from(DYE_S * DYE_T);
        let from = (u64::from(worked.slot) * 3 + u64::from(worked.layer)) * cells * CELL;
        let back = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("jodeldiplom dough read"),
            size: cells * CELL,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.dye, from, &back, 0, cells * CELL);
        queue.submit([encoder.finish()]);
        let slice = back.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if !matches!(rx.recv(), Ok(Ok(()))) {
            return Vec::new();
        }
        let mapped = slice.get_mapped_range().expect("read back");
        bytemuck::cast_slice::<u8, f32>(&mapped).to_vec()
    }
}

/// A storage buffer of the kneading's, `size` bytes.
fn storage(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("jodeldiplom dough"),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// The rounds' buffer, for `blocks` rounds.
fn rounds_buffer(device: &wgpu::Device, blocks: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("jodeldiplom dough rounds"),
        size: blocks.max(1) * ROUND_BYTES,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(seed: u32, progress: f32) -> Stir {
        Stir {
            seed,
            length: 20.0,
            quality: 0.8,
            progress,
            seek: 0,
        }
    }

    /// The steps a plan runs for the word at `i`.
    fn steps(plan: &Plan, slot: u32) -> Vec<u32> {
        (plan.runs.iter())
            .filter(|r| r.slot == slot)
            .flat_map(|r| r.steps.iter().map(|s| s.k))
            .collect()
    }

    /// An unsung word takes no slot; sung, it takes one, is started and
    /// stepped from the first step to where it is sung, then each frame
    /// from where it was; the layers alternate with every step that
    /// changes cells, and the slot's layer is the last written.
    #[test]
    fn a_word_is_started_once_and_stepped_on() {
        let mut slots = Slots::default();
        let plan = slots.plan(&[(1, word(5, 0.0))]);
        assert_eq!(plan.worked, vec![None]);
        assert!(plan.starts.is_empty() && plan.runs.is_empty() && plan.splats.is_empty());
        let plan = slots.plan(&[(1, word(5, 0.3))]);
        let at = plan.worked[0].expect("a slot");
        assert_eq!(plan.starts.len(), 1);
        let first = steps(&plan, at.slot);
        assert_eq!(first, (1..=word(5, 0.3).step()).collect::<Vec<_>>());
        let run = &plan.runs[0];
        for pair in run.steps.windows(2) {
            assert_eq!(
                pair[1].layers.0, pair[0].layers.1,
                "a step reads what the one before wrote"
            );
        }
        assert_eq!(at.layer, run.steps.last().unwrap().layers.1);
        let plan = slots.plan(&[(1, word(5, 0.32))]);
        assert!(plan.starts.is_empty());
        let next = steps(&plan, at.slot);
        assert_eq!(next.first(), Some(&(first.last().unwrap() + 1)));
        assert_eq!(plan.worked[0].unwrap().slot, at.slot);
    }

    /// The length a word was first given stays: drawn a little longer or
    /// shorter (a lane scrolling, a resize), it is neither started over
    /// nor stirred at the new length.
    #[test]
    fn a_word_keeps_its_first_length() {
        let mut slots = Slots::default();
        slots.plan(&[(1, word(5, 0.3))]);
        let moved = Stir {
            length: 20.000_002,
            progress: 0.31,
            ..word(5, 0.3)
        };
        let plan = slots.plan(&[(1, moved)]);
        assert!(plan.starts.is_empty());
        assert_eq!(plan.worked[0].unwrap().length, 20.0);
        let wider = Stir {
            length: 31.0,
            ..moved
        };
        let plan = slots.plan(&[(1, wider)]);
        assert!(plan.starts.is_empty() && plan.worked[0].unwrap().length == 20.0);
    }

    /// A step back of a few steps holds the word where it is; a seek, or a
    /// step back further, starts it over (and runs it up to where it is
    /// sung at once); another seed too.
    #[test]
    fn a_word_is_started_over_only_on_a_rewind() {
        let mut slots = Slots::default();
        slots.plan(&[(1, word(5, 0.5))]);
        let n = word(5, 0.5).steps() as f32;
        let wobble = word(5, 0.5 - 2.0 / n);
        let plan = slots.plan(&[(1, wobble)]);
        assert!(plan.starts.is_empty() && plan.runs.is_empty());
        let back = word(5, 0.2);
        let plan = slots.plan(&[(1, back)]);
        assert_eq!(plan.starts.len(), 1);
        assert_eq!(
            steps(&plan, plan.worked[0].unwrap().slot).len() as u32,
            back.step()
        );
        let sought = Stir { seek: 1, ..back };
        assert_eq!(slots.plan(&[(1, sought)]).starts.len(), 1);
        let other = Stir { seed: 6, ..sought };
        assert_eq!(slots.plan(&[(1, other)]).starts.len(), 1);
        assert!(slots.plan(&[(1, other)]).starts.is_empty());
    }

    /// The quality given is the one each step this frame is stirred with.
    #[test]
    fn the_steps_take_the_quality_given() {
        let mut slots = Slots::default();
        slots.plan(&[(1, word(5, 0.3))]);
        let shaky = Stir {
            quality: 0.1,
            ..word(5, 0.4)
        };
        let plan = slots.plan(&[(1, shaky)]);
        assert_eq!(plan.runs[0].stir.quality, 0.1);
    }

    /// Past the slots, the least recently drawn word gives its slot to a
    /// new one (and is started over when it comes back); a word drawn this
    /// frame never does: past every slot, a word is drawn unsung and said.
    #[test]
    fn the_slots_go_to_the_words_drawn_last() {
        let mut slots = Slots::default();
        let all: Vec<(u64, Stir)> = (0..u64::from(SLOTS)).map(|k| (k, word(1, 0.3))).collect();
        let plan = slots.plan(&all);
        assert!(plan.worked.iter().all(Option::is_some));
        // Word 0 unseen this frame, the rest seen: a new word takes 0's slot.
        let mut later: Vec<(u64, Stir)> = all[1..].to_vec();
        later.push((99, word(1, 0.3)));
        let plan = slots.plan(&later);
        assert_eq!(plan.crowded, 0);
        let taken = plan.worked.last().unwrap().unwrap().slot;
        let plan = slots.plan(&[(0, word(1, 0.31))]);
        assert_eq!(plan.starts.len(), 1, "evicted, started over");
        assert_eq!(plan.worked[0].unwrap().slot, taken);
        let mut crowd = all.clone();
        crowd.push((200, word(1, 0.3)));
        let plan = slots.plan(&crowd);
        assert_eq!(plan.crowded, 1);
        assert_eq!(plan.worked.iter().filter(|w| w.is_none()).count(), 1);
    }

    /// A step's columns cover the push's reach ahead of the source and what
    /// the step before changed behind it, within the strip.
    #[test]
    fn a_step_covers_what_it_and_the_one_before_change() {
        let stir = word(7, 0.0);
        let (first, n) = columns(&stir.at(1), stir.strip()).expect("the first step");
        assert_eq!(first, 0);
        assert!(n > 0);
        let k = stir.steps() / 2;
        let at = stir.at(k);
        let (first, n) = columns(&at, stir.strip()).expect("mid-word");
        let ds = stir.strip() / DYE_S as f32;
        assert!(first + n <= DYE_S);
        assert!((first as f32) * ds <= at.twice - FOLD_TO * ZONE);
        assert!(((first + n) as f32) * ds >= at.source[0] + REACH);
        let step = Step::of(&stir, k, 3, (0, 1), (first, n));
        assert_eq!((step.slot, step.src_layer, step.dst_layer), (3, 0, 1));
        assert_eq!(step.sx, at.source[0]);
    }

    /// The step lies where the shader reads it: a whole number of its
    /// fields, each named in `struct Step` in its order.
    #[test]
    fn the_step_lies_where_the_shader_reads_it() {
        assert_eq!(std::mem::size_of::<Step>(), 128);
        let source = include_str!("knead.wgsl");
        let declared: Vec<&str> = (source.lines())
            .skip_while(|l| !l.starts_with("struct Step"))
            .skip(1)
            .take_while(|l| !l.starts_with('}'))
            .map(|l| l.trim().split(':').next().unwrap_or(""))
            .collect();
        let want = [
            "slot",
            "src_layer",
            "dst_layer",
            "first",
            "columns",
            "seed",
            "specks",
            "chips",
            "long",
            "progress",
            "quality",
            "flux",
            "sx",
            "sy",
            "was_x",
            "drag",
            "was_y",
            "w1",
            "w2",
            "p1",
            "p2",
            "mean",
            "edge_a",
            "edge_b",
            "fold0_len",
            "fold0_phase",
            "fold1_len",
            "fold1_phase",
            "pad0",
            "pad1",
            "pad2",
            "pad3",
        ];
        assert_eq!(declared, want);
    }
}
