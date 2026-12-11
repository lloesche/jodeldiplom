# jodel-gpu

The player's networks on the GPU, through `wgpu` (Vulkan on Windows and
Linux, Metal on the Mac; no DirectX, WebGPU or GLES), each giving what
its CPU version gives to within rounding: the stem separator and the
beat network of
[`jodel-rhythm`](../rhythm) (`GpuSeparator`, `GpuNetwork`), the speech
model and the speech recogniser of [`jodel-lyrics`](../lyrics)
(`GpuSpeech`, `GpuAsr`), the story scenes' depth (`GpuDepth`),
karaoke story mode's language model (`Gemma`,
Gemma 4 E4B's text decoder) and the story's pictures (FLUX.2 [klein] 4B:
`image::TextEncoder`, `image::Drawer`). Gemma 4 E4B's vision tower, which
once looked at the songs' covers, is retired: setup removes its file
(`story/mmproj-BF16.gguf`). Each is a program of kernels on
one bind group layout, its dispatches planned on the processor and run
in short submissions
(`src/engine/`: the program, its buffers, parameters and bind groups;
every matrix multiply as a `Mul`, what it reads and writes and what becomes
of the products; the separator, the beat network and the speech model keep
a plan per input size there).

A device can be lost: a driver reset, a GPU unplugged or switched. Every
network is held as a `Kept`: set up again on its next use, a chunk or
piece under way when it happened run again on the new one, and a setup
that failed tried again a while later (30 s, doubled after each failure
in a row up to half an hour). The process keeps the separators
(`GpuSeparator::shared()` and `background()`) and the beat network
(`GpuNetwork::shared()`) so; the player keeps the others (`GpuSpeech`,
`GpuAsr`, `GpuDepth`, `Gemma`, the picture model's parts), each saying
when its device is lost (`OnDevice::lost`). The vision network's device
and the one the picture model's parts share are set up again the same way
(`engine::SharedDevice`).

## Rules for kernels: they must hold on Apple's GPUs too

Every kernel runs on Vulkan (NVIDIA, AMD, Intel) and on Metal (Apple
silicon), and Metal is stricter in ways an NVIDIA card never shows. On
2026-11-27 Gemma wrote nothing on an M4 Max (every token's logits NaN, so
every story there failed) and klein drew wrong pictures, while every test
passed on Windows. These are the rules that came out of it; an
optimisation must keep them, however much faster the other way looks on
the 5080.

1. **Never write one lane of a vector that another invocation also
   writes.** On Apple's GPUs a store to one lane of a `vec4` (or `vec2`)
   may be done as a read-modify-write of the whole vector, so two
   invocations writing different lanes of the same vector at once lose
   each other's values. This holds in workgroup memory *and* in storage
   buffers. Found in Gemma's flash attention (its key/value tile written a
   lane an invocation; the step's per-head weights, largest score, total
   and fade, a head an invocation) and in klein (its output buffer `dst`
   as `array<vec4<f32>>` written a value at a time by `dst_put`, and the
   plain matrix multiply's tiles). The fix everywhere: the shared array or
   the buffer is `f32`s, written a whole value an invocation, read four at
   a time into a `vec4` where that is what the maths wants
   (`flash4`, `step_p4`, `gemm_a4`, `dst_put4`). A vector written whole by
   one invocation is fine. `scripts/check-rules.sh` fails on a store into
   a vector's lane by index (`a[i][j] = v`, `a[i].x = v`) in any tracked
   `.wgsl` file; the probe's deliberately racy kernels are made as text in
   `gpu/src/probe/lanes.rs`. The probe on the M4 Max lost 75 % of the
   lanes of `vec4`s written so, 50 % of `vec2`s'.
2. **Never feed `tanh` an argument far out of range, and hold `exp`'s
   too.** Metal compiles with fast maths. The probe on the M4 Max (its
   section 4) found its `tanh` NaN for every argument from 88 up (it goes
   through `exp(2x)`: ∞ / ∞), and its `exp` and `exp2` right at every
   huge argument, ±1e30 included (only results below f32's normal range
   flush to 0). GELU's tanh took `x³`, so Gemma's logits were NaN. Use
   the held forms in `common.wgsl` (every program has them): `tanh_held`
   (held to ±10, tanh is ±1 in f32 past ±9.1) and `exp_held`
   (`exp_held4` for a vec4; held to -87 first, exp(-87) = 1.6e-38, so
   what it weighs is gone either way), e.g. against the -1e30 that
   stands for "no score" in an online softmax; an `exp` that can grow
   (SiLU's `exp(-x)`) is held below 87. `exp_held` is a guard for GPUs
   not yet probed, whose fast `exp` may not meet its limits as the M4
   Max's does. On Vulkan they give the same numbers as before.
3. **A change to a kernel is tested on the Mac before it lands.** The
   kernel tests (`cargo test --release -p jodel-gpu --lib`) hold every
   kernel to a processor reference on whatever GPU runs them; on Windows
   they say nothing about Metal. Run them on the Mac too, and the end to
   end checks there (`--example gemma`, a story), before saying a GPU
   change works. A plan that is token for token the same as before on
   Windows is not evidence about the Mac.
4. **A buffer read as vectors holds whole vectors.** A binding of
   `array<vec4<f32>>` is as long as the whole vectors in it, so a buffer
   of 777 f32s is 194 vectors and value 776 lies past its end. `wgpu`
   clamps an index past the end to the last element on Metal, for reads
   *and writes*: the probe on the M4 Max (its section 3) read every index
   past the end of an `array<f32>` or `array<vec4<f32>>` as the last
   element (value 776 read as value 772), and a write past the end wrote
   the last element, so it silently overwrites real data. On the 5080
   (Vulkan) the same reads gave 0 and the writes were dropped. klein's
   buffers are rounded up to whole vectors (`whole_vectors`), and their
   sizes are counted so too; a network that reads its buffers as vectors
   does the same, and no kernel writes past its binding's end.
5. **The Mac runs the plain paths, but for the shared multiply and attention.**
   Metal through `wgpu` has experimental cooperative matrices of 8 × 8
   only (f32, f16 → f16 and f16 → f32), and the probe on the M4 Max found
   their products right (section 8); unlike NVIDIA's they raise no
   ceiling there (f16 → f32 at 13.0 TFLOP/s, plain f32 multiply-adds at
   12.1), but they read far less workgroup memory a multiply-add. klein's
   tensor-core multiply (`gemm/`, shared with the vision network) is
   written on tiles of 16 × 16 (`gemm/coop.wgsl`), each four 8 × 8
   matrices there (`coop8.wgsl`)
   and one 16 × 16 on the 5080 (`coop16.wgsl`), so the 5080's tests
   check all of its code but those few loads, stores and products; on
   the M4 Max it took 9.9 s of a picture where the f32 one took 25.7.
   Its tensor-core attention, built the same way, took 334 s of a 350 s
   picture there (3.3 s a dispatch: each subgroup held 16 rows, its
   queries and sums as 32 matrices each) and its test's output was
   wrong. Apple's attention is a kernel of its own
   (`attention/attention8.wgsl`, `attention::Flash`, shared with the
   vision network like the other attention kernels), shaped as MLX's: 8 rows a subgroup, their sums
   16 matrices, the queries in workgroup memory, and only the loads and
   stores the probe found right on the M4 Max (section 8: A by rows, B
   and C by columns, every 8 × 8 tile); it is right there and took 8.1 s
   of a picture where the f32 attention took 15.0. `image/tests.rs` holds it
   to the processor on a GPU with 8 × 8 matrices, and on one with 16 ×
   16 ones through its matrices written out on f32s
   (`matrix8_emulated.wgsl`; on the M4 Max that never finished).
   The vision network takes the same multiply and attention with
   `Precision::Fast` (its attention only where klein's check trusts it).
   Everything else is the plain path on an Apple GPU too: klein's and the
   vision network's other kernels and `Precision::Full`, and Gemma's f32
   path (`Full`). An
   optimisation made only to the fast (tensor-core, int8) paths does
   nothing for them, and one that breaks the plain paths breaks the Mac
   while the 5080's tests stay green.
6. **Workgroup memory is not zeroed: write it before reading it.** WGSL
   zeroes a kernel's workgroup memory at the start of each workgroup by
   default, and on Metal that costs time for every workgroup a dispatch
   runs: the probe on the M4 Max (section 9) measured 1,878 µs for a
   dispatch of 1024 workgroups of 16 KB (about 1.8 µs a workgroup),
   against 5.6 µs without the zeroing; for Gemma's 16 KB `staged` that
   was about 0.3 ms a dispatch (its residual, quant and join took three
   quarters of the GPU's time, and the Mac decoded at 10 tokens a
   second; without the zeroing, 48). No
   program's pipelines zero it (`engine::Program`), so every kernel
   writes every place of its workgroup memory that it reads before
   reading it (a tile's places past the edge written as 0, or never
   read: its loop bounded to the places written; a reduction reads only
   the places its invocations wrote), in every case: edges, partial
   tiles, idle invocations. A new kernel is checked against this before
   it lands. The profile (`JODEL_GEMMA_PROFILE=1` with
   `--example gemma`) shows a kernel that is slow out of proportion to
   its work: compare its time a call on the Mac with the 5080's.
7. **A kernel change for a new GPU starts with the probe's report**
   ([below](#the-probe-what-a-gpu-really-does)). Run the probe there
   first and choose kernels from what it measured, not from what the
   adapter claims or what the 5080 does: its summary says whether lane
   writes race, whether an index past a binding's end reads the last
   element, whether `exp`/`exp2`/`tanh` miss their limits or WGSL's
   bound, whether `dot4I8Packed` is native, and which path Gemma takes;
   its throughput section what zeroing workgroup memory costs. A
   finding is quoted from the report as `section: line` with the GPU and
   backend from its first line, for example `RTX 5080 (Vulkan), 2. Lane
   writes: workgroup vec4<f32> neighbours v[j][l] = x  0 of 2097152`; a
   rule made from a finding names the probe's section.

## The probe: what a GPU really does

`jodel_gpu::probe::run()` runs small compute kernels on the GPU every
network here uses (`chosen`, the same device choice) and returns a
`Report` of what it *measured*, with the adapter's claims beside it
where there are both; its `Display` is the readable report, and its
summary (`lane_writes_race`, `out_of_bounds_clamps`,
`fast_maths_breaks`, `dot4_native`) is for choosing kernels per GPU. A
probe a GPU cannot run says "not supported" and why (no `SHADER_F16`, no
`SUBGROUP`), one that fails says how, and the others go on. It takes
about two seconds on the 5080.

```
cargo run --release -p jodel-gpu --example probe            # writes gpu-probe.txt here (ignored by git)
cargo run --release -p jodel-gpu --example probe -- out.txt
```

Its sections:

1. **Identity**: the adapter, backend and driver; the limits that
   matter (largest buffer and storage binding, workgroup storage,
   invocations, the subgroup sizes claimed); the features (`SHADER_F16`,
   `SUBGROUP`, cooperative matrices and their tiles, timestamp queries)
   and how naga writes `dot4I8Packed` on this backend.
2. **Lane writes**: each invocation writes one lane of a `vec4<f32>`,
   `vec2<f32>` or `vec4<u32>` whose other lanes other invocations write
   (neighbours, or a workgroup's vectors apart in other subgroups: 64 for
   a `vec4`, 128 for a `vec2`), by index and by name, in workgroup memory
   and in a storage buffer, over 2 million lanes a case; and the rules'
   way (`f32`s written whole) as the control. Its
   kernels are made as text in `probe/lanes.rs`, not a `.wgsl` file, so
   `scripts/check-rules.sh` holds every project kernel to rule 1 without
   an exception for them.
3. **Out of bounds**: what a read past a binding's end gives (zero, the
   last element, the bytes really there) for `array<f32>` and
   `array<vec4<f32>>`, the binding 777 words of a larger buffer or a
   buffer of 777 words whole; and whether a write past it is dropped or
   lands on the last element (rule 4).
4. **Maths at the edges**: `exp`, `exp2` and `tanh` at ±1e30, ±1e4,
   ±100, ±89, ±88 and ±10 (and the held `exp_held`, `tanh_held`, taken
   from `common.wgsl`, at ±1e30 and ±100), an online softmax's
   `exp(a - b)` against -1e30, `log` at 0 and below, infinities and NaN
   through arithmetic, `min`/`max`/`clamp`/`select` with NaN, division
   by zero, denormals; each against IEEE's value, the `exp`s within
   WGSL's 3 + 2|x| ulps. The inputs come from a buffer, so nothing is
   folded.
5. **f32 accuracy**: the largest error (ulps and absolute) of `exp`,
   `exp2`, `tanh`, `log`, `sqrt`, `inverseSqrt`, `sin`, `cos`, `pow` over
   ranges against the processor's f64, beside what WGSL allows.
6. **f16**: the range's edges, overflow and subnormals, accuracy in f16
   ulps, and an `array<f16>` written a value an invocation.
7. **Subgroups**: the size measured, and `subgroupAdd`, the exclusive
   sum, shuffle, broadcast, ballot and a sum in a branch checked.
8. **Fast-path features**: `dot4I8Packed`/`dot4U8Packed` checked and
   timed against the bytes unpacked by hand (native or emulated); each
   square cooperative matrix tile of 8 or 16 in f16 or f32 the adapter
   lists multiplied, and timed where one subgroup size was measured (a
   workgroup is a subgroup; the other tiles say they were not tried, a
   tile not timed says why); each of its loads (A, B, C) and its store
   by rows (`coopLoadT`, `coopStoreT`) checked in a product of its own
   against the processor's, its output first filled with a sentinel, so
   a kernel that never wrote (a fault, a timeout) says so instead of
   reading as zeros; which path Gemma takes here (`llm::q8_on`)
   and what its fast path would gain.
9. **Throughput**: f32 and f16 multiply-adds, the packed dot, workgroup
   memory, device memory read, written and copied (256 MB), and what
   wgpu's zeroing of a 16 KB `var<workgroup>` costs a dispatch of 1024
   workgroups (`zero_initialize_workgroup_memory` on and off: rule 6).
10. **Barriers and atomics**: message passing across `workgroupBarrier`
    and `storageBarrier`, a flag set by an atomic, `atomicAdd` counts.

## The stem separator

```rust
use jodel_gpu::GpuSeparator;
use jodel_rhythm::stems;

if let Some(gpu) = GpuSeparator::shared() {
    let parts = stems::parts(gpu, &left, &right)?; // stereo at 44.1 kHz
}
```

`GpuSeparator::shared()` sets the separator up on the best adapter on
first use (a high-performance one preferred, a software renderer refused)
and is `None` without one, or while setting it up fails. `report()` says why, as
lines for a diagnostic (the player's `--diag`): every adapter `wgpu` sees
with the limits the separator needs (on Vulkan the driver's own storage
binding beside `wgpu`'s), the one it would
use, whether it sets up there (or the error), how long a 6 s chunk
takes, and how that splits (its profile: five whole chunks
in a row, the upload and the readback, and each kernel's GPU time, also
by its workgroups, from `jodel_gpu::profile`). It runs the same network on the same weights as the
built-in CPU separator, packed from it as it holds them
(`CpuSeparator::visit`: the layers input × output) with its sizes
(`jodel_rhythm::stems::{DIM, HIDDEN, HEADS, …}`): the weights go up once
(72 MB), and a chunk runs entirely on the GPU, as
one list of dispatches of five kernels (`src/shared.wgsl`, the kernels the
separator, the beat network, the speech model and the recogniser share,
and `src/separator.wgsl`, its attention):

- `matmul`: tiles of 128 rows × 64 columns through 16 inputs at a time,
  the next 16 loaded while these are multiplied, each invocation keeping
  8 × 4 outputs in eight vectors, with a bias and adding to its output
  where asked; the tiles hold vectors, so a step reads three for 32
  multiply-adds. Each output's products are added in the order of its
  inputs, as the 64 × 64 tiles before it did, so it gives the same
  numbers. The feed-forward's gate and up are one matrix, their columns
  in pairs, and the multiply writes each pair's gated GELU (the beat
  network and the speech model use it too);
- `rmsnorm` (a row 32 invocations, neighbours reading neighbouring
  values), `rope` (rotary positions over split halves, from a table) and
  `transpose` (between the frame-major and band-major grids; the beat
  network's too);
- `attention`: 8 query heads on 4 key/value heads of 32, an online
  softmax over tiles of 64 keys, so the scores are never stored; four
  keys' scores at a time, then taken in in their order.

The loops over a head's vectors and a tile's steps are written out, and
no array is indexed in a loop: the loops wgpu writes for Metal are not
always unrolled by Apple's compiler, and such an array may then be kept
in memory rather than registers (attention took 14 times as long on an
M4 Max as on an RTX 5080 that way, where three times is the difference
in compute).

The chunk's STFT goes up and its masks come back; the transforms stay
on the CPU. On an RTX 5080 a four-minute track takes about 3.7 s of GPU
time (4.4 s from its samples to its stems; 6 s before the tiles of 128
× 64, the gated multiply and the norms of 32 invocations a row,
November 2026).

## Sharing the GPU with the window

A run as one submission keeps the GPU until it is done, and a window
drawing on the same GPU waits for it: a stutter every chunk. So every
network here (the separator, the beat network, the speech models) goes in
submissions of about 5 ms of GPU time each, their size learned as they
run (`pace`), and other work on the GPU gets in between.

How a submission is sized (`pace::cost`):
- Each dispatch carries its estimated GPU time, made with it by its plan
  (`engine::Op::cost`): klein's and Gemma's plans reckon a multiply's or
  an attention's FLOPs at their path's measured rate, a norm's or a
  copy's values at the GPU's bandwidth, and 10 µs more for each dispatch
  (the bandwidths and the 10 µs are guesses). The other networks make no
  estimate, and each of their dispatches counts as a piece.
- The two kinds of estimate (`pace::Bound`: the arithmetic, and the
  values moved) are corrected on their own. For each, a pace learns the
  estimated seconds that fill a piece of GPU time: halfway from what it
  had towards what the last submission's time says, in whole dispatches
  of that submission's, at most twice the more of what it had and what
  that submission held. A submission takes dispatches while they fit a
  piece by those, one whole step at least.
- A run's first submission is one dispatch (one whole step of the
  recogniser's), and so is the next, made before the first is learned
  from. For a network that makes no estimate this is the count of
  dispatches as it was learned before (one, one, two, four, then towards
  a piece), submission for submission.
- The cap bounds how fast the estimates of a submission grow, not its
  time: after a submission whose estimates were too high, one of
  dispatches whose estimates are too low takes twice a piece times how
  far their errors are apart. So the kinds are corrected apart, and a
  check holds klein's and Gemma's plans to two pieces a submission with
  the values moved three times their estimate and the start of a
  dispatch twice its own (`pace::within_two_pieces`). A dispatch far
  slower than its estimate adds its excess to its submission, on top of
  up to two pieces: nothing sizes it before its time is known.

On the 5080, about 5 s into klein's steady work, a dozen dispatches take
40 to 190 ms for about 1.2 s (estimated at 1 to 10 ms); no pace sizes
them, and the window misses about five frames of 24 ms in a row there
(`docs/todo.md`).

Why: counted in dispatches, a few cheap ones were followed by twice as
many costly ones, made before the one that would shrink them was
settled, and submissions in klein's plan on the f32 path took up to 10.6
pieces. An eighth of the run in the first submission, as it was before
that, put some 3 s of klein's first picture on the M4 Max in one
submission (Gemma's first words 0.8 s), with the window's frames behind
it. A first submission of half a piece by the estimates held the 5080
past the system's 2 s and lost the device, with the picture's 8 × 8
attention written out (emulated) there.

The next submission is made while the last one runs (that one waited for
then), so the GPU never waits for the processor between them. The
recogniser's decoder steps are never split (`Recorded::whole`): a
submission is whole steps, one at least, so a step costs one submission
and one wait at most; where a step takes longer than 5 ms, the window
waits for it.
The language model's steps, about 21 ms on an M4 Max, may be split. A
run left running (a decoding model makes its next run before it reads
the last) learns from its time, which starts where the run before it,
timed so, was found done, only where no submission made after it was
waited for before it was finished: the caller's waits on the next run
come first, and its own wait then says nothing of its time
(`pace::Track`). What a run left running
reads back is read once its own last submission is done
(`device::read_after`), not once everything sent is: the next run, made
while it ran, stays on the GPU while the processor reads (before, each
read drained the queue, a round trip a read that no tally counted).

Background work gives way to the window: `GpuSeparator::background()` (a
separator of its own, so the analyses never wait for the stems of the
track playing nor hold them up; the shared one where a second does not
fit), `GpuNetwork`, `GpuSpeech`, `GpuAsr`, Gemma and klein. The window
tells the pace of each tick (`pace::tick(Tick)`): whether it missed a
refresh, how long after the tick before it came, whether something on it
moves at a frame rate, and whether a dropped frame hurts there (the
transition while music plays). It gives way in three steps, the cheapest
first. While something moves, background work keeps one piece's worth on
the GPU at most: submissions of half a piece, the next made while the last
runs, so a frame queues behind one piece at most and the GPU never waits
for the processor (waiting for each before making the next, as the pace
did while anything moved, cost klein 5 to 39 % on the 5080 beside other
agents' builds: each wait's wake-up left the GPU idle); no rests. While
the window is starved, two missed refreshes within a second, each while a
background submission was on the GPU or was made or found done within
that frame (a model's weights going up included), its pieces shrink
(a miss behind a submission more than twice its piece is told but not
counted: that is one dispatch, or one batch of weights, no pace splits,
and neither smaller pieces nor rests would shorten it; on the 5080 the
dispatches slowed some 5 s into klein's work (above) and the uploads of
60 ms were all the misses, and counting them rested klein 27 to 80 %
longer), from 5 ms by 40 % a step to 1.5 ms. Only once they are the
smallest does it keep one submission on the GPU at most (each waited
for before the next is made, the next recorded meanwhile) and rest after
each, keeping to a share of the time that falls by 40 % a step: to 50 %
at least, 10 % where a dropped frame hurts.
Five seconds after the last starving, each second of ticks on time gives
a step back (the share first, then the pieces). A tick misses a refresh
when it comes a whole interval late (three quarters of one more than due,
for the timers' jitter): on the M4 Max the window's main thread waited in
`nextDrawable` while stories were made, and iced gets and presents the
frames, so that wait is not timed itself; it shows as the next tick coming
late (`gui::paint`'s `Lateness`: the refresh's interval the shortest gap
between refresh ticks lately, a timer's its own). A tick a quarter late,
as the pace counted before, is no frame anyone sees dropped: counting
those, the Shader tab's 7 to 14 a second on the M4 Max held background
work at 10 to 40 % of the time, and the fan spun down. Elsewhere
background work runs flat out. A background job can be stopped between
two submissions (`pace::Cut`: Karaoke mode taking the card,
`player/src/work/stages`): its next submission is refused
(`pace::INTERRUPTED`), and so is one of a thread the job started, which
takes its cut along (`Cut::current`; the stems' masks and the beat
network's pieces, made on the analysis's own threads, run under it:
`GpuSeparator::for_job`, `GpuNetwork::for_job`), and the beat network
says so (`NetRunner::stopped`: the pieces left are not run on the
processor instead). No model is set up for a job cut (`Kept`: refused
before anything goes up, and that stands as no failure); a model's
weights going up for a job not cut are never refused, so none is left
half loaded. A submission counts as on the GPU until it is found done
or dropped (`OnGpu`: a run that ended on an error or a refusal leaves
none counted). Karaoke mode letting go of the card withdraws a cut not
refused yet (`Cut::withdraw`). A model's weights go up the same way
(`pace::Uploading`): in batches of about 5 ms of the GPU's copying (32 MB
to start, then learned, 4 to 256 MB; a large tensor written in parts),
each sent and waited for, a background thread's giving way between them
and counting as its work running, so that a window starved while a model
loads (on the M4 Max, as while klein draws) is told and given way to. A
batch's writes wait in one staging buffer, one after another, the buffer
as large as the batches or what the upload is left to write, whichever
is less (`wgpu` fills a buffer mapped as it is made with zeros on the
processor, so a constants' few KB stage in a few KB, not 32 MB), kept
from batch to batch of an upload (not past it: no footprint counts it),
and copied from there to their buffers when the batch is sent: `wgpu`'s
own writes stage each in a new buffer, fresh memory every time (some
13 GB of it for the story's models). A matrix made of several tensors'
rows (klein's and the text encoder's stacked and paired ones) goes up a
run of rows at a time from the checkpoint, not copied into one first.
The checkpoints are not read into memory either: `SafeTensors::open`,
`Gguf::open` and the recogniser's `PackedModel::open` map the file
(`jodel_tensors::Bytes`), so a tensor's bytes are the file's pages (from
the system's file cache, nothing zeroed, and dropped again under
pressure), copied from there straight into the staging buffer (the
recogniser's into its own tensors); the file is mapped only while the
model loads. Only what is laid out anew on the processor takes fresh
memory: Gemma's gates and ups in pairs and its tables cut in slices (a
tensor at a time), klein's convolutions padded, the matrices its house
style changes (each merged as it goes up, its bytes let go once written:
one at a time), the depth network's weights packed as f32s. The price: a disk read error under a load's
mapping ends the process (`jodel_tensors::Bytes`' docs).
Every model's weights go so: Gemma's, klein's transformer, text encoder
and autoencoder, the recogniser's, the depth network's, the
separator's, the beat network's and the speech model's (no tensor is
written to the GPU another way, and none is converted there at load).
And the buffers a plan, a context or a network's room is made with are
zeroed the same way (`Program::room`: the buffers made, those not
written zeroed, then the writes put up, in one paced upload) before
their first use, where
wgpu would zero each one not written yet all at once in the submission
that first uses it (Gemma's context is gigabytes on a large card).

A single dispatch cannot be cut by the pace, so the long ones are cut
where they are planned, to a piece's worth at their path's rate:
- klein's multiplies and attention (`image::plan`). A multiply's columns
  are counted in whole tiles of 128, so the decoder's last convolution,
  to 3 channels, is cut too: it was one dispatch of some 28 ms at a
  picture's end on the M4 Max.
- Gemma's prompt (`llm::plan`): its matrix multiplies by rows of tiles
  (on the f32 path a chunk's gates and ups, some 54 GFLOP, 12 ms on the
  M4 Max; the 8-bit path's are short enough), and its attention by keys
  on either path. Every block of queries takes every span (`flash`'s
  `tile0` and `tiles`), its sums carried in `H` from one span to the
  next, bit for bit those of one dispatch. Fewer blocks would not cut
  it: each workgroup walks its keys one tile after another, so the
  slices of fewer blocks it had took as long, the global layers' deep in
  a story's prompt 37 to 60 ms on the M4 Max.

The cuts come from the rates written in the plans, so the pace's
corrections size the submissions but not a single dispatch: on a GPU
slower than the one a path's rates were measured on, its slices are as
much longer (`docs/todo.md`).

`GpuSeparator::shared()` never rests, and while it has work on the GPU
background work waits before each submission (a second at most at a
time), so one network is on the GPU at once.
`pace::report()` says how it went (refreshes missed while background
work was on the GPU, those that found the window starved, rests, time
waited, the share and the pieces' size now); `pace::working()` whether
background work runs (the window caps its frames then);
`GpuSeparator::tally()`, `GpuNetwork::tally()` and `GpuAsr::hearing()`
what each network's GPU work cost (submissions and the processor's time
recording them, waits for the GPU and their time, rests, time held back),
for the trace to tell each job's.

`jodel_gpu::profile` times the GPU's work for profiles (timestamp queries,
where the adapter has them): each kernel's dispatches, or each submission
as a whole; `examples/gpu_profile.rs` runs every network on a song so and
prints the wall time, the tally and each kernel's GPU time. A dispatch is
timed from where its pass starts to where the next one starts (some
drivers stamp a pass's end as soon as its work has started), and the
typical time leaves out dispatches that waited for other work on the
GPU (the median of a kernel's dispatches of the same size).
`pace::background()` marks a thread as one doing background work, and
`GpuSeparator::for_this_thread()` picks the background separator there
(the shared one elsewhere).

## The beat network

`GpuNetwork` runs the Beat This! network of `jodel_rhythm::net` with the
same built-in weights, packed from the CPU network as it holds them
(`Network::visit`); it is a `jodel_rhythm::net::NetRunner`, so
`Analyzer::run_network_on(GpuNetwork::shared()?)` has the analysis run
each 30 s piece's layers here, and only the two logits per frame come
back (a piece it fails on runs on the processor, and the analysis says
how many did and why: `Evidence::network_fell_back`). A piece is one list of
dispatches: the spectrogram in, the stem's convolution as patches
through `matmul`, the three front-end blocks (attention and feed-forward
across the bands of each frame, then across the frames of each band, a
convolution halving the bands), the projection, six transformer layers,
the final RMSNorm and the head. It uses `matmul`, `rmsnorm`, `rope`,
`transpose` and `gelu_in_place` from `src/shared.wgsl` in the network's
modes (RMSNorm as `x·√d/|x|`, neighbouring values rotated together) and
its own kernels in `src/net.wgsl`: the spectrogram in, the patches, a
per-channel scale and shift with GELU, the flattening, and attention with
a sigmoid gate per head (heads of 32, written out as above). On an RTX
5080 a 30 s piece takes 11 ms, 40 s of a generated track 0.02 s against
0.8 s on twelve processor threads; the logits agree with the processor's
to 3e-5 and with the authors' PyTorch output to 5e-4.

## The speech recogniser

`GpuAsr` runs `jodel_lyrics::asr`'s Qwen3-ASR, the player's 1.7B (the 0.6B
runs the same way: every width, head and layer count comes from the packed
file, which carries the checkpoint's `config.json` sizes, and the kernels
take them as constants put before their source, `asr::header`), its large
weights quantised (`jodel_lyrics::asr::quant`: groups of 32 along each
output's inputs at 4, 5, 6 or 8 bits, or halves, a half-precision scale and
offset a group, each matrix as the packer chose; at 5 and 6 bits a group
is the 4-bit nibbles and one or two words of each value's high bits, so the
kernels read 4, 5 and 6 bits one way, `qa_level`, the high bits' count in
the flags from bit 10). The kernels take heads of 64 in the encoder and of
128 in the decoder, two query heads on each key and value head (both
models'); anything else is refused when it is set up. The log-mels come
from the processor.
- The encoder runs over the whole voice in one list of dispatches: the
  three convolutions as patches through a 4-bit `qa_matmul` (tiles of
  128 × 64; four pieces of a second at a time), the steps placed with their
  positions, and 18 layers with attention inside windows of 8 s.
- The decoder runs the prompt in one pass, filling a cache of keys and
  values; its attention takes a query in two invocations, each with half
  of the head in registers.
- A matrix of many inputs (the convolutions' output, the feed-forwards'
  down, the decoder's output matrix) is cut in parts of at most 1280
  inputs that workgroups take side by side, their sums added up in their
  order after (`qa_split_sum`): a matrix of few rows has few tiles, and a
  tile through all of its inputs kept a workgroup long. The parts follow
  from the inputs alone, so a row's sums do not depend on the rows with
  it.
- Then it writes a token a step, in five dispatches a layer
  (`fused.wgsl`): the row normed through its queries, key and value
  (`qa_rows`, a few rows through a 4-bit matrix); those normed, turned,
  into the cache and attending in chunks of 128 positions
  (`qa_dec_attend`); the chunks put together through the output matrix and
  added to the row; the row normed through gate and up to their product;
  and that through the down matrix, added to the row. Then the last norm,
  the head (each workgroup's largest logit with it), and the next token
  with its embedding (`qa_argmax_embed`): 143 dispatches a step, where a
  kernel for each step of the arithmetic took 340. Each kernel sums in the
  order those did, so the tokens are theirs. Steps go four at a time
  between reads. The prompt's first tokens are read while the first steps
  run, and a part of a transcript (a piece alone, its tokens many) has each
  read made while the next four steps run: the GPU does not wait for the
  processor to read the tokens and send more, and the steps run one read
  past the end. Pieces heard together (glimpses, a few tokens each) wait
  for each read: four more steps for all of them would cost more.
- The cache keeps each key's values the positions' side by side, so that
  a step's attention reads neighbouring positions in neighbouring
  invocations; the values a position's side by side.
- Pieces of the same length are heard together (`GpuAsr::tokens_of`): a
  voice's 3 s glimpses 16 at a time, the encoder and prompt over all of
  them, then the decoder a row each until every one has ended. A row's
  sums do not depend on the rows with it, so each piece gets the tokens it
  gets alone; one that has not ended in the room the pieces together have
  (49 tokens) is heard again on its own. The parts of a transcript differ
  in length and are heard one at a time.
- The kernels take 24 KB of workgroup memory (`qa_matmul`'s tiles): a GPU
  with only 16 KB has no recogniser.

The voice is heard in parts of at most 30 s, each cut at the quietest moment from 20 s on (jodel_lyrics::asr::parts_of), each on its own. In one pass over minutes the decoder loops (oh oh oh… up to its limit) or stops early. A part's tokens also stop when the last 32 repeat a cycle of four or fewer (loop_start). Each part keeps its start and end.

Each group's scale and offset are fitted by least squares over a spread of scales around its range, as llama.cpp's k-quants do, at every bit count (8 bits too), each column's error weighted by the calibration statistics' mean square of its input. On the 0.6B at 4 bits that halved the words changed against full precision on test clips (52 % to 24 %, most of it the loops of non-English clips). `JODEL_ASR_BITS` (`quant::bits_by`: `6`, or `dec:5,head:4,...` by prefix) packs the research tools' checkpoints at other bits.

The weights go up as one storage buffer, and `wgpu` binds at most 2 GiB on every backend: the 1.7B fits at up to 6 bits (1.78 GB), not at 8 (2.29 GB) nor as halves (4.1 GB), which are refused when it is set up.

The player's pack of the 1.7B (`quant::shipped_bits`): 5 bits, the head (tied to the embeddings, kept once, the embeddings read from it) at 4; 1.49 GB. On the 39 queue songs with the reference Python model's bf16 transcripts, the median word error rate against LRCLIB's text is 17.9 % (bf16 18.8 %; all at 6 bits 18.5 %, all at 4 bits 18.2 % but its German songs' mean 36.8 % against 18.7 %); on 142 of the bake-off's songs 24.0 % (bf16 23.0 %, all at 6 bits 23.5 %, at 5 bits 23.7 %), the songs' differences from bf16 a median of 0 and a mean of -0.5 points (better on 27 songs by more than 2 points, worse on 31). Rounding the decoder's feed-forward or attention to 4 bits tips the 1.7B into writing German singing as English for whole parts (bf16 does that now and then too); the head at 4 bits changes 1 % of the words 6 bits write; the encoder at 4 bits as well (1.45 GB) raised the bake-off's mean by 2.6 points.

On an RTX 5080, the 1.7B as the player packs it: a song's parts take
4.5 s and its glimpses 7.1 s (the 39 queue songs, 4.3 minutes on average;
at most 11.9 s and 15.3 s), a step 4.3 ms alone and 21 ms for 16 glimpses
together; the longest dispatch 3.1 ms (a 3 s glimpse batch's prompt
through gate and up); 2.3 GB of the GPU's memory at most while it hears;
from its packed file it starts in 3.4 s (`asr_pack` packs it in 38 s).
The 0.6B's, before:
- **Speed:** a part of about 24 s takes 82 ms for the encoder and prompt
  (111 ms before the long matrices were cut in parts and the prompt's
  attention held its head in registers), then 1.75 ms a step (2.3 ms
  before the cache's keys were laid out by position, the reads made while
  the next steps run and two rounds of columns taken together; 7.5 ms
  with a kernel for each step of the arithmetic): a four-minute song's
  transcript in 1.8 s (2.4 s before). A
  glimpse takes 20 ms, heard 16 at a time (150 ms one at a time; 25 ms 8
  at a time): 1.9 to 4.8 s of glimpses for a song of 2.5 to 9 minutes,
  where they took 15 to 36 s. With the separator running beside it, 39 ms
  a glimpse (270 ms one at a time). The keys and values of 16 glimpses
  take 390 MB. The CPU's version takes about 13 s for 20 s of voice.
- **Start:** from the packed file it starts in 1.5 s
  (`jodel_lyrics::asr::packed`, written by `asr_pack` in 17 s; 491 MB, the tied
  head kept once). From the checkpoint it takes 13 s.
- **Against CrispASR:** on the 100-song bake-off, the share of LRCLIB's words
  matched (the fit check) has a median of 75.7 %, against CrispASR's 0.6B Q4_K
  at 71.9 % and its 1.7B at 73.6 %. The word error rate is 30.2 %, against 34.2 %
  and 32.4 %. It agrees with the 0.6B on fit or no fit for 97 of 100 songs.
  With the range's rounding instead of the fitted one: 72.1 % and 33.6 %.
- **Accuracy:** the encoder's output matches the CPU's, with the weights
  rounded the same way, to 1e-5. A 20 s clip writes the official model's
  tokens exactly.
- **Timing output:** `GpuAsr::hearing()` says what it did so far (the
  difference of two, `Hearing::since`, what it did between): its runs and
  pieces, the encoder's and prompts' time, the tokens and steps and their
  time, and the GPU's submissions and waits; `gpu_asr_songs` prints it for
  each file on stderr (`--glimpses`: the glimpses' too).

## The scenes' depth

`GpuDepth` runs Depth Anything 3 Small (Apache-2.0, `depth-anything/DA3-SMALL`)
on its checkpoint as published (read through `jodel-tensors`), for the
player's story scenes (`jodeldiplom::work::scenes`). With `Precision::Fast`
(the player's) its multiplies and attention run on the tensor cores where
the GPU has them, their inputs rounded to f16 (the reference runs the
backbone in bf16); with `Precision::Full` on f32 multiply-adds. It runs on one small set of kernels (`src/vision/*.wgsl` after the shared
`src/common.wgsl`, with the multiply and attention it shares with klein,
`src/gemm/` and `src/attention/`): a convolution as a matrix multiply that
reads its patches where they lie (a linear layer is a 1 × 1 one; a
transposed one with its stride as its size writes its pixels spread out),
flash attention over heads of up to 128 (wider ones as two batched matrix
multiplies around a softmax), LayerNorm, resizing as
PyTorch's bilinear interpolate with the corners aligned, strided copies,
2-D rotary positions and tables.

Its device (`vision::net::Gpu`, an `engine::SharedDevice`) is set up when
first needed, and again once it is lost. The network keeps its weights on
it, with a tail for its size's constants, and makes its plan's buffers when
it runs: another input size rewrites the tail and makes the plan again,
nothing more; `release` lets the plan's buffers go (the player does after
each run).

The picture goes in at 504 × 504 (the longest side 504, as its processor
makes it, by area where it shrinks and bicubic where it grows): the ViT-S/14
with its later layers' per-head norms, 2-D rotary positions and camera
token, then the DPT head's depth branch.

On an RTX 5080 a picture's depth takes 21 ms (PyTorch's own: 36 ms). On the
GPU it holds 129 MB of weights and 247 MB while it runs. On 42 covers,
against the authors' code in full precision on the same inputs, it
correlates to 0.999998 or better and is at most 0.27 % of its range off.
`cargo test -p jodel-gpu --test vision` holds it to the reference on a
generated scene (`tests/fixtures`); `examples/vision_check.rs` runs the
comparison on reference dumps.

## The scenes in 3D

`GpuSharp` (Apple's SHARP) and `GpuInfiniSplat` (InfiniSplat v1, its RGB
checkpoint) each turn a story scene's picture into 3D Gaussians in its
camera (`vision::CameraGaussians`), for the player's backdrop
(`jodeldiplom::work::scenes::camera`). Both read their authors' checkpoints
as published (PyTorch's zip files, through `jodel-tensors`' `TorchFile`),
their multiplies and attention on the tensor cores with `Precision::Fast`
as the depth's, and both carry Apple's Depth Pro (`src/vision/depth_pro/`:
two ViT-L/16 over a sliding pyramid of the picture, then its decoder and
head):

- SHARP: the picture at 1536 × 1536, Depth Pro's two disparities a pixel
  fused with the picture into a second decoder, whose heads change an
  initial Gaussian on each 2 × 2 of pixels: about 1.2 million of them in
  two layers.
- InfiniSplat: the picture at 1536 × 1152, Depth Pro's metric depth of it,
  points picked on that surface, and at each a Gaussian's changes from
  DINOv3 and a small encoder of the picture sampled there: about 1.5
  million, the floaters dropped after.

With `Precision::Fast` on tensor cores the vision networks' matrices are
kept in f16 (`Packer::halving`), the values their tiles took from f32
anyway: the outputs are the same to the bit, in half the memory. On an RTX
5080, planned, run and let go (`examples/vision_profile.rs`), SHARP takes
889 ms a picture of 1500 × 1002 (1226 before its weights went to f16 and
the multiply's reads and writes were reworked, 2026-12-08; 1.31 GB of
weights, 2.62 in f32), InfiniSplat 2.21 s (2.79 s; 1.92 GB, 3.82 in f32).
Against the authors' code on one picture (a check on their arrays dumped
stage by stage, dropped since), every stage correlated to 0.99999 or
better. `make test` reads each network's checkpoint from the player's data
folder and runs it whole on the GPU on the generated scene
(`vision::check::scene`), on both precisions: `tests/sharp.rs` and
`tests/infinisplat.rs` make it into Gaussians held to be the picture seen
in 3D (finite, in front of the camera, nearly all inside the picture, its
colours, its depths in the scene's order: `vision::check::Seen`) and work
out the networks' footprints from their shapes.

## The language model

`Gemma` runs the text decoder of Gemma 4 E4B-it (Apache-2.0,
`google/gemma-4-E4B-it`) for karaoke's story mode: a song's storyboard
written from its lyrics (`src/llm/`). It writes greedily (`Gemma::generate`)
or draws each token with a seed (`Gemma::sample`, a `Sampling`'s seed and
temperature): the head's kernel adds Gumbel noise of the seed, the position
and the token to each capped logit over the temperature before the largest
is taken (the decoder's state in `ints`' words 1 and 2: 0, greedy), a draw
from the softmax at that temperature with no logits read back. There is no
top-k or top-p, so the story draws below a temperature of 1. The noise,
-log(-log u), takes its uniform u from 23 bits and a half of the hash and
-log u from 1 - u exactly where u is near 1 (w(1 + w/2) below 1e-3), so
it is always finite (at most 16.6; with u rounded to 1 it was infinite:
a stray token in some 60). The head's kernel test
(`a_sampled_head_draws_as_the_softmax_says_and_stays_finite`) holds a
small head's draws to the softmax and the hash's extremes finite;
`tests/sampling.rs` (the model's file from the player's data folder, or
`JODEL_GEMMA`) holds the coldest
temperature to the greedy answer, a seed to its own answer, and the
answers of six seeds at 0.3 free of stray tokens.

- **Weights:** Unsloth's GGUF of it, `gemma-4-E4B-it-Q4_K_M.gguf`
  (`unsloth/gemma-4-E4B-it-GGUF`, Apache-2.0, revision `bfc15c38`), read as
  it is (`jodel_tensors::gguf` parses its header, metadata and tensors;
  `llm/model.rs` maps its names to the model's). It holds five kinds of
  tensor, every one kept on the GPU in the file's blocks and unpacked by
  the kernels that read it (`llm/blocks.wgsl`): Q4_K (most matrices and the
  token embeddings, tied to the head: 256 values in 144 bytes, eight 6-bit
  scales and minimums), Q6_K (the values and the feed-forward's down
  projection of 21 of the 42 layers, 210 bytes a block, every other block
  halfway into a word), Q5_K (the per-layer embeddings, 176 bytes a block, read
  a value at a time), BF16 (the per-layer projection) and F32 (each layer's
  per-layer gate and projection, the norms and scalars). Only the keys and
  values of the 18 layers that share an earlier one's, and the rotary
  frequencies, stay in the file.
- **Memory:** loading the weights (`Gemma::open`, a tensor at a time: the
  token embeddings with the per-layer projection, then each layer's,
  queries, keys and values one after another, the gate's and up's rows in
  turn; then the per-layer embeddings 4096 tokens at a time, each layer's
  slice of each token's row, one Q5_K block, with its layer) and the room for
  a context (`Gemma::reserve`: the keys and values, the working buffers of
  a prompt's chunk and a step, the rotary tables; `release` lets it go,
  and the next generation makes it again) are separate.
  `Gemma::planned(gguf, context)` says what each takes
  before anything is loaded (from the file's header): 4698 MB of weights (in
  15 buffers, the layers three to one, each above the allocator's 256 MB
  blocks: a layer a buffer, two to a block, held 1.3 GB more), and the
  room for a context.
- **The context:** a sliding layer attends over its window of 512 alone,
  so its keys and values are a ring of 1024 places (its window and a
  chunk's rows: a chunk writes over nothing its first row still reads; a
  position's place is its low bits), 84 MB for the 20 of them whatever
  the context. Only the four global layers' grow with it, 32 KB a
  position, each in a buffer of its own (at the most 1 GiB of keys and
  values and 8 MiB of the queries under way), and the rotary tables, a
  global layer's turned pairs alone (1.5 KB): 33.5 KB a position, where
  one buffer of every layer's took 115 KB. A context takes at most
  `llm::MOST_CONTEXT` positions (the 128K the model was trained for,
  less the steps run past a stop), and `Gemma::fitting(gguf, room,
  need)` gives the largest that fits a budget and is no larger than a
  need, in steps of 2048 positions from `llm::LEAST_CONTEXT` (the most
  there was room for before). The storage binding is `wgpu`'s 2 GiB on
  every backend (`wgpu-hal` keeps it within `i32`: the RTX 5080's Vulkan
  driver binds 4 GiB), so no buffer here comes near it.

  The story sizes its context by what a step of its plan can use
  (`work::story::context`): its longest words (8 192 tokens, where a long
  song's lines take about 3 000), its thought at its most (12 288: a
  thought that never ends is cut off, not run on to a whole 131 056
  positions) and its answer (4 096), 24 579 positions in all; less where
  the card's budget holds less (the budget less the stages' 1 GiB margin and 512 MiB for what else the process
  holds: `work::stages::plan::room`). A card's memory is used where it
  helps a plan, never held for positions no plan reaches: the whole need
  on the RTX 5080 (a budget of 15.2 GB) and on most 8 GB cards, taking
  turns with the picture model; under that, the least (18 416, its room
  0.8 GB). On the RTX 5080 (Vulkan), what a context takes, as
  planned and as the budget counts it once a prompt ran in it (before,
  one cache of every layer: 16 368 positions took 1922 MB of room, 32 752
  would have taken 8463 MB in all and 65 520 12 149 MB, over the
  binding; MB here are MiB):

  | Context | Room planned | With the weights | Counted |
  |---|---|---|---|
  | 16 368 | 728 MB | 5427 MB | 744 MB |
  | 32 752 | 1267 MB | 5966 MB | 1278 MB |
  | 65 520 | 2345 MB | 7043 MB | 2350 MB |
  | 131 056 | 4501 MB | 9199 MB | 4530 MB |

  The room is made in 0.1 to 0.9 s (the rotary tables reckoned in f64).
- **Text:** `Gemma::generate_text` gives the answer as it is read, in whole
  characters: each token decoded once, a character that comes in byte
  pieces over several tokens held until it is whole (`Tokenizer::stream`).
  `Gemma::generate`'s `seen` may end it early (`ControlFlow::Break`).
- **Thinking:** `Tokenizer::chat_thinking` writes the prompt as the chat
  template does with `enable_thinking` (a system turn of `<|think|>`); the
  answer then begins with its thought, between the `<|channel>` and
  `<channel|>` specials, which `Tokenizer::thinking` tells apart from the
  answer token by token (decoding leaves the specials out), each in the
  room it is given, the first token past either over.
- **The architecture** is the reference's (Hugging Face's
  `Gemma4TextModel`): 42 layers of 2560, five sliding-window layers (a window
  of 512, heads of 256) to a global one (heads of 512, a quarter turned);
  8 query heads on 2 key/value heads, queries and keys normed per head, no
  scaling or cap of the scores; the last 18 layers on the keys and values of
  the last earlier layer of their kind; norms before and after attention and
  the GELU-gated feed-forward; each token's per-layer embeddings (and its
  embedding's projection, normed) gating a residual of their own in each
  layer; each layer's output scaled; the head tied to the embeddings, its
  logits capped at 30.
- **Tokeniser:** Gemma's byte-pair encoding, our own (`llm::Tokenizer`), as
  Hugging Face's `tokenizers` does it (specials first, the lowest-ranked
  merge first, byte pieces for what has no piece), from the GGUF's metadata:
  its pieces, their types (the control and user-defined ones the specials),
  its merges; its chat template is checked to write the turns as
  `Tokenizer::chat` does. It gives Hugging Face's ids for the story prompt
  exactly. The file's merges are the checkpoint's in their order with 253
  more among them (of code-like pieces, `SRP Basic`), which text such as a
  song's never meets; and its `<eos>` is a plain piece, not a special (it
  ends an answer all the same).
- **A prompt** goes in chunks of up to 512 rows: the 24 layers with keys and
  values of their own over all of them (a tiled matrix multiply, 64 × 64
  tiles; flash attention over tiles of 8 keys, a query's 16 values an
  invocation), the other 18 for its last row alone.
- **A step** is recorded once: every kernel reads the position it decodes at
  from the GPU, and the head's largest logit (capped, the first of equals)
  is put after it as the next token, the position moved on. Steps go eight
  at a time between reads of the tokens, the next eight made while those
  run. A matrix multiply of one row (`gemv_*`) is 16 rows a workgroup,
  eight slots of 32 invocations two rows each. At 8 bits each invocation
  takes every 32nd 16 of its inputs. As f32s the Q4_K and Q6_K ones are
  shaped as llama.cpp's Metal kernels (`gemv_kquant.wgsl`): an invocation
  holds a run of 32 (Q4_K) or 16 (Q6_K) of a block's inputs and takes it
  through both rows, the weights read a word at a time, their scales
  decoded once a run and the values masked where they lie in their words,
  a slot taking a row's blocks four (Q6_K two) at a time; the others take
  every 32nd 8. On the f32 path a slot's sums are added across its
  subgroup where subgroups are 32 wide (`subgroupAdd`: the device is
  asked for `SUBGROUP` there), else through workgroup memory; on the
  8-bit path always through workgroup memory, its F32 and BF16 GEMVs'
  too, so its answers stay token for token as they were. The
  GEMVs before the per-layer projections, and as f32s those before the
  down projections, write those projections' rows themselves (no
  `quant` between); attention is split (the splits taking chunks of 64 positions in
  turn with an online softmax) and joined, a workgroup a head: 8 splits
  on a sliding layer (its window's 8 chunks), 16 on a global one, and
  where that is more one for every so many chunks as the positions grow,
  up to 128 dispatched (those not at work return at once). On Vulkan
  that is every 18 chunks, so up to the 18 432 positions a context had at
  most before the sums are as they were (the plans token for token);
  on Metal every 2 (`plan::SPREAD_CHUNKS_A_SPLIT`): Apple's GPUs take
  many workgroups to fill, and 16 splits of two heads, 32 workgroups on a
  40-core M4 Max, read a long context's keys and values at a fraction of
  its bandwidth (at 12K positions, 94 splits). Within a chunk the scores'
  exps are taken an invocation each (the largest and the totals as
  before, in order).
- **Precision:** the rows a Q4_K or Q6_K matrix multiplies are rounded to 8
  bits a block of 32 (by the block's largest, its scaled sum kept for the
  Q4_K minimums: finer than llama.cpp's q8_K, a scale for 256) and
  multiplied four at a time with `dot4I8Packed`, the weights' values
  unpacked into signed byte lanes (a Q4_K's nibbles as they are, a Q6_K's
  six bits less 32), 16 at a time with their scale; where that instruction
  is emulated (Metal) they stay f32s and the weights are unpacked to f32s
  (`Gemma::open(path, Precision::Fast)`; `Precision::Full` keeps them f32s
  everywhere; the example takes `JODEL_GEMMA_PRECISION=full`).
  The BF16 and F32 matrices take their rows as f32s on both paths.

On an RTX 5080 (November 2026), the Fast Car storyboard prompt of the story
prototype (1541 tokens): loading takes 6.4 s (the file in the system's
cache), the prompt 0.65 s (2380 tokens a second), the answer 111 tokens a
second (1065 tokens in 9.5 s, at 9 ms a step); the prototype's Hugging Face
run at 4 bits (bitsandbytes' nf4) wrote 10.7 a second. The GPU holds 5.1 GB
(5.4 GB in use, by the driver's count). As f32s (`plain`) the prompt takes
1.03 s and a step 10 ms (97 a second). Profiled, a step's GPU time goes
mostly to the one-row matrix multiplies (5 ms: the Q4_K ones 3.3 ms, the
Q6_K 0.8, the F32 per-layer gates and projections 0.9, their 220 MB in 84
small multiplies), then the residual steps, the attention, its joins and
the rows written for the matrices (650 dispatches a step). Our own 4-bit
file before it (5 bits a weight, everything at 4 bits) took 0.58 s and 8.5
ms a step in 4450 MB. With the f32 path's GEMVs shaped as llama.cpp's
and writing the next rows themselves (2026-11-28; 512 tokens after a
37-token prompt), the f32 path writes 132 tokens a second where it wrote
105, and the 8-bit path 128 where it wrote 123, each answer token for
token as before.

Over a long context (RTX 5080, q8, 512 tokens written after a prompt of
the length given; the tokens are those of one cache of every layer, and
of the story's plans, token for token): 8.6K tokens 106 a second (98.6
before, every join one workgroup and each chunk's exps taken in turn),
13K 100 (90.9), 32K 71, 64K 50 (with 16 splits a global layer; their
growing splits since spread its 1024 chunks over 57). Profiled at 12K
positions, a step's attention takes 3.2 ms (the 35 sliding layers' a
fixed part of it), its joins 0.5 ms (1.2 ms as one workgroup), the
one-row matrix multiplies 4.3 ms: about 2.7 GB of weights a step at 630
GB/s, two thirds of the card's bandwidth (the f32 path's 5.5 ms, 490
GB/s). A prompt's time grows with its square, the global layers' flash
attention taking 12 s of a 12K prompt's 15 s (the story's 9.3K prompts
take about 6 s; 35K tokens took 116 s, `tests/long_context.rs`).

On the owner's M4 Max (Metal, the f32 path, November 2026), a prompt of
12 209 tokens took 36.0 s (339 a second) and 512 tokens were written at
46.2 a second, where they were 25 to 31 with 16 splits a global layer and
one join: the step's attention 1.5 s and its joins 0.66 s of the 512
steps. The rest of the profile: flash attention 17.9 s (the prompt),
`gemm_f32_q4k` 10.1 s (the prompt), `gemv_f32_q4k` 6.0 s over 75 839
calls (about 11.7 ms a step: the one-row matrix multiplies are now what
holds it back, at about a fifth of the chip's 532 GB/s), the residual
steps 1.8 s, `gemm_f32_q6k` 1.5 s, `gemv_f32_q6k` 1.3 s, the rows written
for the matrices 0.7 s, `gemv_f32_f32` 0.67 s. `cargo test --release -p
jodel-gpu --lib llm::` passes there (23).

With the one-row matrix multiplies shaped as llama.cpp's Metal kernels
(`gemv_kquant.wgsl`, their sums across subgroups) and the rows of the
down and per-layer projections written by the GEMVs before them
(2026-11-28, a 512-token answer), the M4 Max writes 74.2 tokens a second
where it wrote 50.4, its answer token for token as before: 288 868
dispatches where there were 331 912, `gemv_f32_q4k` 3.38 s (was 5.16),
`gemv_f32_q6k` 0.81 s (1.13), the `quant` dispatches gone (0.58 s); the
residual steps (1.39 s) and the step's attention (0.70 s) as they were.
Others get 70 to 101 tokens a second on the same chip (MLX, llama.cpp).
The probe there finds subgroups 32 wide and every subgroup operation
right; the GPU tests pass (94, `llm::` 26).

Against the reference (Hugging Face's own `Gemma4ForCausalLM` in f32 with
the GGUF's weights dequantised as llama.cpp does):
- **Plain:** the logits after the prompt agree to 1.8e-4 (of 26; 4.8e-5 on
  average), and the greedy answer is the reference's token for token, all
  986 of them.
- **At 8 bits:** the rounding of every quantised matrix's rows makes any
  difference of rounding grow (logits 0.17 from the reference's on average,
  the best logit leading by 4.6), and the answers part after 74 tokens: two
  roundings of the same model, each as good (both plans take the lyrics' 18
  lines in order, two to a scene, in 9 scenes).

`cargo test -p jodel-gpu` holds every kernel (both paths, every kind of
matrix) to a reference on the processor on small shapes (the blocks read as
llama.cpp's `dequantize_row_*` reads them), the GGUF reader to a small file
of its own (`jodel_tensors::gguf`), and the tokeniser to its rules; the
attention in a ring (wrapped many times) and with its splits growing too.
`tests/long_context.rs` (the model's file as `tests/sampling.rs` finds it)
finds a word given 33K tokens before the question, past every sliding
layer's ring.

`examples/gemma.rs` writes after a prompt file (one user turn) from the
GGUF, with the timings and the memory held, or writes the logits after it.

## The story's pictures

`jodel_gpu::image` runs FLUX.2 [klein] 4B (Black Forest Labs, Apache-2.0)
from the checkpoints as published, read through `jodel-tensors`: the text
encoder Qwen3-4B from `Qwen/Qwen3-4B-FP8`, the transformer from
`black-forest-labs/FLUX.2-klein-4b-fp8`, the autoencoder from
`black-forest-labs/FLUX.2-klein-4B` (`vae/`). Its two parts load and free
on their own, so a card of 8 GB takes them in turns and one of 16 GB keeps
both:

- `TextEncoder` (2.54 GB): the prompt in the model's chat template (Qwen's
  byte-level BPE, `src/image/text.rs`), padded to 512 tokens; the first 27
  of Qwen3-4B's 36 layers (the embeddings are the hidden states after
  layers 9, 18 and 27, side by side), the token table kept on the
  processor. 0.2 s a prompt.
- `Drawer` (its weights, and its plan's buffers while it draws): four
  steps of the transformer (5 double-stream and 20 single-stream blocks)
  and the flow sampler (its shifted schedule, and the
  starting noise drawn as PyTorch draws it on the processor:
  `image::noise`, bit for bit), then the autoencoder's decoder (its
  encoder, which took reference pictures in, is not loaded). One plan of
  dispatches a picture size, kept until `release()`; the decoder's buffers
  are the transformer's, taken in turns.

The drawer loads with a house style where it is given its file
(`Drawer::load(transformer, klein, Some(style), precision)`): a LoRA as
ostris' ai-toolkit saves one for this checkpoint
(`diffusion_model.<matrix>.lora_A.weight` `[rank][k]` and
`.lora_B.weight` `[n][rank]`, its alpha its rank), merged into the FP8
matrices it names as they go up, at strength 1
(`src/image/style.rs`). Each is turned to numbers (FP8 times the
checkpoint's scale), B · A added in f32, and rounded to FP8 again (E4M3,
to nearest, a tie to even, held at ±448) with a scale of its own per 64
rows × 128 values, the blocks the multiply reads its scales in: one scale
per matrix would keep only about 42 % of the change, one per block about
98 %. Each matrix is checked as the transformer is packed (its shape,
its pair's, no NaN or infinity) and merged whole when its first piece
goes up (`linear1` before its queries, keys and values and its gates and
ups are cut from it), its bytes let go once its last piece is written,
so the processor holds one merged matrix at a time, never all 80 (3.7 GB);
their scales, a few thousand each, are set into the f32 tensors, which
go up after the matrices. The matrices it does not name go up from the
checkpoint as they are. It runs on the processor, a
group of 64 rows at a time on each of half its threads: the player's
felt-and-clay style (80 matrices, rank 16) merges in about 1.5 s on an
i9-12900K (the checkpoint in the file cache: the drawer loads in 3.9 s
with it, 2.6 s without), its bytes and scales the same, bit for bit, as
the reference merge's (PyTorch's rounding to `float8_e4m3fn`), and
its pictures the same, pixel for pixel, as those drawn from that merged
checkpoint. A style that names a matrix the transformer does not ask
for, or one of another shape, or a pair holding NaN or infinity, is an
error naming it. It changes no
shape, so `planned()` is the same with it or without.

`planned()` says what each takes before it is loaded (its weights packed as
they would be, nothing read, and its buffers for a picture size; the
drawer's in the room it is given); `held()` what it takes now; as a
`Resident` (`footprint()`, `release()`) each tells a scheduler what it
needs and lets its buffers go.

### The drawer's memory

At 1344 × 768 the drawer's weights take 3.89 GiB, and a picture's whole
plan 2.18 GiB of buffers (6.06 GiB at its peak; the allocator held 6.11 GiB
on the RTX 5080). Of those buffers (MiB, `the_buffers_of_a_picture`
prints them):

| Buffer | Whole | Least | Holds |
|---|---|---|---|
| `cat` | 1008 | 252 | the transformer's attention and SwiGLU output (213); the decoder's upsampling at full size, 256 channels (1008); in bands, the half-size stage's output, 256 channels (252) |
| `qkv` | 504 | 36 | the transformer's queries, keys and values (160; a chunk of 1024 rows: 36); the decoder's maps at full size, 128 channels (504) |
| `heads` | 504 | 160 | the transformer's heads (160); the decoder's maps at full size (504) |
| `h` | 126 | 53 | the transformer's norm (53); the middle attention's scores, 2048 queries over 16 128 keys (126) |
| `x` | 53 | 53 | the transformer's hidden state |
| the rest | 31 | 31 | the prompt (15), the picture (12), the latents, the rotary table, the modulations |

So the three largest (1.97 GiB of the 2.18) are sized by the decoder's last
stage (its maps at full size, three alive at once: the upsampling's of 256
channels and a resnet's two of 128), the transformer's buffers grown to fit;
the transformer's own take 0.65 GiB (its scores never stored: flash
attention).

`Drawer::within(room)` gives the drawer a room (what it may hold on the GPU
in all), and `Drawer::planned(width, height, room)` plans by it: where a
picture's whole plan fits the room (the RTX 5080, the M4 Max, any large
card) it is the plan above, the same dispatches; where it does not, the
picture is made in the drawer's least memory, the same values bit for bit
(`src/image/bands.rs`):
- the transformer makes its queries, keys and values 1024 rows at a time,
  each chunk laid out in the heads before the next (36 MiB where all took
  160);
- the decoder's middle block (its attention over every latent pixel) and
  its first two blocks run whole, at an eighth and a quarter of the
  picture's size (maps of at most 126 MiB), the attention's scores in bands
  of queries as large as their buffer holds (768 there);
- its last two stages (each an upsampling and three resnets, the last with
  the output's norm and convolution) run in bands of rows, each stage's
  input and output whole (the half-size output, 252 MiB) and each band's
  maps in the transformer's buffers as it sized them, the bands as tall as
  those hold (about 60 rows at full size). A resnet's group norm takes the whole
  map's statistics, so each stage runs in passes, one for each norm: every
  band worked out from the stage's input to the map the norm is of (with
  the rows above and below that its convolutions reach), the norm's partial
  sums taken of its own pixels a chunk at a time where the whole map's are;
  the last pass copies each band's own rows out. A band starts on a whole
  tile of the matrix multiply, so each pixel's products are added as whole.

In its least memory the drawer takes 0.58 GiB of buffers, 4.46 GiB at its
peak (the allocator held 4.50 GiB on the RTX 5080), where an 8 GB card's
stages have some 5.7 to 6.0 GiB: it fits beside another model, as any
model does. The price is the passes: the decoder's last two stages are
made about six times over, 39 TFLOP more (a picture's 148 become 187): on
the RTX 5080 a picture took 4.90 s where it takes 3.62 s whole (and did
before). The player gives the drawer the stages' room on the card, decided
once with the story's models (`work::story::worker`). `cargo test -p jodel-gpu image::band_tests`
holds a small decode in bands of several heights to the decode whole, bit
for bit, on made-up weights; `tests/klein_bands.rs` (the models from the
player's data folder, or the folder `JODEL_KLEIN` names) a whole picture at
1344 × 768.

The FP8 matrices stay FP8 on the GPU, four values a word, turned to
numbers as the matrix multiply reads them, times the checkpoint's scales
(one a matrix for BFL's, one per 128 × 128 block for Qwen's); the bf16 ones
(the embedders, the modulations, the autoencoder) stay bf16. Activations
are f32. Where the GPU has cooperative matrices (tensor cores) in f16 with
f32 sums, of 16 × 16 × 16 (Vulkan on NVIDIA) or of 8 × 8 × 8 (Metal on
Apple's GPUs: four to each tile of 16 × 16 the kernels are written on,
`coop8.wgsl`), subgroups of 32 and the workgroup memory their kernels
take on those tiles (47 KB on 16 × 16, 29 KB on 8 × 8), the matrix
multiplies and the transformer's attention run on them
(`Precision::Fast`; wgpu's experimental cooperative matrices), their
inputs rounded to f16; elsewhere, and with `Precision::Full`, on f32
multiply-adds. The tensor-core attention is checked on the device before
it is trusted (`src/image/check.rs`): the first plan that would run it
runs one attention of 150 tokens and two heads on the tensor cores and on
f32 multiply-adds, a few milliseconds once a process, held to its tests'
tolerance. NVIDIA's driver 610.88 on an RTX 4070 computed it wrongly
(every picture noise; 621.47 fixed it) while every other kernel was
right; where the check fails, the attention runs on f32 multiply-adds for
the rest of the process, the multiplies stay on the tensor cores, and
`image::attention_fault()` says why, naming the GPU and its driver. The
kernels (`src/image/*.wgsl`, and the multiply and attention shared with
the vision network, `src/gemm/` and `src/attention/`, each reading and
writing through a program's tail):

- the matrix multiply (`gemm.wgsl`, `gemm_coop.wgsl`, klein's tail in
  `image/tail.wgsl`): tiles of 128 × 128, the next step of k read while this one
  is multiplied, each multiply planned as the engine's `Mul`; its tail
  fused: a bias, added to what is there, added times a gate per column
  (the modulation's gates), or SwiGLU (the gate and up matrices packed in
  pairs of 64 rows, so a tile holds both). A convolution is the same
  multiply reading its patches where they lie, the group norm and SiLU
  before it applied as it reads (doubled first for the decoder's
  upsampling; zero-padded after for the encoder's strided downsampling);
- flash attention (`attention.wgsl`, `attention_coop.wgsl`,
  `attention8.wgsl`): an online softmax over tiles of keys, the scores
  never stored. On tensor cores of 16 × 16, 128 queries a workgroup
  share each tile of 32 keys; on Apple's 8 × 8, 32 queries (8 a
  subgroup) each tile of 16 keys; the largest score is moved (and the
  sums rescaled) only when a tile's is 8 above it, so the exps fit f16;
- RMSNorm, LayerNorm with the modulation's shift and scale, the heads'
  norms and rotary positions (into a heads-first layout), the group norm's
  statistics (Welford per chunk, merged), the latents' 2 × 2 patches and
  the batch norm, a softmax and a transpose (the autoencoder's one-head
  attention: two matrix multiplies around a softmax, 2048 queries at a
  time).

Held against the PyTorch reference (diffusers' pipeline with the same FP8
weights) run in f32, on the bake-off's two scenes: the tokens and the noise
are the same; the text encoder's hidden states are within 6e-6 of their
spread (rms), the references' latents 4e-6, the transformer's first step
3e-5, the decoder 1e-6, and the pictures 74 and 68 dB PSNR (f32 here;
mean differences of 0.00 and 0.01 of 255); on tensor cores 52 and 45 dB
(0.14 and 0.36 of 255). The bake-off's own pictures (PyTorch in bf16) are
26.7 and 21.2 dB from the f32 reference: its rounding moves the picture
far more than ours. `examples/klein.rs` makes a picture, renders the
bake-off's scenes (`--bakeoff`: load times, seconds a picture, the GPU's
memory at its peak, the pixel errors), or holds each part against the
reference's dumps (`--check`); `cargo test -p jodel-gpu image` holds every
kernel to the processor on small shapes, on both paths.

On an RTX 5080 (Vulkan, tensor cores): a picture of 1344 × 768 with one
reference in 4.7 s (PyTorch in bf16: 2.9 s; here in f32 without tensor
cores: 11.8 s; the bake-off's scenes 3.52 s, 3.72 s before the
multiply's reads and writes were reworked on 2026-12-08, its rate on the
transformer's shapes 43–47 to 47–51 TFLOP/s). Of its GPU time the matrix
multiplies take 70 % (about 44
TFLOPS: the transformer's and the decoder's 146 TFLOPs) and the attention
28 % (about 29 TFLOPS); the rest is under 2 %. Loading takes 4.0 s for the
encoder and 3.3 s for the drawer (PyTorch: 4.8 and 3.4 s). The GPU's
allocator holds 6.5 GB at its peak with the encoder freed first (PyTorch:
7.3 GB), 9.0 GB with both kept.

A pace (`pace`) gives way to the window between submissions, never inside
a dispatch, so klein cuts each multiply and attention into dispatches of
about a pace's piece (5 ms) of the GPU it is for (`Plan::budget`: the
kernel's rate measured on that path times the piece, a multiply's columns
counted in whole tiles of 128; two pieces on 16 ×
16, which cuts only the 5080's largest multiplies, as one piece made its
picture 5 % slower), by rows of tiles or blocks of queries, the same work
and the same values. On the M4 Max a multiply of 515 GFLOP had taken
55 ms as one dispatch and the attention 150 ms, and the player's window
stopped answering while a picture was drawn; on the 5080 they took 7 ms.

On an M4 Max (Metal), the same picture without a reference, profiled:
52 s on f32 throughout (the multiplies 25.7 s, the attention 14.8, the
heads' preparation 1.76); 30.75 s with the multiply on 8 × 8 tensor
cores (about 9.9 s) and the attention f32 (15.0 s), the heads'
preparation then 0.48 s (with the 16 × 16 kernel's shape on 8 × 8 the
attention had taken 334 s, and was wrong); 24.0 s with `attention8.wgsl`
(8.1 s, 9.0 ms a dispatch, cut by an earlier budget: 3.2 TFLOP/s, now
the rate its slices of 5 ms are sized by). Next for it: the keys and
values double-buffered.

## Stem playback

The player also uses it for stem playback (`jodel_playback::stems`): eight
seconds of a generated track separate and play through the engine in
about 0.4 s on the RTX 5080, so the stems stay well ahead of what is
heard.

`cargo test -p jodel-gpu` compares the GPU's masks with the CPU's on a
generated clip (they agree to within 5e-6), times a full chunk, plays
kicks over a chord through the engine with the drums only and the other
stem only (the kicks stay with the drums, the chord with the other), and
compares the beat network's logits with the authors' reference and the
processor's (within 0.02, the same beat and downbeat peaks); it says so
and passes where there is no usable GPU, and fails where there is one
the network does not set up on.
