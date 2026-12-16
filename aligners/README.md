# Built-in Jodel aligners

Distribute just `jodeldiplom.exe`. Setup prepares the models and the queue
preprocesses recordings. The player never discovers or starts aligner
executables. There is no plugin directory or runtime manifest.

An aligner is the [`Aligner`](../lyrics/src/aligner/mod.rs) trait: its
maker (the version its results record), a name for the lists, and the
words of a text timed on a borrowed `Recording` (the isolated voice,
pitch, transcript, glimpses and full precision emissions). The lyrics
crate's `aligner::ALL` lists every version; the player installs that list
as [`INSTALLED`](../player/src/work/lyrics/aligners.rs). Every selected
aligner receives the same recording, and nothing outside an aligner asks
which version it is.

The installed versions are CTC aligners sharing one implementation. Each
has its own settings, written out whole as a constant (`V44::SETTINGS`,
`V35::SETTINGS`, `V27::SETTINGS`, `Current::SETTINGS`), with its `Policy`
(`lyrics/src/policy.rs`) inside; whatever is wholly a version's own is in
its module (`lyrics/src/aligner/v27.rs` reads the voice and ends its pass
its own way). Older frozen versions (`V35`, `V27`) read their text and give
their result through Enhanced LRC, as they did (`lyrics/src/aligner/frozen.rs`),
while `V44` decodes directly on `Recording`/`Lyrics` like `Current`. The
tuning constants of the shared steps are shared: changing one changes
every version. To add a version, give it a stable maker number, implement
`Aligner` for it in the lyrics crate, add it to `ALL` and to the pins, and
rebuild the player. Preserve existing maker behaviour:
`lyrics/src/aligner/tests.rs` pins every version's exact output on a small
synthetic song (an aligner without a pin fails it), the golden test
(`player/src/work/lyrics/tests/golden.rs`) on kept captures, and the
replay test (`player/src/work/lyrics/aligners.rs`) against archived
recordings before release.

Settings lists the compiled versions. Check **Run** for each version to run
on new songs. Choosing **Default** enables that version. Which take a song
uses is chosen in Edit Mode, from the versions list in its band (only the
takes that ran for that song), without running a decoder: a take shown
there, **Use this** makes it the song's draft, kept by Save. Edit Mode can
explicitly generate new takes. Automatic versions live in each recording’s
`alignments/v<number>.lrc`. Manual audits stay separate.

The [offline benchmark](../docs/alignment-benchmark.md) is a developer tool.
Its executables and private comparison data are outside the distribution.
