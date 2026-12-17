# Alignment benchmark

Use separate datasets for timing, stability and listening. A cleaner waveform
display or more seconds covered cannot establish better timing. Keep original
audio, lyrics, evidence, keys, answers and generated reports in private scratch
storage. Only aggregate measurements belong here.

## Timing against hand annotations

Use the Jamendo layout below, with non-overlapping lists of recording IDs, one
per line. Keep the two splits intact. Never point the tools at a previous
evaluation in place of the dataset.

- `set/dev.txt` and `set/held.txt`
- `repo/mp3/ID.mp3`
- `repo/lyrics/ID.txt` and `repo/lyrics/ID.words.txt`
- `repo/annotations/words/ID.csv` with header `word_start,word_end,line_end`

Build the `jamendo` example in release mode. Run `jamendo DATASET MODELS CAPTURES`
once on the GPU with the installed player models. Use a fresh directory per
model or audio revision. This separates vocals from each original recording,
captures the transcript, overlapping glimpses, pitch and full precision letter
emissions. Existing captures are reused on restart. Every aligner reads the
same files. No reference times, synced source, edits, retrieval or repeat
repair enter this test. The supplied text already contains the sung repeats.

The `marked` example then times and scores (its doc comment has the usage):

```powershell
& $marked export $dataset $captures $predictions          # every installed aligner, into vVERSION
& $marked score $dataset $report "$predictions/v27" "$predictions/v35" "$predictions/v44"
```

`export` reads only the plain text and the capture, checks the words against
the dataset's word list, and writes each word's predicted start, end and
confidence (`ID.tsv`, with the xxh3 fingerprints of the capture and the text)
and the timing as an LRC. `score` reads the hand marks only then. It refuses
folders that timed another text or another capture, and writes `report.md`
and `scores.json`.

The scoring (`player/examples/alignment/score.rs`) is the one every
alignment tool uses. Errors are **signed**, the prediction minus the mark:
positive is late. The median, mean and the 5th to 95th percentiles are over
the words with a valid prediction; a percentile is the sorted value at
index round((n − 1) q), no interpolation. The shares within 50, 100
and 200 ms count every marked word, a missing or invalid prediction as a
miss. **Primary misses** are the missing or invalid predictions plus the
starts a second or more off (gross misses); the report gives both parts. It
also gives the ends the same way, the start bias by a word's first sound
(spelled: vowel a e i o u, accented too; plosive p b t d k g q, and c not
before e i y; fricative and sibilant f v s z h j x, sh th ch ph, and c
before e i y; nasal and liquid m n l r w y, and kn gn), each recording,
the errors by the aligner's confidence, and the runs of consecutive misses.
Frames from one performance are correlated: read the recordings too, not
only the pools.
Inspect tradeoffs on development data. Freeze the candidate before opening
held results. Repeated use of a published holdout eventually makes it
development data. These twenty songs alone cannot establish performance
across languages, alternate edits or noisy lyric sources.

### Another revision's aligner

A revision whose aligners this player does not have writes the same
predictions with a small program built against its own library: it
includes `player/examples/marked/predictions.rs` (which needs only the
library's lyrics types, `durable` and `xxhash_rust`) and gives it the
revision's own call to time a text on a capture. With the `Aligner` trait
(a revision that keeps the capture's decoder in
`player/src/work/lyrics/capture.rs`; from the one that moved it into
`evidence.rs`, the program depends on that revision's player library and
uses `jodeldiplom::work::lyrics::evidence::Capture` instead):

```rust
#[path = "BENCH/player/examples/marked/predictions.rs"]
mod predictions;
#[path = "REVISION/player/src/work/lyrics/capture.rs"]
mod capture;
use jodel_lyrics::aligner::{Aligner, Current};

fn main() -> std::io::Result<()> {
    let args: Vec<std::path::PathBuf> = std::env::args_os().skip(1).map(Into::into).collect();
    let [dataset, captures, out, ids @ ..] = &args[..] else {
        panic!("DATASET CAPTURES OUT ID...")
    };
    for id in ids {
        let id = id.to_str().expect("a key");
        predictions::export(dataset, captures, out, id, jodel_lyrics::VERSION, |bytes, text| {
            let c = capture::Capture::decode_bytes(bytes).map_err(|e| e.to_string())?;
            Current.align(&c.recording(), text, None)
        })?;
    }
    Ok(())
}
```

Build the revision's libraries in a clean target directory of their own and
the program with the same toolchain, then run it on every key of both sets:

```powershell
# xxhash-rust on its own: cargo takes it by name only so, with the features
# the revision's player asks of it (xxh3).
$artifacts = foreach ($p in @('-p','jodel-lyrics','-p','durable'), @('-p','xxhash-rust')) {
    cargo build --manifest-path "$checkout/Cargo.toml" --target-dir $target --release --locked --offline @p --lib --message-format=json
    if ($LASTEXITCODE) { throw 'Build failed' }
}
$libs = @{}
$paths = @()
foreach ($line in $artifacts) {
    $msg = $line | ConvertFrom-Json
    if ($msg.reason -ne 'compiler-artifact') { continue }
    foreach ($lib in $msg.filenames) {
        # The proc-macros a .dll (on Windows), the libraries an .rlib.
        if ($lib.EndsWith('.rlib') -or $lib.EndsWith('.dll')) {
            $libs[$msg.target.name] = $lib
            $paths += @('-L',"dependency=$(Split-Path $lib)")
        }
    }
}
rustc --edition 2021 -O -D warnings --extern "jodel_lyrics=$($libs.jodel_lyrics)" --extern "durable=$($libs.durable)" --extern "xxhash_rust=$($libs.xxhash_rust)" @paths $exporter -o $driver
if ($LASTEXITCODE) { throw 'Exporter build failed' }
& $driver $dataset $captures $output @(Get-Content "$dataset/set/dev.txt") @(Get-Content "$dataset/set/held.txt")
```

Score its folder with the others. An older revision's capture reader or
aligner call differs: write that revision's, keep the rest.

### Frozen Jamendo comparison

Across 20 songs and 5,693 labelled words, the same evidence yielded these
counts (v12 with the scorer of its time, which took absolute errors; the
installed v27, v35 and v44 again with `marked`, which gives the same
counts).

| Engine | Onset error ≥1 s | Missing or invalid | Development misses | Held misses | Total misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| v12 | 190 | 11 | 119 | 82 | 201 |
| v27 | 205 | 1 | 127 | 79 | 206 |
| v35 | 203 | 0 | 125 | 78 | 203 |
| v44 | 155 | 0 | 77 | 78 | 155 |

V35 recovered one invalid held interval. The two large timing errors
fixed since v27 came from one development song.

### Signed scores of the installed aligners

`marked` on the kept captures (`export`, then `score`) on 2026-12-13.
Milliseconds, signed: positive is late. V27 and v35 give their timing
through an LRC file, as they did when each was the latest, so their times
are to the hundredth.

| Set | Maker | Words | Median | Mean | p5 / p95 | ≤50 ms | ≤100 ms | ≤200 ms | ≥1 s | Primary misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | 27 | 3060 | +12 | +159 | −251 / +208 | 55.4 % | 76.1 % | 89.1 % | 127 | 127 |
| dev | 35 | 3060 | +12 | +160 | −251 / +208 | 55.4 % | 76.1 % | 89.1 % | 125 | 125 |
| dev | 44 | 3060 | +12 | +46 | −180 / +202 | 56.0 % | 76.9 % | 90.2 % | 77 | 77 |
| held | 27 | 2633 | +7 | −85 | −211 / +132 | 59.7 % | 81.3 % | 91.3 % | 78 | 79 |
| held | 35 | 2633 | +7 | −85 | −212 / +132 | 59.7 % | 81.4 % | 91.3 % | 78 | 78 |
| held | 44 | 2633 | +7 | −85 | −212 / +132 | 59.8 % | 81.4 % | 91.3 % | 78 | 78 |

The start bias by a word's first sound, median / mean and words:

| Set | Maker | Vowel | Plosive | Fricative, sibilant | Nasal, liquid |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev | 27 | +24 / +320 (683) | +8 / +77 (728) | +25 / +123 (728) | +2 / +133 (921) |
| dev | 35 | +24 / +322 (683) | +8 / +79 (728) | +25 / +123 (728) | +2 / +134 (921) |
| dev | 44 | +25 / +124 (683) | +9 / +24 (728) | +27 / +38 (728) | +1 / +11 (921) |
| held | 27 | +7 / −204 (692) | +10 / −16 (603) | +19 / −54 (597) | −5 / −56 (740) |
| held | 35 | +7 / −203 (693) | +10 / −16 (603) | +19 / −54 (597) | −5 / −56 (740) |
| held | 44 | +7 / −203 (693) | +10 / −16 (603) | +19 / −54 (597) | −5 / −56 (740) |

On these marks the aligners are not systematically late: the median start
is 7 to 12 ms after the mark, and the middle half of all words lies within
−28 to +50 ms. The means move with the gross misses (late ones on the
development set, early ones on the held set), not with the typical word.
By first sound, at the median, fricatives start latest on both sets (+25
to +27 ms on the development set, +19 ms on the held one) and nasals and
liquids earliest (+1 to +2 ms, then −5 ms), with plosives between (+8 to
+10 ms). Vowels follow the fricatives on the development set (+24 to
+25 ms) but sit below the plosives on the held one (+7 ms). The ends
are early: median −17 ms, p5 / p95 −309 / +176 ms for v44 over both sets.
By the aligner's confidence, v44's median start runs from −2 ms (below 0.2)
to +16 ms (0.8 and over), with 53 % and 90 % of the words within 100 ms.

### Phrase errors in maker 44

On the same 20 songs, v44 has 48 fewer gross misses than v35, all from
three development songs. The ten held songs had no change in miss counts.
The longest run of consecutive misses fell from 36 to 14 words overall.
The p5 / p95 start error on the development set went from −251 / +208 ms
to −180 / +202 ms, the median staying at +12 ms. These comparisons do not
establish an accuracy gain on new songs.

Makers 36 to 44 were kept or dropped on one number alone: the development
set's primary misses (gross misses of a second or more, plus missing
words). No signed error, share within a threshold or end entered the
choice. The signed numbers below are for the installed makers; the others
are not installed and were not scored again.

| Maker | Development misses | Signed median | p5 / p95 | ≤100 ms | Change under test |
| --- | ---: | ---: | ---: | ---: | --- |
| 27 | 127 | +12 | −251 / +208 | 76.1 % | Keeps reconstructed lines with a recognised three-word run |
| 35 | 125 | +12 | −251 / +208 | 76.1 % | Previous interval decoder |
| 36–37 | 125 | | | | Ordered transcript matches, then adjacent word pairs |
| 38 | 110 | | | | Adjacent partial matches support a repeated section |
| 39 | 94 | | | | Matching consecutive performances constrain a compressed repeat |
| 40 | 85 | | | | Resolved sections use the ordinary transcript window cost |
| 41–42 | 85 | | | | Bound transfer and require compatible edges on one path |
| 43 | 85 | | | | Validate supplied line times independently of transcript sections |
| 44 | 77 | +12 | −180 / +202 | 76.9 % | Preserve competing onsets for runs displaced by interpolation |

A candidate tried on 2026-12-13 and dropped: keeping a heard word's
fitted span over any differing proposal of the later steps unless the
evidence favoured the proposal by a cost of 0.1 to 2 (where today any
proposal that differs wins). At a cost of 0.5 it moved 245 words, 60
closer to the mark and 136 further, mostly 0 to 40 ms later. The median
went from +12 to +13 ms (development) and up to +8 ms from +7 ms (held),
the share within 100 ms from 76.9 % to 76.6–76.8 % and from 81.4 % to
80.8–81.0 %, at every cost tried; the gross misses did not change.
Weighing only proposals that start later than the fitted span still lost
0.4 points within 100 ms on the held set. On these marks the later steps'
proposals are the better starts.

A run contains consecutive misses in the written order of one recording.
A correct prediction or the end of the recording breaks the run. Of 155
misses, 133 belong to 27 runs. The other 22 are isolated. The distribution
matters because many words can improve from one occurrence decision.

### Inspecting the decoder

Run `& $exe $capture $sourceLrc --inspect $newHtml` with the alignment
example and open the HTML locally. The source must correspond to the
capture. This replays text preparation and timing with the current decoder.
The HTML includes private audio, lyrics and recognition results.

Jump to a word, click the waveform or use the position slider. Compare
the isolated vocal and pitch with the strongest letter emission, long and
short recognition windows, supplied positions, raw CTC intervals and
final timings. Layout models the one-row Karaoke lane at automatic zoom
and an eight-pixel cell. It does not measure a specific screen or stage.
The stage's own pill displacements are logged with `JODELDIPLOM_TRACE`.

## Reviewing songs in the player

In Settings, check **Run** for each built-in [aligner](../aligners/README.md)
you want on new songs. Choosing **Default** also enables that engine.
Which version a song uses is chosen in Edit Mode (below), never in Settings.

In the queue, a silver note means the song has no confirmed audit yet.
A gold check means the player has read or saved a human audit. Switching
takes leaves that badge alone. Reverting the audit returns it to silver.

Open Karaoke mode and press `E` (shift and `e`; Home works too). Playback
goes on as it was. Space pauses or resumes without a count-in. Edit Mode shows the
draft, and the versions button in its band says so.

- Right-click a word pill while paused or stopped to hear its exact interval
  without moving the playhead. During playback, right-click jumps to the
  word and keeps playing. Both use the current stem controls. Hold `shift`
  to hear the isolated voice instead (the mix where there is no voice
  stem). A right-click on a label in the pill box plays its stretch alike.
- In **Inspect**, open **Tracks** and select **Spectrogram** to see the
  isolated vocal on the waveform timeline. Higher frequencies appear
  toward the top. Look for brief bright streaks at consonant onsets.
- The versions button opens a list: the draft (named by what it came from, such as **Aligner v45 · edited**), then every automatic take the
  song has. A take chosen shows read only at the same playback position;
  the draft returns to the editable song. Previewing leaves the draft and
  undo stack alone, and closing Edit Mode shows the draft again. **Use this**
  makes the take shown the draft (one undo step); **Save** keeps it as the
  song's timing.
- The **Vocal tracks** are made from the song's kept voice evidence
  (`voice-evidence.<hash>.bin`) while its words are timed, never as work of
  their own in the queue. A song timed before has them made when Inspect
  first asks: from its evidence, else heard again on the GPU then. They
  depend on the audio and models, independently of text and timing.
  Audited songs keep their existing comparison takes.
- **Save** keeps the entire edited song as your work in progress: saved,
  not audited, never aligned again. The autosave when leaving through a
  song change saves the same way. A direct drag into a neighbour can trim
  that neighbour during the gesture. Check the visible result before saving.
- **Audit**, with everything saved, marks the song verified: every word
  heard correct. It is refused while a sung word has no times (the aligner
  lost it): time it, or mark it not to be sung. Wait for the confirmation.
  A change saved after an audit makes the song saved again, not audited;
  the audit itself is kept in the record until a new audit replaces it.
- **Revert** forgets the saved or audited record after confirmation and sets
  it aside as `lyric-edits.reverted.<secs>.txt` (one a Revert, none written
  over). Use B to listen to a previous
  automatic version while keeping the record.

The player keeps each song's record in `lyric-edits.txt` (version 4, under
the recording key; its format is documented in
`player/src/work/lyrics/edits/record.rs`): the words as last saved, the last
audit apart from them, the audio heard (the song's key, length and stems),
the conventions, labels, and the aligner's own timing exactly as it gave it,
each word paired with the audited word it timed, so the size of each
correction can be measured. Conventions: a word starts at its first audible
sound (the consonant), not the vowel; time 0 is the file's first sample
after the encoder delay the player trims; pitches are hundredths of a MIDI
note, 6900 the A at 440 Hz, as recorded. This is user data and survives a
cache clean. Older players cannot read version 4. Older files are taken
over: a version 3 audit stays audited, marked as made before the
conventions were written down, its untimed sung words counted; sparse
legacy corrections are aligned around their pins once and then kept as a
saved record. The old file is kept beside the record as
`lyric-edits.v<version>.txt`.

Each song keeps one take per compared aligner in `alignments/v<number>.lrc`
(the piece `alignment-takes`: of the text found, made after the song's own
timing, never a condition for it). The player also reads a frozen
comparison pack from its data folder. To make one there, run

```powershell
& $exe bench pack $root "$dataParent\Jodeldiplom Data" maker24 maker27 maker35 maker44
```

It writes the data folder's `comparisons` folder (`versions::PACK`: a
`versions::Takes` file a song, named by its key, the format the player
reads), which moves with the data folder. The pack also contains the
original cached baseline. The files are private and include lyrics.
Karaoke can list these versions directly. Installing the pack requires no
changes to the songs' folders.

To collect the audited dataset, use the alignment example with a fresh
private output directory. The run directory is optional.

```powershell
& $exe bench audits $data $newReferenceFolder "$root/runs/maker27"
```

This reads song folders in the player store and writes `audits.jsonl`:
every record with an audit, one song a line, with its music file's path
where the songs' index knows it (saved songs and legacy edits are left
out). Each audit's `lines` are the truth; filter on `audit.conventions`
(null: made before the conventions) and `audit.untimed` as needed. It is
the dataset for measuring and training aligners. `scores.json` scores the
matching run files against the saved lead words, paired by text in order, with the same
signed scoring as the hand marks: missing predictions count as misses, all
labelled words as the denominator. The score excludes untimed, omitted and
backing words. Check changed lyrics and repeated phrases by hand.
An audit is a user-approved reference, including accepted automatic timings.
Keep its source version in mind when comparing models. This is separate from
the independently annotated Jamendo test.

## Local playback

Build with the current source revision and a separate release target.

```powershell
$env:JODEL_BENCH_REV = git rev-parse HEAD
cargo build --release --offline --locked -p jodeldiplom --example alignment
$exe = "$env:CARGO_TARGET_DIR/release/examples/alignment.exe"
& $exe bench freeze $data $root
& $exe bench capture $root $models $cache
& $exe bench plan $root $cache @knownDevelopmentIds
& $exe bench run $root candidate
& $exe bench review $root candidate
```

Freeze before opening a new player version. Only song directories in the
player store with stems, lyrics and cached timings qualify. No music drive
scan, lyric lookup or changes to the store. A capture must match its
resampled stem sample for sample. The plan fingerprints local evidence and
inputs. The split holds out roughly a fifth of the recordings, grouping by
artist and cycling over language and word density. Pass every previously
examined song ID in the development list. The local sample grows by making
a new snapshot as more recordings qualify. Keep comparable runs on one plan.

Run outputs live under `runs/LABEL`. A run resumes only with matching metadata
and hashes. An optional prior run name after the label replaces the frozen
cached baseline. Use `--quick` to skip transformations or `--holdout` for the
reserved recordings. Review and case scoring are development-only.

The JSON has paired diagnostics, additions and removals, omission counts,
recognition anchors, pitch masking, layout delays and repeated contour checks,
the candidate's starts scored against the baseline's (signed, as above), and
the median offset of each side's word starts from the nearest strong attack
in the voice (positive: the words start after it). Both sides use the same current display and scoring code. The baseline uses
saved LRC precision. Transformations compare the decoder to its own unmodified
output. They shift the captured voice, letter frames, pitch, recognition
windows and synced lyric hints together for pauses and duration changes.
The explicit source shift moves only the hints. These are perturbations of
fixed decoder evidence, without rerunning the acoustic networks. They test
stability and resilience to text edits, not absolute accuracy. An inserted
pause of 760 ms is 38 whole emission frames. Words within 200 ms of a cut
are excluded from that comparison.

## Listening

Open `review.html` locally. Keep `key.json` separate from the listener.
Each song gets up to four non-overlapping eight-second vocal clips. A seeded
control precedes selection by disagreement and weak confidence. The order
shown is shuffled deterministically. Only words matched in sequence with
both timings available can be compared. Very large displacements and missing
words need separate investigation.

Listen without timing hints and mark any clear starts. Drag across a range
if several starts are plausible. Alternatively compare A and B on that clip
and vote. Viewing either timing disables manual labels there. Use one browser
profile per listener. Copy answers before closing. In PowerShell run

```powershell
Get-Clipboard -Raw | & $exe bench score $root candidate
```

The scorer validates the session, order and bounds, saves the ballot and
reports seeded controls separately from selected disagreements, with the
same signed scoring: the error is zero inside a marked range and the signed
distance to its nearer end otherwise. The control is the seeded passage or,
where that one is rejected, none.
Do not extrapolate disagreement votes to the library.

For already reported mistakes pipe a JSON array to
`& $exe bench cases $root candidate`. Each object has a song ID, a lead
phrase, a window locating its first word in seconds, and an array of optional
inclusive onset intervals. Give connected words the same window to test
their side of a pause without prescribing the boundary inside a held note.

```json
[{"song":"RECORDING_ID","phrase":"one more day","window":[7,9],
  "starts":[[7,10],[7,10],[12,12.25]]}]
```

Use a separate shorter phrase to test the word after a missing phrase.
Unmatched or ambiguous text stays visible. These observations never vote in
the blind score.

## First measured comparison

The timing benchmark compares `dd33449b` (maker 12) with `56140f23`
(maker 24), with the absolute errors the scorer of the time took. The local harness revision was `9991cced`. The two revisions
decoded the same fresh Jamendo evidence from the original MP3s. No previous
predictions or hand-marked cases from other collections were used.

| Split | Maker | Words | Missing or invalid | Onset median / p95 ms | Within 100 ms | Within 200 ms | Over 1 s | Over 2 s | Release median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Development | 12 | 3060 | 4 | 41 / 637 | 76.6% | 89.5% | 115 | 60 | 55 / 712 |
| Development | 24 | 3060 | 0 | 43 / 766 | 76.1% | 89.1% | 127 | 59 | 57 / 819 |
| Held | 12 | 2633 | 7 | 37 / 396 | 81.8% | 91.1% | 75 | 56 | 51 / 534 |
| Held | 24 | 2633 | 1 | 38 / 445 | 81.3% | 91.3% | 78 | 55 | 52 / 576 |
| Combined | 12 | 5693 | 11 | 39 / 524 | 79.0% | 90.2% | 190 | 116 | 52 / 609 |
| Combined | 24 | 5693 | 1 | 40 / 630 | 78.5% | 90.1% | 205 | 114 | 54 / 735 |

There is no demonstrated overall timing improvement. Eleven words gained a
valid interval and one lost one. The development
recording *Bad Side* alone accounted for ten extra onset errors over one
second. The distribution is clustered by song. No statistical significance
is claimed.

Confidence is useful for choosing review passages. Among valid maker 24
words, 52.4% in the lowest confidence bin (below 0.2) were within 100 ms
versus 89.6% in the highest (at least 0.8). Confidence is not calibrated as
a probability of a correct onset. Just five valid words had no overlap with
a detected vocal stretch, two of which were over a second off. This would
miss 203 of the 205 such errors. Keep automatic indicators diagnostic.

### Local evidence

39 recordings qualified, 31 for development and eight reserved. The nine
already examined recordings were confined to development. All 31 cached
baselines used maker 12. Comparing them with maker 24 using the same display
code, late labels fell from 190 to 133 and overlaps from 50 to zero.
Detected activity outside the lead intervals increased from 1770.97 to
1806.90 seconds. Two lead words were explicitly omitted, one with an ASR
anchor. The text comparison separately counted 59 lead words removed and
four added. Text changes cannot be scored as timing improvements.

All 341 stability probes ran on maker 24. A one-second lead-in moved ten
of 10,881 paired starts by more than 200 ms after undoing the shift. A
760 ms pause near the first third moved 14 of 10,873. A two-second pause
near the last third moved 33 of 10,875, including 28 over a second. Removing
the source times moved 549 of 10,881 by over 200 ms. These are counts of
changes from the unmodified output. They cannot establish which was right.

### Listening observations

Each was checked by ear on a reported phrase of one development recording;
none of these checks certifies the transcription of a whole chorus.

- Maker 25 (`a5ed2720`) uses consensus from two other renditions of a
  repeated line when the first letters at the return independently favour
  the next word. It adds a soft cost to the existing CTC path search. Two
  connected words of a repeated line now end before the break instead of
  after it; their internal split remains uncertain. The other renditions
  stayed unchanged.
- Maker 26 (`d2c828f0`) recovers longer written alternatives to repeated
  lines when two overlapping recognition windows support the join. A
  source that skipped a repeated section got two words of it back; the
  next line still starts early against the window heard for it.
- Maker 27 (`632e542e`) keeps adjacent reconstructed lines when each
  contains a recognised run of three words and a locally supported word
  within it. Seven of the eleven rejected lines of that recording
  returned; four remain missing relative to maker 12. One phrase check
  still fails.

The untransformed maker 27 replay differed from maker 24 on just these two
development recordings, after excluding maker metadata. The 31 recordings
had 10,919 lead words, two explicit omissions and no overlapping or invalid
timed lead intervals. The complete Jamendo word rows were unchanged. That
test supplies complete text and bypasses repeat reconstruction. The changes
address specific development cases and do not establish better overall
timing. The 341 stability results above apply to maker 24 only.

The maker 27 listening queue contains 124 clips including 31 seeded controls
and 1,683 matched words. No listener votes are included in these results.
