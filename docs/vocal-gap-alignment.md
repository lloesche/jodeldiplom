# Repeated vocalisations after a pause

## The case

A line of short repeated syllables after a pause, in one of the owner's
songs, started late in timing maker 12. The test replays the kept stereo
vocal stem through the player's mono resampler, the GPU ASR transcript and
glimpses, text preparation with the cached LRCLIB text, the pitch tracker
and GPU Wav2Vec2, and compares the raw CTC intervals with the settled and
cached timing (`Job::read` just before `notes::settle` on the last
alignment pass).

The stem detector (`spread::vocal_stretches`) put the line inside one
stretch of activity, its first syllable more than a second after the
stretch began. Interpolation had moved the preceding line's last word back
across the pause, which left the onset uncovered, and the last syllables
landed in the next stretch. A count of words wholly outside detected
activity gave **zero** for this song and missed the problem.

On a single row, `lay_out_words` reserves at least the text length plus
one space per label, so later labels can extend into the pause. `notes_of`
uses the settled lead word boundaries for gameplay. The stage's pill layout
is separate. These were code and screenshot comparisons, without a live
render capture.

Measure uncovered voiced time and assignments across phrase breaks
alongside gap counts. The detector's boundaries are estimates. Neither
the number of written syllables nor their individual onsets have been
verified by a human listener.

## Experiments

1. Adding `ho` to the sounds exempt from ASR absence costs left this
   passage unchanged, moved a later refrain by about four seconds and put
   one word entirely outside detected activity. Reverted. Maker 13 is
   reserved for that experiment.
2. Keep the ASR costs. When interpolation pulls a weak line ending back
   across a long break, consider its original note for the next line's
   opening vocalisation. Require a clear path to the current start.
   This changed two starts in the song, both to the start of their
   stretch of activity, and no start or end of two other songs at 10 ms
   reporting precision. These comparisons check for changes, not absolute
   accuracy. Maker 14 distinguishes the retained change from both previous
   versions. The last two syllables still fell after the pause; the joint
   duration search below addresses this.

## Replaying a recording

The `alignment` example captures a kept stem once and replays any text on
the capture with the current aligner; its doc comment has the usage and
what it prints. Keep captures private and outside the repository: they hold
audio and transcripts. Replay uses the original full-precision samples,
pitch, emissions and recognition results. Uncovered time is detected
activity outside the union of lead targets, in seconds: breaths, backing
vocals and unwritten singing among it. An independently timed reference
with the same words is scored with the benchmark's signed scoring
([alignment-benchmark.md](alignment-benchmark.md)). The `POST` rows of a
trace condition on the **final** surrounding words. They cannot diagnose a
wrong choice of chorus on their own.

## Maker 24 results

In the case above, the seven syllables now start in the stretch where they
are sung, end with it, and the next phrase starts with the next stretch.
The earlier sung attack stays in the output. The letter path alone gives
every word of that line less than 0.18 confidence.

Eight GPU captures of the owner's songs were replayed against the kept text,
with no alternate text supplied (backing parts and words marked as unsung
excluded; gap flags from the original stretch detector; label delay from
the keep-all waveform layout at automatic zoom with eight pixels per cell,
not the live stage's time map). Maker 24 permits a skip when an isolated
strong letter belongs to the following onset and the rest of the word lacks
support in silence. Its replay was identical to maker 23 on all eight. All
3,270 lead words have positive intervals and no lead overlaps; maker 14 had
42 overlaps across the first five songs. Six words of one song, its opening
repeated syllables, had gap flags: the detectors disagree there, so inspect
the audio before calling them false positives. On one song uncovered
activity increased by several seconds and a repeated line's assignment
changed; the old and new word sequences need separate occurrence labels.

The zoom change alone reduced labels over 100 ms late from 1,004 to 29
with maker 20 timings. The final count is 27. The speed can reach 40
cells/s, so readability at performance distance needs a user check. Across
the eight tracks the pitch mask excluded 15,640 ten-millisecond frames
inside drawn notes. Manual notes and any-voice parts have their own rules.
A mask count measures the change in eligibility, not whether the tracker
was right.

## How to interpret the decoder

- ASR and supplied times constrain the search. Manual pins win. The
  coarse path proposes penalised skips for unsupported interior lead
  words. Absent ASR windows do not count as negative observations.
- The local search sums pronunciation paths, including reduced spellings
  and pitched vowel repeats. Outside the word it marginalises silence
  and untranscribed vocals. The speech probabilities are reused as
  evidence. The resulting distribution is conditional on the selected
  text and neighbours, with no global calibration guarantee.
- Maker 15 showed why removing blank confidence alone was insufficient.
  It put 24 words outside the detected activity in the case above. Pitch
  support restored anchors. Maker 21 then trimmed already supported
  attacks, increasing uncovered time on all eight recordings. Maker 22
  discounts proposed trims in proportion to activity there.
- Matched multilingual recognition windows and repeated vocalisations
  use duration search on a 10 ms grid. A complete unambiguous recognised
  sequence is required outside the spelling vocabulary. Gaps in the
  selected audio cannot be assigned to a syllable. Repeated lyric lines
  can borrow shared boundaries from a stronger rendition when their
  pitch and attack contours match. The text is unchanged.
- The player retains one recording's ASR, pitch and emissions in memory
  for edits, keyed by resampled vocal samples. The standalone captures
  allow the same comparisons across builds. The player regenerates
  spectral observations and all text-dependent decisions.

## Acoustic model investigation

In this sample the median emitted-letter confidence of a song varies from
0.168 (a German song) to 0.695 (an English one). The German song has most
of its lead words below 0.4 even though its ASR text fit is 83%. This is a
reason to test a different acoustic head. It is not a measurement of German
onset accuracy. Both German and English use the same letter head. Non-Latin
window localisation was tested with synthetic Cyrillic input and has no
real-song validation in this set.

The installed setup pins the checkpoint size and SHA-256 in
`player/src/work/lyrics/models.rs`. Both speech implementations expect
a 768-wide encoder and 32 outputs at a 320-sample stride. At 16 kHz
that is 20 ms per frame. A same-shape fine-tune can reuse the projection
and replay machinery if its token order, blank and separator are
unchanged. A multilingual phone inventory would also require a new
pronunciation lexicon, model-specific tokenisation, changed projection
and buffer sizes in `gpu/src/speech.rs`, new setup checksums and maker
identities. Test any kernel changes on both supported GPU platforms.

Keep the shipped checkpoint until independent word labels and licensed
training material are available. For a comparison, hold out singers
and recordings, include complete repeated sections, and report errors
by language, style, tempo, density and source quality. Check sustained
releases, missing words, false vocal attribution and occurrence errors
alongside onset percentiles.

## Review follow-up through maker 44

The [annotated comparison](alignment-benchmark.md) supersedes the earlier
unlabelled trials for conclusions about timing. The player retains the
installed acoustic networks. The decoder and its text preparation can be
[frozen independently](../aligners/README.md).

### Correctness and use of the existing models

- The letter path excludes blanks from confidence and checks spelling
  coverage. Timing interpolation shares ordered space across uncertain
  lines. A word with no usable interval can be omitted. Pins survive.
- Unobserved ASR windows do not count as negative observations. Supplied
  word hints survive parsing. Local source offsets require agreement.
  Source ranking checks how much of the transcript a candidate covers.
- A common singing track supplies activity, spectral attacks and pitch.
  The token path and the later interval search can both decline a lead.
  The local boundary model assigns separate probabilities to silence and
  untranscribed singing. These are local alternatives, not stem labels.
- Ordered adjacent-word matches constrain phrases before letter placement.
  A coherent match must support both edges on a single optimal path.
  An independently verified source clock takes precedence over these
  broad constraints. Otherwise they can displace an entire repeated verse.
- Only a recent eligible recording is retained in player memory. The
  offline captures preserve full precision evidence across builds. Saved
  manual audits bypass automatic generation.

### Singing and gameplay

Pronunciation alternatives use the installed alphabet. Vowel self-loops
can span pitched singing. Posterior distributions are local to the chosen
occurrence. Repeated performances can contribute a contour match, a
shared break or an onset rhythm. The interval search combines proposals
under ordering, pin, omission and duration constraints. Short runs of
letters can compete when interpolation shifts several onsets together.
The display, sung intervals and supported scoring frames have separate
roles. The inspector and stage trace expose layout movement.

Multilingual ASR windows and active vocal frames can localise unspellable
text where the phrase is unambiguous. This does not supply a multilingual
phone inventory. The English letter head still limits unsupported scripts.
Real-song validation outside English is limited and the Jamendo timing
results do not measure other languages.

### Acoustic model decision

Of maker 44's 155 gross misses on the twenty Jamendo songs, 119 have a
letter confidence below 0.2 (the confidence table of `marked score`): 10 %
of the words it times that weakly are a second or more off, against 0.1 %
at 0.8 and over. A word timed a second off is mostly one the letters barely
support. This suggests investigating acoustic evidence and phrase choice
together. Whether a miss was already in the raw CTC path before the later
steps is not measured.

- [SOFA](https://github.com/qiuqiao/SOFA) uses phoneme sequences, with
  dictionaries or a grapheme-to-phoneme converter. Testing that approach
  here would require pronunciation mappings and a matching output contract.
- [MMS forced alignment](https://docs.pytorch.org/audio/stable/generated/torchaudio.pipelines.MMS_FA.html)
  lacks the word separator assumed by our token path. Its published model
  terms also require review before distribution.
- A compatible fine-tune preserves the current GPU path and offers the
  simplest controlled comparison. Keep the existing weights for now.
  Neither external model was installed or benchmarked. No independent
  training corpus was used. Keep the evaluation recordings out of training.
