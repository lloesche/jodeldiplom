# A song's pieces

Generated from `player/src/store/pieces/registry.rs` (`pieces::table`);
a test fails when this file is not its output. Every piece of a song
is made again only when its format, its maker or the view it reads of
an input changed. A set's members (the pictures, their parts) are each
made again by their own names and stamps: the set's inputs changing
re-commits it, and makes again only the members whose names or stamps
differ then. See `player/src/store/pieces/mod.rs`.

| Piece | Kind | Format | Maker | Inputs (view) | Outputs | Kept before manifests |
|---|---|---|---|---|---|---|
| `stems`: the four stems' audio | derived, GPU | stems 1 | separator 1 | `song` (audio-key/1); `model:separator` (weights/1) | `stems.<hash>.bin` | `stems.bin` |
| `analysis`: beats, bars, tempo and key | derived, processor | analysis 2 | jodel-rhythm 6 | `song` (audio-key/1); `stems` (stems-bytes/1, optional); `setting:rhythm-recipe` (rhythm-recipe/1) | `beats.<hash>.txt` | `beats.txt` |
| `waveforms`: the mix's and the stems' lanes and the melody | derived, processor | waveform 2 | waveform 1 | `song` (audio-key/1); `stems` (stems-bytes/1, optional) | `beats.<hash>.wave` | `beats.wave` |
| `stem-outlines`: the stems' rough outlines for the queue | derived, cheap | stem-outlines 1 | stem-outlines 1 | `waveforms` (stem-levels/1, optional) | `stems.outlines.<hash>.txt` | `stems.outlines.txt` |
| `lyrics-text`: the lyrics' text as found (fetched, heard, or the fit's choice) | fetched | lyrics 4 | lrclib 1 | `song` (track-query/1, optional) | `lyrics.<hash>.lrc` | `lyrics.lrc` |
| `word-timing`: every word's time of the text found, and the text as sung | derived, GPU | lyrics-timed 6 | jodel-lyrics 9 | `lyrics-text` (text-scaffold/1); `song` (audio-key/1); `model:speech` (weights/1); `model:recogniser` (weights/1) | `lyrics.timed.<hash>.lrc` | `lyrics.timed.lrc` |
| `edited-timing`: every word's time of the lyrics as edited by hand | derived, GPU | lyrics-edited 1 | jodel-lyrics 9 | `file:lyric-edits.txt` (text-scaffold/1); `song` (audio-key/1); `model:speech` (weights/1); `model:recogniser` (weights/1) | `lyrics.edited.<hash>.lrc` | `lyrics.edited.lrc` |
| `story-plan`: the story's scenes: each one's first line and picture prompt | derived, GPU | story-plan 10 | story 9 | `song` (title-artist/1); `lyrics-text` (sung-lines/1); `model:gemma` (weights/1) | `story.<hash>.txt` | `story.txt` |
| `pictures`: a picture a scene, each from its prompt alone | derived, GPU | png 1 | draw 3 | `story-plan` (prompts/1); `song` (seed-key/1); `model:text-encoder` (weights/1); `model:image` (weights/1); `model:style` (weights/1) | `scenes/*.png` | none |
| `scene-spans`: each scene's span in the song and its picture | derived, cheap | story-scenes 3 | spans 1 | `story-plan` (first-lines/1); `word-timing` (line-starts/1); `edited-timing` (line-starts/1, optional); `song` (length/1); `pictures` (names/1) | `scenes/scenes.<hash>.txt` | `scenes/scenes.txt` |
| `scene-layers`: each picture's depth and heads | derived, GPU | scene-parts 2 | scenes 1 | `pictures` (picture-hashes/1); `model:depth` (weights/1); `model:faces` (weights/1) | `scenes/*.parts` | none |
| `scene-splats`: each picture as 3D Gaussians | derived, GPU | scene-splats 2 | splats 1 | `pictures` (picture-hashes/1); `model:unidepth` (weights/1); `model:flash3d` (weights/1) | `scenes/*.splats` | none |
| `scene-sharp`: each picture as SHARP's 3D Gaussians | derived, GPU | scene-splats 2 | sharp 1 | `pictures` (picture-hashes/1); `model:sharp` (weights/1) | `scenes/*.sharp` | none |
| `scene-infinisplat`: each picture as InfiniSplat's 3D Gaussians | derived, GPU | scene-splats 2 | infinisplat 1 | `pictures` (picture-hashes/1); `model:infinisplat` (weights/1) | `scenes/*.infinisplat` | none |
| `shine`: the original singer's phrases, the shine's yardstick | derived, processor | shine 2 | shine 4 | `word-timing` (sung-words/1, optional); `edited-timing` (sung-words/1, optional); `waveforms` (melody/1, optional); `stems` (vocal-bytes/1, optional) | `shine.<hash>.txt` | `shine.txt` |
| `loudness`: the loudness as the karaoke plays it | derived, processor | loudness 1 | loudness 1 | `song` (audio-key/1); `stems` (stems-bytes/1, optional); `setting:karaoke-voice-db` (voice-db/1) | `loudness.<hash>.txt` | `loudness.txt` |
