# PCM fixtures

Two short lossless files for the engine's and the player's tests, made by
`jodel-playback`'s `fixtures` example
(`cargo run --release -p jodel-playback --example fixtures -- pcm`, with
FFmpeg on `PATH`, its FLAC encoder): 8,193 stereo frames each (an odd
length, so the last block is short), of integer sawtooth ramps at half
scale, the right channel a third of a period ahead
(`playback/tests/signals`; `playback/tests/formats.rs` checks the files
against them). Without FFmpeg the example says so and leaves these files
as they are. No tags, no cover.

| File | Rate | Bits |
|---|---|---|
| `ramp-44100-16bit.flac` | 44.1 kHz | 16 |
| `ramp-48000-24bit.flac` | 48 kHz | 24 |
