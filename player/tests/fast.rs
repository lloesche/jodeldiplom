mod common;
#[path = "common/setup.rs"]
mod setup_web;
#[path = "common/sung.rs"]
mod sung;

#[path = "suite/app.rs"]
mod app;
#[path = "suite/browser.rs"]
mod browser;
#[path = "suite/conductor.rs"]
mod conductor;
#[path = "suite/core.rs"]
mod core;
#[path = "suite/count_in.rs"]
mod count_in;
#[path = "suite/desk.rs"]
mod desk;
#[path = "suite/flights_clear.rs"]
mod flights_clear;
#[cfg(all(windows, target_arch = "x86_64", debug_assertions))]
#[path = "suite/fx_digest.rs"]
mod fx_digest;
#[path = "suite/interactions.rs"]
mod interactions;
#[path = "suite/karaoke.rs"]
mod karaoke;
#[path = "suite/karaoke_hold.rs"]
mod karaoke_hold;
#[path = "suite/karaoke_ready.rs"]
mod karaoke_ready;
#[path = "suite/karaoke_run.rs"]
mod karaoke_run;
#[path = "suite/key.rs"]
mod key;
#[path = "suite/looks_songs.rs"]
mod looks_songs;
#[path = "suite/looks_sync.rs"]
mod looks_sync;
#[path = "suite/mix.rs"]
mod mix;
#[path = "suite/moments.rs"]
mod moments;
#[path = "suite/pieces.rs"]
mod pieces;
#[path = "suite/play_gate.rs"]
mod play_gate;
#[path = "suite/prep.rs"]
mod prep;
#[path = "suite/preview.rs"]
mod preview;
#[path = "suite/result.rs"]
mod result;
#[path = "suite/schemas.rs"]
mod schemas;
#[path = "suite/sfx.rs"]
mod sfx;
#[path = "suite/sync.rs"]
mod sync;
#[path = "suite/view.rs"]
mod view;
#[path = "suite/voice_curve.rs"]
mod voice_curve;
