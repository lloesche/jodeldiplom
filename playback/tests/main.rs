mod common;
mod signals;

#[path = "suite/along.rs"]
mod along;
#[path = "suite/arrange.rs"]
mod arrange;
#[path = "suite/engine.rs"]
mod engine;
#[path = "suite/formats.rs"]
mod formats;
#[path = "suite/headroom.rs"]
mod headroom;
#[path = "suite/jump.rs"]
mod jump;
#[path = "suite/karaoke.rs"]
mod karaoke;
#[path = "suite/key.rs"]
mod key;
#[path = "suite/lanes.rs"]
mod lanes;
#[path = "suite/lanes_catch_up.rs"]
mod lanes_catch_up;
#[path = "suite/lanes_control.rs"]
mod lanes_control;
#[path = "suite/lanes_idle.rs"]
mod lanes_idle;
#[path = "suite/lanes_transition.rs"]
mod lanes_transition;
#[path = "suite/mixer.rs"]
mod mixer;
#[path = "suite/pause.rs"]
mod pause;
#[path = "suite/queue.rs"]
mod queue;
#[path = "suite/rate_change.rs"]
mod rate_change;
#[path = "suite/remove_ahead.rs"]
mod remove_ahead;
#[path = "suite/resample.rs"]
mod resample;
#[path = "suite/resampled.rs"]
mod resampled;
#[path = "suite/scrub.rs"]
mod scrub;
#[path = "suite/settings.rs"]
mod settings;
#[path = "suite/stems.rs"]
mod stems;
#[path = "suite/switch.rs"]
mod switch;
#[path = "suite/transition.rs"]
mod transition;
#[path = "suite/transition_desk.rs"]
mod transition_desk;
#[path = "suite/transition_rules.rs"]
mod transition_rules;
#[path = "suite/transition_stems.rs"]
mod transition_stems;
