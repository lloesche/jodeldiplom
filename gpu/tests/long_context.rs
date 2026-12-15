//! The language model past 32K positions, on the model itself: a word
//! given at the start of a prompt of 33 000 tokens is found at its end.
//! Only the global layers see that far (the sliding layers' rings have
//! gone round 33 times by then), so it holds the global layers' keys and
//! values, each in a buffer of its own, over the whole context.

use jodel_gpu::{Gemma, Precision};

/// The prompt's tokens at the least.
const PAST: usize = 33_000;

/// The model's file (Unsloth's `gemma-4-E4B-it-Q4_K_M.gguf`, setup's
/// `story/gemma-4-E4B-it-Q4_K_M.gguf`): `JODEL_GEMMA`, else the player's
/// data folder's; skipped with a note where it is not there
/// (`jodel_testkit::needs`). The word
/// comes first, then plain numbered lines past [`PAST`] tokens, then the
/// question; the greedy answer names the word. The room held at its most
/// (the prompt's numbers recorded beside the context's buffers) is what
/// `Gemma::planned` said, within a hundredth under it: the plan counts the
/// prompt's numbers on the costlier of the two paths (made before the
/// model is opened, it does not know which a GPU takes), the 8-bit path's
/// about three quarters of them (0.3 % of the room at 35 000 positions).
/// It had counted every chunk as the deepest, 1.5 % over in all: the
/// prompt's numbers nearly twice what the 8-bit path records.
#[test]
#[ignore = "slow real-model test; run via make test-models"]
fn a_word_from_33k_tokens_back_is_found() {
    let Some(model) =
        jodel_testkit::needs::model("JODEL_GEMMA", "story/gemma-4-E4B-it-Q4_K_M.gguf")
    else {
        return;
    };
    let gemma = Gemma::open(&model, Precision::Fast).expect("the model");
    let line = |k: usize| format!("Line {k}: the harbour lights were on and the boats came in.\n");
    let each = gemma.tokens().encode(&line(1000)).len();
    let mut text = String::from("Remember this: the password is heliotrope.\n\n");
    // A tenth more lines than the 1000th's tokens say (the early ones are
    // shorter).
    for k in 0..PAST * 11 / 10 / each {
        text.push_str(&line(k));
    }
    text.push_str("\nWhat is the password? Answer with the word alone.");
    let ids = gemma.tokens().chat(&text);
    assert!(ids.len() > PAST, "{} tokens", ids.len());
    let most = 16;
    let context = ids.len() + most;
    gemma.reserve(context).expect("its room");
    let planned = Gemma::planned(&model, context).expect("its plan");
    let held = gemma.held();
    assert_eq!(held.resident, planned.resident);
    assert!(held.working < planned.working, "{held:?} {planned:?}");
    let answer = gemma.generate_text(&ids, most, |_| {}).expect("an answer");
    let at_most = gemma.most_held();
    eprintln!(
        "planned {} bytes of working room, held {} before the prompt, {} at its most",
        planned.working, held.working, at_most.working
    );
    assert!(
        at_most.working <= planned.working && at_most.working * 101 / 100 >= planned.working,
        "{at_most:?} {planned:?}"
    );
    eprintln!(
        "{} prompt tokens in {:.1} s: {:?}",
        ids.len(),
        answer.generated.prompt_time.as_secs_f64(),
        answer.text
    );
    assert!(
        answer.text.to_lowercase().contains("heliotrope"),
        "{:?}",
        answer.text
    );
}
