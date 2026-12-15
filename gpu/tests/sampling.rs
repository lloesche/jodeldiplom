//! The language model drawing its tokens with a seed (`Gemma::sample`), on
//! the model itself: at the lowest temperature it writes what it writes
//! greedily; at a story's temperature the same seed writes the same, and
//! other seeds other answers, each still an answer to the question.

use std::ops::ControlFlow;

use jodel_gpu::llm::{Sampling, LEAST_TEMPERATURE};
use jodel_gpu::{Gemma, Precision};

/// The tokens each answer may take.
const MOST: usize = 24;

/// The model's file (Unsloth's `gemma-4-E4B-it-Q4_K_M.gguf`, setup's
/// `story/gemma-4-E4B-it-Q4_K_M.gguf`): `JODEL_GEMMA`, else the player's
/// data folder's; skipped with a note where it is not there
/// (`jodel_testkit::needs`).
/// Unverified on Apple's GPUs (the f32 path): run it on the Mac before
/// calling it working there.
#[test]
#[ignore = "slow real-model test; run via make test-models"]
fn a_seed_draws_its_own_answer_and_the_coldest_is_greedy() {
    let Some(model) =
        jodel_testkit::needs::model("JODEL_GEMMA", "story/gemma-4-E4B-it-Q4_K_M.gguf")
    else {
        return;
    };
    let gemma = Gemma::open(&model, Precision::Fast).expect("the model");
    let tokens = gemma.tokens();
    let prompt = tokens.chat("Describe a harbour at dusk in two sentences.");
    gemma.reserve(1024).expect("its room");
    let all = |_: &[u32]| ControlFlow::Continue(());
    let greedy = gemma.generate(&prompt, MOST, all).expect("greedy").tokens;
    let drawn = |seed: u32, temperature: f32| {
        let sampling = Sampling { seed, temperature };
        let tokens = gemma.sample(&prompt, MOST, sampling, all).expect("drawn");
        tokens.tokens
    };
    let text = |ids: &[u32]| tokens.decode(ids);
    assert_eq!(drawn(7, LEAST_TEMPERATURE), greedy, "the coldest is greedy");
    let (a, b, c) = (drawn(1, 0.3), drawn(1, 0.3), drawn(2, 0.3));
    eprintln!(
        "greedy: {}\nseed 1: {}\nseed 2: {}",
        text(&greedy),
        text(&a),
        text(&c)
    );
    assert_eq!(a, b, "the same seed, the same answer");
    let mut answers: Vec<Vec<u32>> = vec![a, c];
    answers.extend((3..=6).map(|seed| drawn(seed, 0.3)));
    assert!(
        answers.iter().any(|x| *x != greedy),
        "some seed draws another"
    );
    for answer in &answers {
        let said = text(answer);
        assert!(said.is_ascii(), "a stray token drawn: {said}");
    }
}
