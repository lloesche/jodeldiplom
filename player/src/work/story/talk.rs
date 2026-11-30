//! The story's language model on the GPU as a [`Writer`]: Gemma 4 E4B
//! ([`StoryModel`]), each answer a chat of its own, thinking first, its
//! tokens drawn with a seed ([`jodel_gpu::llm::Sampling`]), in a room of
//! the context made for it and let go after (the stages count it only
//! while a job runs).

use std::ops::ControlFlow;
use std::time::Instant;

use jodel_gpu::llm::{Sampling, Take};
use jodel_gpu::{Gemma, OnDevice, Resident};

use super::{Failure, Writer, Written, MOST_ANSWER, MOST_THOUGHT, TEMPERATURE};

/// The story's language model.
pub struct StoryModel {
    /// The language model.
    pub gemma: Gemma,
}

impl OnDevice for StoryModel {
    fn lost(&self) -> bool {
        self.gemma.lost()
    }
}

impl Writer for StoryModel {
    /// The thought takes what the context leaves after the words and the
    /// answer's room ([`MOST_ANSWER`]), at most [`MOST_THOUGHT`].
    fn write(
        &self,
        words: &str,
        seed: u32,
        context: usize,
        seen: &mut dyn FnMut(),
    ) -> Result<Written, Failure> {
        let tokens = self.gemma.tokens();
        let ids = tokens.chat_thinking(words);
        // The answer's room, the thought's two specials and one token past
        // to find either over ([`jodel_gpu::llm::Thinking::most`]).
        let Some(left) = context.checked_sub(ids.len() + MOST_ANSWER + 3) else {
            return Err(Failure::NoStory(format!(
                "its words are too long for the model ({} tokens in a context of {context})",
                ids.len()
            )));
        };
        self.gemma.reserve(context).map_err(Failure::Model)?;
        let mut thinking = tokens.thinking(left.min(MOST_THOUGHT), MOST_ANSWER);
        let most = thinking.most();
        let (mut in_thought, mut in_answer) = (tokens.stream(), tokens.stream());
        let mut out = Written::default();
        let started = Instant::now();
        let sampling = Sampling {
            seed,
            temperature: TEMPERATURE,
        };
        let generated = self.gemma.sample(&ids, most, sampling, |got| {
            for &t in got {
                match thinking.take(t) {
                    Take::Over => return ControlFlow::Break(()),
                    Take::Opened => seen(),
                    Take::Thought => out.thought.push_str(&in_thought.push(t)),
                    Take::Answer => out.answer.push_str(&in_answer.push(t)),
                    Take::Closed => {}
                }
            }
            ControlFlow::Continue(())
        });
        self.gemma.release();
        let generated = generated.map_err(Failure::Model)?;
        out.thought.push_str(&in_thought.finish());
        out.answer.push_str(&in_answer.finish());
        [out.thought_tokens, out.answer_tokens] = thinking.taken();
        out.thinking = thinking.in_thought();
        out.stopped = thinking.ended(generated.stopped);
        out.prompt_tokens = generated.prompt_tokens;
        out.seconds = started.elapsed().as_secs_f64();
        Ok(out)
    }
}
