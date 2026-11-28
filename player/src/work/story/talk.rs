//! The story's language model on the GPU as a [`Writer`]: Gemma 4 E4B and
//! its vision tower ([`StoryModel`]), its conversations ([`Talk`]) each in
//! a room of the context made as it is first spoken to and let go when it
//! is over (the stages count it only while a job runs).

use std::ops::ControlFlow;
use std::time::{Duration, Instant};

use image::RgbImage;
use jodel_gpu::llm::Take;
use jodel_gpu::vision::prep::{gemma_tokens, Rgb};
use jodel_gpu::{Gemma, GemmaVision, OnDevice, Resident};

use super::{Conversation, Failure, Writer, Writing, Written};

/// The story's language model and its eyes: Gemma 4 E4B and its vision
/// tower, set up and let go together for the plans.
pub struct StoryModel {
    /// The language model.
    pub gemma: Gemma,
    /// Its vision tower.
    pub eyes: GemmaVision,
}

impl OnDevice for StoryModel {
    fn lost(&self) -> bool {
        self.gemma.lost() || self.eyes.lost()
    }
}

impl Writer for StoryModel {
    fn converse(&self, context: usize, thinking: bool) -> Box<dyn Conversation + '_> {
        Box::new(Talk {
            gemma: &self.gemma,
            eyes: &self.eyes,
            context,
            thinking,
            reserved: false,
            talked: Talked::Not,
        })
    }
}

/// A conversation with Gemma ([`Writer::converse`]): its eyes, its
/// context, whether it thinks, whether its room is made, and what its
/// cache holds.
struct Talk<'a> {
    gemma: &'a Gemma,
    eyes: &'a GemmaVision,
    context: usize,
    thinking: bool,
    reserved: bool,
    talked: Talked,
}

impl Talk<'_> {
    /// Its room, made where it is not yet.
    fn ready(&mut self) -> Result<(), Failure> {
        if !self.reserved {
            self.gemma.reserve(self.context).map_err(Failure::Model)?;
            self.reserved = true;
        }
        Ok(())
    }
}

/// What a conversation's cache holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Talked {
    /// Nothing yet, or nothing to go on from (a turn failed): the next
    /// turn starts the conversation.
    Not,
    /// Its turns so far: these many tokens, the last this one.
    Holds(usize, u32),
}

impl Drop for Talk<'_> {
    fn drop(&mut self) {
        if self.reserved {
            self.gemma.release();
        }
    }
}

impl Conversation for Talk<'_> {
    fn say(
        &mut self,
        words: &str,
        (thought, most): (usize, usize),
        seen: &mut dyn FnMut(Writing),
    ) -> Result<Written, Failure> {
        let tokens = self.gemma.tokens();
        let (ids, held) = match self.talked {
            Talked::Not if self.thinking => (tokens.chat_thinking(words), 0),
            Talked::Not => (tokens.chat(words), 0),
            Talked::Holds(held, _) => (tokens.next_turn(words), held),
        };
        // The answer's room, the thought's two specials and one token past
        // to find either over ([`jodel_gpu::llm::Thinking::most`]); the
        // thought has what the context leaves, at most `thought`.
        let answer = most + 3;
        let Some(left) = self.context.checked_sub(held + ids.len() + answer) else {
            return Err(Failure::Short(format!(
                "its words are too long for the model ({} tokens asked after {held}, at most {})",
                ids.len(),
                self.context.saturating_sub(held + answer)
            )));
        };
        self.ready()?;
        let mut out = Written {
            thought_room: left.min(thought),
            ..Written::default()
        };
        let mut thinking = tokens.thinking(out.thought_room, most);
        let at_most = thinking.most();
        let mut stream = tokens.stream();
        let (mut opened, mut closed) = (None, None);
        let take = |got: &[u32]| {
            let now = Instant::now();
            for &t in got {
                match thinking.take(t) {
                    Take::Over => return ControlFlow::Break(()),
                    Take::Opened => {
                        opened = Some(now);
                        seen(Writing::Thinking);
                    }
                    Take::Thought => {}
                    Take::Closed => closed = Some(now),
                    Take::Answer => {
                        let piece = stream.push(t);
                        if !piece.is_empty() {
                            seen(Writing::Answer(&piece));
                            out.text.push_str(&piece);
                        }
                    }
                }
            }
            ControlFlow::Continue(())
        };
        let generated = match self.talked {
            Talked::Not => self.gemma.generate(&ids, at_most, take),
            Talked::Holds(held, last) => self.gemma.go_on((held, last), &ids, at_most, take),
        };
        // A turn that failed leaves nothing to go on from.
        self.talked = Talked::Not;
        let generated = generated.map_err(Failure::Model)?;
        let last = (generated.tokens.last().or(ids.last()))
            .copied()
            .unwrap_or_default();
        self.talked = Talked::Holds(held + ids.len() + generated.tokens.len(), last);
        let rest = stream.finish();
        if !rest.is_empty() {
            seen(Writing::Answer(&rest));
            out.text.push_str(&rest);
        }
        let ended = Instant::now();
        [out.thought_tokens, out.answer_tokens] = thinking.taken();
        out.thinking = thinking.in_thought();
        out.stopped = thinking.ended(generated.stopped);
        out.prompt_tokens = generated.prompt_tokens;
        out.prompt_time = generated.prompt_time;
        out.thought_time = opened.map_or(Duration::ZERO, |o| closed.unwrap_or(ended) - o);
        out.answer_time = generated.step_time.saturating_sub(out.thought_time);
        Ok(out)
    }

    /// The picture through the vision tower (its working buffers let go
    /// after), its soft tokens before the words; the tower's time counted
    /// in the prompt's. Too long for the context is known before the tower
    /// runs (its soft tokens counted from the picture's size).
    fn look(&mut self, picture: &RgbImage, words: &str, most: usize) -> Result<Written, Failure> {
        let (w, h) = (picture.width() as usize, picture.height() as usize);
        let tokens = self.gemma.tokens();
        let ids = |rows: usize| tokens.chat_seeing(words, rows).map_err(Failure::Model);
        let asked = ids(gemma_tokens(w, h))?.0.len();
        if asked + most > self.context {
            return Err(Failure::Short(format!(
                "a picture and its words of {asked} tokens, and {most} to write, in a context of {}",
                self.context
            )));
        }
        let started = Instant::now();
        let seen = self.eyes.look(&Rgb::new(w, h, picture.as_raw().clone()));
        self.eyes.release();
        let seen = seen.map_err(Failure::Model)?;
        let seeing = started.elapsed();
        crate::trace::note(format_args!(
            "story: a picture of {w} × {h} seen as {} soft tokens in {:.0} ms",
            seen.tokens(),
            seeing.as_secs_f64() * 1000.0
        ));
        let (ids, at) = ids(seen.tokens())?;
        self.ready()?;
        self.talked = Talked::Not;
        let (mut stream, mut text) = (tokens.stream(), String::new());
        let generated = (self.gemma)
            .look((&ids, at), &seen, most, |got| {
                for &t in got {
                    text.push_str(&stream.push(t));
                }
                ControlFlow::Continue(())
            })
            .map_err(Failure::Model)?;
        text.push_str(&stream.finish());
        let last = (generated.tokens.last().or(ids.last()))
            .copied()
            .unwrap_or_default();
        self.talked = Talked::Holds(ids.len() + generated.tokens.len(), last);
        Ok(Written {
            text,
            stopped: generated.stopped,
            prompt_tokens: generated.prompt_tokens,
            prompt_time: seeing + generated.prompt_time,
            answer_tokens: generated.tokens.len(),
            answer_time: generated.step_time,
            ..Written::default()
        })
    }
}
