//! What of a read answer needs the model's judgement ([`Read::questions`],
//! asked in the words of [`follow`]), and the follow-up's answers taken
//! ([`Read::settle`]): each valid choice as answered, any other as the
//! nearest valid one.

use serde_json::Value;

use super::super::follow::{self, Question, What};
use super::super::repair::{self, number, text};
use super::super::rules::{says_skin, says_who};
use super::fields::plain;
use super::{Again, Read};

impl Read {
    /// What needs the model's judgement, as the follow-up asks it
    /// ([`follow`]): a character's looks that say no skin tone, who the
    /// song's people are where that says no skin tone or no one heritage
    /// ([`says_who`]), either where it shares neither the heritage nor
    /// the skin tone of the artist the model knows (told it: the lyrics may
    /// make them someone else), a scene's
    /// first line that fits nowhere, a scene shown again that names no
    /// scene before it, each scene of the same words as an earlier one
    /// drawn anew, a storyboard that reads as a portrait session
    /// ([`Read::board`]), and a cast's song with too few scenes of no one
    /// ([`Read::breathers`]). Its pictures' prompts are
    /// asked apart, after ([`super::super::prompt::scene`]).
    pub fn questions(&self) -> Vec<Question> {
        let mut asked = Vec::new();
        for (k, c) in self.characters.iter().enumerate() {
            let artist = self.artist.as_ref();
            if !says_skin(&c.looks) {
                asked.push(follow::looks(k, &c.name, &c.looks));
            } else if let Some(a) = artist.filter(|a| !a.shares(&c.looks)) {
                asked.push(follow::looks_anchored(k, &c.name, &c.looks, a));
            }
        }
        if !says_who(&self.crowd) {
            asked.push(follow::crowd(&self.crowd));
        } else if let Some(a) = self.artist.as_ref().filter(|a| !a.shares(&self.crowd)) {
            asked.push(follow::crowd_anchored(&self.crowd, a));
        }
        let spans = self.spans();
        for (k, s) in self.scenes.iter().enumerate() {
            if let Some(bounds) = s.bounds {
                asked.push(follow::start(k, &s.focal, s.written, bounds));
            }
            // A scene shown again needs no prompt (one naming no scene
            // before it shows the nearest, where it has none).
            if let Some(again) = s.same_as {
                if self.shown_again(k).is_none() {
                    let earlier: Vec<usize> = (0..k)
                        .filter(|&j| self.scenes[j].same_as.is_none())
                        .map(|j| self.scenes[j].first)
                        .collect();
                    asked.push(follow::again(k, &s.focal, again.written(), &earlier));
                }
                continue;
            }
        }
        asked.extend(self.repeats(&spans));
        asked.extend(self.board());
        // After the storyboard's: settled after its rewrites, it takes only
        // as many as are short then.
        asked.extend(self.breathers());
        asked
    }

    /// The question of each scene drawn anew whose lines have the very
    /// words of an earlier scene drawn (`spans`, each scene's lines).
    fn repeats(&self, spans: &[(usize, usize)]) -> Vec<Question> {
        let said = |(a, b): (usize, usize)| -> String {
            let words: Vec<String> = self.lines[a..=b].iter().map(|l| plain(l)).collect();
            words.join(" / ")
        };
        let drawn = self.drawn();
        let mut asked = Vec::new();
        for (i, &k) in drawn.iter().enumerate() {
            let words = said(spans[k]);
            let earlier =
                (drawn[..i].iter()).find(|&&j| !words.is_empty() && said(spans[j]) == words);
            if let Some(&j) = earlier {
                let s = &self.scenes[k];
                asked.push(follow::reuse(
                    k,
                    &s.focal,
                    spans[k],
                    (j, self.scenes[j].first),
                ));
            }
        }
        asked
    }

    /// `questions` settled with the follow-up's `answers` (in their order;
    /// none: not answered, or not asked): each answer that is a valid
    /// choice taken, any other taken as the nearest valid one, each said in
    /// the notes.
    pub fn settle(&mut self, questions: &[Question], answers: &[Option<Value>]) {
        for (k, q) in questions.iter().enumerate() {
            let answer = answers.get(k).cloned().flatten();
            let took = self.answer(&q.what, answer.as_ref());
            self.notes.push(format!("question {}: {took}", k + 1));
        }
    }

    /// `what` settled with `answer` (none: not answered): what was taken,
    /// in words.
    pub(super) fn answer(&mut self, what: &What, answer: Option<&Value>) -> String {
        let answered = answer.filter(|a| !a.is_null());
        let said = answer.map_or("nothing".to_owned(), Value::to_string);
        match *what {
            What::Looks { character } => {
                let written = text(answered).unwrap_or_default();
                let (looks, _) = super::fields::looks_of(&written);
                let c = &mut self.characters[character];
                if says_skin(&looks) {
                    c.looks = looks;
                    format!("{:?}'s looks written again: {:?}", c.name, c.looks)
                } else {
                    format!("{:?}'s looks kept as they were (answered {said})", c.name)
                }
            }
            What::Crowd => {
                let written = super::fields::crowd_of(answered);
                if says_who(&written) {
                    self.crowd = written;
                    format!("the song's crowd written again: {:?}", self.crowd)
                } else {
                    let kept = &self.crowd;
                    format!("the song's crowd kept as it was, {kept:?} (answered {said})")
                }
            }
            What::Start { scene, lo, hi } => {
                let s = &mut self.scenes[scene];
                let within = |l: &f64| l.fract() == 0.0 && *l >= lo as f64 && *l <= hi as f64;
                s.bounds = None;
                match number(answered).filter(within) {
                    Some(line) => {
                        s.first = line as usize;
                        format!("scene {scene} starts at line {}, as answered", s.first)
                    }
                    None => format!(
                        "scene {scene} starts at line {} (the nearest; answered {said})",
                        s.first
                    ),
                }
            }
            // Not answered, it stays for the plan to show the nearest.
            What::Again { scene } if answer.is_none() => {
                format!("scene {scene}: not answered (the nearest taken)")
            }
            What::Again { scene } => {
                self.scenes[scene].same_as =
                    number(answered).map(|l| Again::Written(l.round() as i64));
                match self.shown_again(scene) {
                    Some(j) => format!("scene {scene} shows scene {j} again, as answered"),
                    None => {
                        self.scenes[scene].same_as = None;
                        format!("scene {scene} drawn anew (answered {said})")
                    }
                }
            }
            What::Reuse { scene, earlier } => {
                let line = self.scenes[earlier].first as f64;
                // A yes, or the earlier scene's first line.
                let yes = repair::yes(answered) == Some(true) || number(answered) == Some(line);
                if yes {
                    self.scenes[scene].same_as = Some(Again::Scene(earlier));
                    format!("scene {scene} shows scene {earlier} again, as answered")
                } else {
                    format!("scene {scene} drawn anew (answered {said})")
                }
            }
            What::Redraw { ref scenes } => self.redraw(scenes, answered),
            What::Breathers { ref scenes } => self.alone(scenes, answered),
        }
    }
}
