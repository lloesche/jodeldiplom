//! A storyboard, not a portrait session: the scenes drawn of a song whose
//! cast is its people looked at together ([`Read::board`]), asked once in
//! the follow-up (all that was found in one question, so the rewrites
//! never pull apart) where more of them than [`BOARD`] allows show one
//! character near enough to read as a portrait, are close-ups, or share
//! one shot; the scenes the model rewrites merged ([`Read::redraw`]).
//! Never a refusal: what is not answered stays as it was. A song of no
//! cast has no one to pose, and a Portrait's one person is its focal
//! element by design: neither is asked.

use serde_json::{Map, Value};

use super::super::follow::{self, figures, Finding, Question};
use super::super::reading::Cast;
use super::super::repair::{number, text};
use super::super::rules::BOARD;
use super::super::Shot;
use super::fields;
use super::Read;

/// Whether a character in `scene` could read as its portrait: a medium
/// shot or a close-up of it (its picture is asked after: only its shot
/// and who it lists are known here).
fn portrait(scene: &super::Drafted) -> bool {
    matches!(scene.shot, Shot::Medium | Shot::CloseUp)
}

/// The number a rewritten scene's fields give it: none where it names
/// none (no `scene`, `number`, `place` or `index` field), else the number
/// it names (from 1, as the model numbered its scenes), none where that
/// is no number.
fn place(fields: &Map<String, Value>) -> Option<Option<usize>> {
    let key = ["scene", "number", "place", "index"]
        .iter()
        .find_map(|key| fields.get(*key))?;
    Some(match key {
        Value::String(s) => figures(s),
        other => number(Some(other))
            .filter(|n| *n >= 1.0 && n.fract() == 0.0)
            .map(|n| n as usize),
    })
}

impl Read {
    /// The scenes drawn (none shown again), by their places.
    pub(super) fn drawn(&self) -> Vec<usize> {
        (0..self.scenes.len())
            .filter(|&k| self.scenes[k].same_as.is_none())
            .collect()
    }

    /// `scenes` (their places) each with the model's own number for it.
    fn numbered(&self, scenes: &[usize]) -> Vec<(usize, usize)> {
        scenes.iter().map(|&k| (k, self.scenes[k].at)).collect()
    }

    /// The storyboard's question, where a cast of people has one
    /// ([`follow::redraw`]: all found asked at once): the characters who
    /// could read as a portrait too often ([`Read::posed`]), the close-ups
    /// ([`Read::close`]) and one shot ([`Read::camera`], unless it is the
    /// close-ups again).
    pub(super) fn board(&self) -> Option<Question> {
        if self.reading.cast != Cast::People {
            return None;
        }
        let drawn = self.drawn();
        let close = self.close(&drawn);
        let camera =
            (self.camera(&drawn)).filter(|c| close.as_ref().is_none_or(|f| f.scenes != c.scenes));
        let mut found = self.posed(&drawn);
        found.extend(close);
        found.extend(camera);
        (!found.is_empty()).then(|| follow::redraw(&found, drawn.len()))
    }

    /// Each character near enough to read as a portrait ([`portrait`]) in
    /// more of the `drawn` scenes than [`BOARD`] allows: as many of them
    /// asked to be rewritten as leave [`crate::core::story::rules::Board::leave_cast`].
    fn posed(&self, drawn: &[usize]) -> Vec<Finding> {
        let d = drawn.len();
        let near = |k: usize, name: &String| {
            let s = &self.scenes[k];
            portrait(s) && s.characters.contains(name)
        };
        (self.characters.iter())
            .filter_map(|c| {
                let near: Vec<usize> = (drawn.iter().copied())
                    .filter(|&k| near(k, &c.name))
                    .collect();
                let k = BOARD.rewrite(near.len(), d, BOARD.leave_cast);
                (BOARD.asks(near.len(), d))
                    .then(|| follow::posed(&c.name, &self.numbered(&near), k))
            })
            .collect()
    }

    /// The close-ups among the `drawn` scenes, where more than [`BOARD`]
    /// allows.
    fn close(&self, drawn: &[usize]) -> Option<Finding> {
        let close: Vec<usize> = (drawn.iter().copied())
            .filter(|&k| self.scenes[k].shot == Shot::CloseUp)
            .collect();
        let k = BOARD.rewrite(close.len(), drawn.len(), BOARD.leave_shots);
        (BOARD.asks(close.len(), drawn.len())).then(|| follow::close(&self.numbered(&close), k))
    }

    /// The `drawn` scenes of the shot most of them share (the first seen
    /// of equals), where more than [`BOARD`] allows.
    fn camera(&self, drawn: &[usize]) -> Option<Finding> {
        let mut tally: Vec<(Shot, Vec<usize>)> = Vec::new();
        for &k in drawn {
            let shot = self.scenes[k].shot;
            match tally.iter_mut().find(|(c, _)| *c == shot) {
                Some((_, scenes)) => scenes.push(k),
                None => tally.push((shot, vec![k])),
            }
        }
        let (shot, same) = (tally.into_iter()).reduce(|most, next| {
            if next.1.len() > most.1.len() {
                next
            } else {
                most
            }
        })?;
        let k = BOARD.rewrite(same.len(), drawn.len(), BOARD.leave_shots);
        (BOARD.asks(same.len(), drawn.len()))
            .then(|| follow::camera(shot, &self.numbered(&same), k))
    }

    /// The scenes rewritten in `answer` (the list of every rewritten scene
    /// in the patch: [`follow::answers`]; none: not answered), merged,
    /// those of their fields each has (its shot, characters and idea). Each
    /// is the scene drawn
    /// its number names (the model's own); one with no number the next of
    /// `asked` not yet rewritten; one whose number names no scene drawn (or
    /// one rewritten already) is left out. What was taken, in words.
    pub(super) fn redraw(&mut self, asked: &[usize], answer: Option<&Value>) -> String {
        let items = answer
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let drawn = self.drawn();
        let mut done: Vec<usize> = Vec::new();
        let mut said = Vec::new();
        for fields in items.iter().filter_map(Value::as_object) {
            let scene = match place(fields) {
                None => asked.iter().copied().find(|k| !done.contains(k)),
                Some(n) => (drawn.iter().copied())
                    .find(|&k| Some(self.scenes[k].at + 1) == n && !done.contains(&k)),
            };
            let Some(k) = scene else {
                let named = fields.get("scene").map_or("none".into(), Value::to_string);
                said.push(format!(
                    "a rewrite of scene {named} left out (no scene drawn left)"
                ));
                continue;
            };
            done.push(k);
            let mut notes = Vec::new();
            let s = &mut self.scenes[k];
            if let Some(shot) = text(fields.get("shot")) {
                s.shot = fields::shot(Some(&shot), &mut notes);
            }
            if fields.contains_key("characters") {
                s.characters = fields::seen(fields.get("characters"), &self.characters, &mut notes);
            }
            if let Some(t) = text(fields.get("focal")).filter(|t| !t.is_empty()) {
                s.focal = t;
            }
            said.push(format!(
                "scene {k} rewritten ({} shot): {:?}",
                s.shot.name(),
                s.focal
            ));
            self.notes.extend(notes);
        }
        if said.is_empty() {
            return "no scene rewritten".to_owned();
        }
        said.join("; ")
    }
}
#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::super::super::follow::{self, What};
    use super::super::super::tests::{posed, reading, GOOD};
    use super::super::super::{Plan, Shot};

    /// The plan of `answer` with the storyboard's question answered by
    /// `patch`, and what was mended.
    fn rewritten(answer: &str, patch: &str) -> (Plan, Vec<String>) {
        let mut read = reading(answer);
        let questions = read.questions();
        let mut notes = Vec::new();
        let answers = follow::answers(patch, &questions, &mut notes);
        read.settle(&questions, &answers);
        read.plan()
    }

    /// A character in a medium shot or a close-up in more than half the
    /// scenes drawn is asked once (wide shots not counted; the prompts are
    /// asked after, so the board judges only shot and cast, the prompts
    /// empty), as many to be rewritten as leave half, the
    /// scenes named by the model's own numbers. Every rewrite in the patch
    /// is merged, however the model laid them out (a key each, a bare
    /// list): each the scene its number names, one with no number the next
    /// asked, one naming no scene drawn left out; the others stay as they
    /// were.
    #[test]
    fn a_portrait_session_is_asked_to_be_redrawn_and_every_rewrite_merged() {
        let read = reading(&posed());
        let questions = read.questions();
        let whats: Vec<&What> = questions.iter().map(|q| &q.what).collect();
        let scenes = vec![1, 2, 4];
        assert_eq!(whats, [&What::Redraw { scenes }]);
        let words = follow::ask(&questions);
        assert!(
            words.contains(
                "1. Of the 5 scenes drawn, the storyboard reads as a portrait session: Scenes 2, 3 \
                 and 5 show \"narrator\" near and facing us (1 of them could show the place, an \
                 object or an action, \"narrator\" small in the frame, seen from behind, or not \
                 there). Choose 1 of these scenes and rewrite them."
            ),
            "{words}"
        );
        let three =
            r#"{"scene": 3, "shot": "aerial", "characters": [], "focal": "an empty rowing boat"}"#;
        let stray = r#"{"scene": 12, "focal": "a gull on a post"}"#;
        let bare = r#"{"focal": "fishermen hauling crates", "characters": []}"#;
        for patch in [
            format!("{{\"1\": {three}, \"2\": {stray}, \"3\": {bare}}}"),
            format!("[{three}, {stray}, {bare}]"),
        ] {
            let (plan, notes) = rewritten(&posed().replace("\"prompt\"", "\"idea\""), &patch);
            let three = &plan.scenes[2];
            assert_eq!(three.shot, Shot::Wide);
            assert_eq!(three.focal, "an empty rowing boat");
            assert!(three.characters.is_empty());
            let two = &plan.scenes[1];
            assert_eq!(two.focal, "fishermen hauling crates", "{patch}");
            assert!(two.characters.is_empty());
            assert_eq!(two.shot, Shot::Medium, "as it was");
            assert_eq!(plan.scenes[4].characters, ["narrator"], "not rewritten");
            assert!(plan.scenes.iter().all(|s| s.focal != "a gull on a post"));
            let said = |s: &str| notes.iter().any(|n| n.contains(s));
            assert!(said("the shot \"aerial\" taken as \"wide\""), "{notes:?}");
            assert!(
                said("question 1: scene 2 rewritten (wide shot)"),
                "{notes:?}"
            );
            assert!(said("a rewrite of scene 12 left out"), "{notes:?}");
        }
    }

    /// Close-ups that dominate are asked (as many as leave a third), one
    /// shot that is the close-ups again not twice; one shot of more than
    /// half asked as such. Not answered, the scenes stay as they were:
    /// never a refusal.
    #[test]
    fn close_ups_and_one_shot_are_asked_and_never_refused() {
        let close = GOOD.replace("\"shot\": \"wide\"", "\"shot\": \"close-up\"");
        let mut read = reading(&close);
        let questions = read.questions();
        let whats: Vec<&What> = questions.iter().map(|q| &q.what).collect();
        assert_eq!(
            whats,
            [&What::Redraw {
                scenes: vec![0, 2, 3]
            }]
        );
        let words = follow::ask(&questions);
        assert!(words.contains(
            "Scenes 1, 3 and 4 are all close-ups (2 of them could be a wide shot of the place or \
             a medium shot of an action). Choose 2 of these scenes and rewrite them."
        ));
        read.settle(&questions, &[Some(Value::Null)]);
        let (plan, notes) = read.plan();
        assert_eq!(plan.scenes.len(), 6);
        assert_eq!(plan.scenes[0].shot, Shot::CloseUp);
        assert!(
            notes.iter().any(|n| n == "question 1: no scene rewritten"),
            "{notes:?}"
        );
        // One shot: four of five medium shots.
        let medium = GOOD.replace("\"shot\": \"wide\"", "\"shot\": \"medium\"");
        let board = reading(&medium).board().expect("asked");
        assert!(
            board
                .asks
                .contains("Scenes 1, 2, 3 and 5 are all medium shots (3 of them"),
            "{}",
            board.asks
        );
    }

    /// A good storyboard is asked nothing; neither is one with exactly half
    /// its scenes close-ups, nor a short one where two of its three are (a
    /// character in two of three scenes is no portrait session), nor one
    /// of no cast or of one person (a Portrait's person is its focal
    /// element in every scene).
    #[test]
    fn a_storyboard_half_or_short_is_asked_nothing() {
        use super::super::super::reading::Category;
        use super::super::super::tests::{read_as, song};
        let good = reading(GOOD);
        assert_eq!(good.board(), None);
        let half = GOOD
            .replacen("\"shot\": \"wide\"", "\"shot\": \"close-up\"", 1)
            .replacen(
                "{\"first_line\": 10, \"section\": \"chorus\", \"same_as\": 4}",
                "{\"first_line\": 10, \"section\": \"chorus\", \"shot\": \"close-up\", \"focal\": \"a wet rope\", \"prompt\": \"A wet rope on a bollard\"}",
                1,
            );
        let half = reading(&half);
        assert_eq!(half.drawn().len(), 6);
        assert_eq!(half.board(), None, "three close-ups of six");
        let cut = &GOOD[..GOOD.find("Close view of father").unwrap()];
        let short = cut
            .replacen("\"shot\": \"wide\"", "\"shot\": \"close-up\"", 1)
            .replacen("\"shot\": \"medium\"", "\"shot\": \"close-up\"", 1);
        assert_eq!(reading(&short).board(), None, "two close-ups of three");

        for category in [Category::Portrait, Category::Address] {
            let other = super::super::read(&posed(), &song(), (&read_as(category), None));
            assert_eq!(other.unwrap().board(), None, "{category:?}");
        }
    }
}
