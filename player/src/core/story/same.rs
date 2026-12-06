//! Whether lyrics settled anew are still the song a story was planned for
//! ([`same_song`]), and the plan's scenes carried onto the new lines
//! ([`carry`]).
//!
//! Lyrics change under a plan: timed anew, another of LRCLIB's texts of the
//! song taken, a word spelled otherwise, a chorus repeated. The story and
//! its pictures stay while the lines are roughly the same: the share of
//! their word pairs in common ([`likeness`]) at least [`SAME_SONG`].
//! Another song's lyrics share little but the commonest words, and few of
//! their pairs: below it, the story goes and is planned again.

use std::collections::HashMap;

use super::{Plan, Scene};

/// The likeness ([`likeness`]) at which lyrics are the same song's: below
/// it, another song's. A respelt word costs the two pairs it is in, a
/// chorus repeated the pairs it adds; two songs' lyrics share a few pairs
/// ("in the", "i love").
pub const SAME_SONG: f64 = 0.5;

/// The likeness at which a line is taken for one of the plan's lines.
pub const SAME_LINE: f64 = 0.5;

/// `text`'s words, lower case, letters and figures only (an apostrophe
/// dropped: "don't" is "dont").
pub fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '’'))
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(char::to_lowercase)
                .collect::<String>()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

/// The pairs of neighbouring words of `lines`, counted (a line's lone word
/// counts as a pair with nothing).
fn pairs<S: AsRef<str>>(lines: &[S]) -> HashMap<(String, String), usize> {
    let mut out = HashMap::new();
    for line in lines {
        let w = words(line.as_ref());
        if w.len() == 1 {
            *out.entry((w[0].clone(), String::new())).or_default() += 1;
        }
        for pair in w.windows(2) {
            *out.entry((pair[0].clone(), pair[1].clone())).or_default() += 1;
        }
    }
    out
}

/// How alike two texts' lines are, 0 to 1: the share of their word pairs
/// in common (Dice's coefficient of the two counts). Two empty texts are
/// alike.
pub fn likeness<S: AsRef<str>, T: AsRef<str>>(a: &[S], b: &[T]) -> f64 {
    let (a, b) = (pairs(a), pairs(b));
    let total: usize = a.values().sum::<usize>() + b.values().sum::<usize>();
    if total == 0 {
        return 1.0;
    }
    let common: usize = (a.iter())
        .map(|(pair, n)| (*n).min(b.get(pair).copied().unwrap_or(0)))
        .sum();
    2.0 * common as f64 / total as f64
}

/// Whether lines `now` are roughly the lines `then` a story was planned
/// for: the same song, timed otherwise or with small differences.
pub fn same_song(then: &[String], now: &[String]) -> bool {
    likeness(then, now) >= SAME_SONG
}

/// `plan`, made for lines `then`, carried onto lines `now`: each scene's
/// first line the first line of `now` after the one before that is like
/// it [`SAME_LINE`] or more, else at its share of the way through; scenes
/// that find no line left are dropped. None for a plan with no scenes.
pub fn carry(plan: &Plan, then: &[String], now: &[String]) -> Option<Plan> {
    let mut scenes: Vec<Scene> = Vec::new();
    for (k, scene) in plan.scenes.iter().enumerate() {
        let at = if k == 0 {
            0
        } else {
            let from = scenes.last().map_or(0, |s| s.first_line + 1);
            if from >= now.len() {
                break;
            }
            let old = then.get(scene.first_line).map(String::as_str).unwrap_or("");
            let found =
                (from..now.len()).find(|&n| likeness(&[old], &[now[n].as_str()]) >= SAME_LINE);
            found.unwrap_or_else(|| {
                let share = scene.first_line * now.len() / then.len().max(1);
                share.clamp(from, now.len() - 1)
            })
        };
        scenes.push(Scene {
            first_line: at,
            prompt: scene.prompt.clone(),
        });
    }
    (!scenes.is_empty()).then_some(Plan { scenes })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A song's lines, made up for the test.
    fn ferry() -> Vec<String> {
        [
            "Grey water under the morning ferry",
            "Gulls are calling from the harbour wall",
            "I left my coat on the bench at the station",
            "Nobody waiting when the evening falls",
            "Row me over, row me over",
            "To the lights on the other side",
            "Row me over, row me over",
            "Where the tide keeps the night",
        ]
        .map(String::from)
        .to_vec()
    }

    /// Another song's, made up too, with the commonest words in it.
    fn desert() -> Vec<String> {
        [
            "Red dust rising on the highway",
            "I can see you in the rear view light",
            "Engine humming like a lullaby",
            "We will drive until the end of the night",
            "Oh the miles, oh the miles",
            "Carry me home to you",
        ]
        .map(String::from)
        .to_vec()
    }

    /// The same song timed anew (the same lines), respelt here and there,
    /// its chorus once more, a line's case and marks otherwise: the same
    /// song. Another song's lyrics: not.
    #[test]
    fn a_retimed_or_respelt_song_is_the_same_another_is_not() {
        let then = ferry();
        assert!(same_song(&then, &then));
        let mut respelt = then.clone();
        respelt[0] = "Grey water under the mornin' ferry".into();
        respelt[2] = "I left my coat on the bench by the station".into();
        respelt[4] = "ROW ME OVER! Row me over...".into();
        assert!(same_song(&then, &respelt), "{}", likeness(&then, &respelt));
        let mut longer = then.clone();
        longer.extend_from_slice(&then[4..8]);
        assert!(same_song(&then, &longer), "{}", likeness(&then, &longer));
        let mut shorter = then.clone();
        shorter.remove(3);
        assert!(same_song(&then, &shorter));
        let other = desert();
        assert!(!same_song(&then, &other), "{}", likeness(&then, &other));
        assert!(likeness(&then, &other) < 0.1);
        assert_eq!(
            words("Don't  STOP, 99 Luftballons!"),
            ["dont", "stop", "99", "luftballons"]
        );
    }

    /// Carried onto the lines now, each scene starts at its line where it
    /// is still there (a line put in before it, one respelt), else at its
    /// share of the way; scenes stay in order and within the lines.
    #[test]
    fn a_plan_s_scenes_are_carried_onto_the_new_lines() {
        let then = ferry();
        let plan = super::super::plan(
            &[0, 2, 4, 6],
            ["a", "b", "c", "d"].map(String::from).to_vec(),
        );
        let mut now = then.clone();
        now.insert(1, "Ooh".into());
        now[5] = "Row me ova, row me over".into();
        let carried = carry(&plan, &then, &now).unwrap();
        let firsts: Vec<usize> = carried.scenes.iter().map(|s| s.first_line).collect();
        assert_eq!(firsts, [0, 3, 5, 7]);
        let prompts: Vec<&str> = carried.scenes.iter().map(|s| s.prompt.as_str()).collect();
        assert_eq!(prompts, ["a", "b", "c", "d"]);
        // Fewer lines than scenes: the scenes that find none left go.
        let few = vec![then[0].clone(), then[2].clone()];
        let carried = carry(&plan, &then, &few).unwrap();
        let firsts: Vec<usize> = carried.scenes.iter().map(|s| s.first_line).collect();
        assert_eq!(firsts, [0, 1]);
    }
}
